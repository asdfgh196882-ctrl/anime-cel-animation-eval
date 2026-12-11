"""Identity control: is each generated clip closer to *its own* concept image than to the
other concept images? (set B: same motion, 8 different characters)

For every generated clip and every concept we compute the mean DINOv2 similarity of the
person crops. If the generator preserved identity, the diagonal (own concept) should be
the row maximum. Also reports the concept-vs-concept similarity as a reference level.
usage: python identity_matrix.py <manifest.csv> <method> [<method> ...]
"""
import glob, json, os, sys
import numpy as np
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import Models, load_frames, crop_box, imread


def person_crop(m, img):
    p = m.pose(img)
    return crop_box(img, p[0]) if p else img


def main(manifest, methods):
    df = pd.read_csv(manifest)
    m = Models()
    B = df[df.sample_id.str[1:].astype(int) >= 10].drop_duplicates('sample_id')
    concepts = list(B.concept)
    ce = m.embed([person_crop(m, imread(c)) for c in concepts])
    out = {'samples': list(B.sample_id), 'concepts': [os.path.basename(c) for c in concepts],
           'concept_vs_concept': (ce @ ce.T).round(3).tolist()}
    for meth in methods:
        rows = df[(df.method == meth) & df.sample_id.isin(B.sample_id)].set_index('sample_id').loc[B.sample_id]
        M = []
        for d in rows.generated_dir:
            fr = load_frames(d, 800)[::3]
            e = m.embed([person_crop(m, f) for f in fr])
            M.append((e @ ce.T).mean(0))
        M = np.array(M)
        top1 = float(np.mean(M.argmax(1) == np.arange(len(M))))
        margin = float(np.mean([M[i, i] - np.max(np.delete(M[i], i)) for i in range(len(M))]))
        out[meth] = {'matrix': M.round(3).tolist(), 'top1': top1, 'mean_margin': margin}
        print(meth, 'top1', top1, 'margin', round(margin, 3))
    off = (ce @ ce.T)[~np.eye(len(ce), dtype=bool)]
    print('concept-vs-concept off-diagonal mean', off.mean().round(3))
    json.dump(out, open(r'D:\thesis_work\results\identity_matrix_' + '_'.join(methods) + '.json', 'w'), indent=1)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
