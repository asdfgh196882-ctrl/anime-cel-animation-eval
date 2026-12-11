"""Validity check for the pose metric: does it separate the *correct* driving video
from *other* driving videos?

For every generated clip in set A (r00..r10, 11 different motions) we compute the DTW
bone-angle error against its own driving video (matched) and against the other 10
(mismatched). A good metric gives matched < mismatched; we report the share of clips
where the matched driving ranks first and the ROC AUC of matched vs mismatched errors.
"""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import Models, load_frames, bone_angles, angle_cost, subsequence_dtw, BONES

ROOT = r'D:\thesis_work\data\capstone'
CACHE = r'D:\thesis_work\results\pose_cache'


def angles(models, d):
    os.makedirs(CACHE, exist_ok=True)
    key = os.path.join(CACHE, d.replace(':', '').replace('\\', '_') + '.npy')
    if os.path.exists(key):
        return np.load(key)
    out = []
    for f in load_frames(d, 800):
        p = models.pose(f)
        out.append(bone_angles(p[1], p[2]) if p else np.full(len(BONES), np.nan))
    a = np.stack(out); np.save(key, a); return a


def main():
    m = Models()
    ids = [f'r{i:02d}' for i in range(11)]
    drv = {i: angles(m, os.path.join(ROOT, i, 'panel0')) for i in ids}
    res = {}
    for gen_panel in ['panel1', 'panel2']:
        E = np.zeros((len(ids), len(ids)))
        for a, gi in enumerate(ids):
            g = angles(m, os.path.join(ROOT, gi, gen_panel))
            for b, di in enumerate(ids):
                C = angle_cost(g, np.concatenate([drv[di]] * 3))
                E[a, b] = subsequence_dtw(C).mean()
        matched = np.diag(E)
        mism = E[~np.eye(len(ids), dtype=bool)]
        top1 = float(np.mean(np.argmin(E, axis=1) == np.arange(len(ids))))
        auc = float(np.mean([(x < y) + 0.5 * (x == y) for x in matched for y in mism]))
        res[gen_panel] = {'matrix': E.round(2).tolist(), 'matched_mean': float(matched.mean()),
                          'mismatched_mean': float(mism.mean()), 'top1_acc': top1, 'auc': auc}
        print(gen_panel, 'matched', matched.mean().round(2), 'mismatched', mism.mean().round(2), 'top1', top1, 'auc', round(auc, 3))
    json.dump({'ids': ids, **res}, open(r'D:\thesis_work\results\pose_validation.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
