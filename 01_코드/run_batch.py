"""Evaluate every sample listed in a manifest CSV with one model load.

manifest columns: sample_id, method, driving_dir, generated_dir, concept, motion_id, character_id
writes results/<tag>/summary.csv and results/<tag>/frames/<sample_id>__<method>.json
"""
import json, os, sys
import pandas as pd
sys.path.insert(0, os.path.dirname(__file__))
from evaluate import Models, evaluate


def main(manifest, tag):
    df = pd.read_csv(manifest)
    out = os.path.join(r'D:\thesis_work\results', tag)
    os.makedirs(os.path.join(out, 'frames'), exist_ok=True)
    models = Models()
    rows = []
    for r in df.itertuples():
        res, frames, _, _ = evaluate(models, r.driving_dir, r.generated_dir, r.concept)
        res.update({k: getattr(r, k) for k in df.columns})
        rows.append(res)
        json.dump(frames, open(os.path.join(out, 'frames', f'{r.sample_id}__{r.method}.json'), 'w'))
        print(f"{r.sample_id:6s} {r.method:12s} pose={res['pose_angle_err_mean']:.1f} "
              f"id={res['identity_sim_mean']:.3f} face={res['face_detect_rate']:.2f} "
              f"temp={res.get('temporal_adjacent_sim', float('nan')):.3f}", flush=True)
        pd.DataFrame(rows).to_csv(os.path.join(out, 'summary.csv'), index=False, encoding='utf-8-sig')


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
