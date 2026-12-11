"""Extract frames from the Kling outputs and write data/manifest_kling.csv.
Kling videos are 24 fps; they are subsampled to 8 fps, the frame rate of the ComfyUI outputs and of the
driving clips, so temporal metrics compare like with like.
Driving: the capstone panel0 frames that were exported as the Kling motion input
(set B r11-r17 all used motion_r10, so their driving is r10/panel0).
"""
import os, glob, subprocess, sys
import pandas as pd

D = r'D:\thesis_work'
cap = pd.read_csv(os.path.join(D, 'data', 'manifest_capstone.csv'))
cap = cap[cap.method == 'comfy_pass1'].set_index('sample_id')
py = sys.executable
rows = []
for v in sorted(glob.glob(os.path.join(D, 'kling_outputs', 'kling_r*.mp4'))):
    sid = os.path.basename(v)[6:9]
    out = os.path.join(D, 'data', 'kling', sid)
    if not os.path.isdir(out) or not os.listdir(out):
        subprocess.run([py, os.path.join(D, 'code', 'video_to_frames.py'), v, out, '--fps', '8'], check=True)
    motion = sid if sid <= 'r10' else 'r10'
    c = cap.loc[sid]
    rows.append(dict(sample_id=sid, method='kling', driving_dir=os.path.join(D, 'data', 'capstone', motion, 'panel0'),
                     generated_dir=out, concept=c.concept, motion_id=f'm_{motion}', character_id=c.character_id))
pd.DataFrame(rows).to_csv(os.path.join(D, 'data', 'manifest_kling.csv'), index=False)
print(len(rows), 'rows')
