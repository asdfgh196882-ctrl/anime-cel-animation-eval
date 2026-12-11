"""Turn an extracted driving panel (unique frames) back into an mp4 for uploading to Kling.
fps is estimated from the recording: unique frames / recording duration.
usage: python export_driving.py <capstone sample dir> <out.mp4>
"""
import glob, json, os, sys
import cv2, numpy as np

d, out = sys.argv[1], sys.argv[2]
meta = json.load(open(os.path.join(d, 'meta.json'), encoding='utf-8'))
cap = cv2.VideoCapture(meta['source']); n = cap.get(cv2.CAP_PROP_FRAME_COUNT); cap.release()
dur = n / meta['fps_recording']
fs = sorted(glob.glob(os.path.join(d, 'panel0', '*.png')))
fps = max(8.0, min(30.0, len(fs) / dur))
ims = [cv2.imdecode(np.fromfile(f, np.uint8), 1) for f in fs]
h, w = ims[0].shape[:2]
h, w = h - h % 2, w - w % 2
# Kling needs >= 3 s: repeat the clip if it is shorter
reps = max(1, int(np.ceil(3.2 * fps / len(ims))))
vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*'mp4v'), fps, (w, h))
for _ in range(reps):
    for im in ims:
        vw.write(im[:h, :w])
vw.release()
print(f'{out}: {len(ims) * reps} frames @ {fps:.1f} fps = {len(ims) * reps / fps:.1f}s, {w}x{h}')
