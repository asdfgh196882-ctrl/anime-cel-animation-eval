"""Decode a video file into PNG frames (optionally subsampled to a target fps).
usage: python video_to_frames.py <video> <out_dir> [--fps 15]
"""
import argparse, os
import cv2

ap = argparse.ArgumentParser()
ap.add_argument('video'); ap.add_argument('out'); ap.add_argument('--fps', type=float, default=15)
a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)
cap = cv2.VideoCapture(a.video)
src = cap.get(cv2.CAP_PROP_FPS) or 30
step, t, i, k = src / a.fps, 0.0, 0, 0
while True:
    ok, f = cap.read()
    if not ok:
        break
    if i >= t:
        cv2.imencode('.png', f)[1].tofile(os.path.join(a.out, f'{k:04d}.png')); k += 1; t += step
    i += 1
print(f'{a.video}: {k} frames @ {a.fps} fps')
