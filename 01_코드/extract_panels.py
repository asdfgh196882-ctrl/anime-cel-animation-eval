"""Split a ComfyUI screen recording into its moving video panels.

ComfyUI shows each video (driving input, 1st-pass output, 2nd-pass output) in its own
preview node. The UI around them is static, so pixels whose value changes over time
belong to a playing video. We find those regions, take their bounding boxes, and save
each panel as a frame sequence with duplicate frames (the recording is 60 fps but the
previews play slower) removed.

usage: python extract_panels.py <recording> <out_dir> [--min-area 0.01]
"""
import argparse, json, os
import cv2
import numpy as np


def read_frames(path, step=1):
    cap = cv2.VideoCapture(path)
    frames, i = [], 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        if i % step == 0:
            frames.append(f)
        i += 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    cap.release()
    return frames, fps


def find_panels(frames, min_area_frac=0.01):
    """Bounding boxes (x, y, w, h) of regions that move over time, left to right."""
    sample = frames[:: max(1, len(frames) // 120)]
    g = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2GRAY).astype(np.float32) for f in sample])
    std = g.std(axis=0)
    mask = (std > 6).astype(np.uint8) * 255
    k = cv2.getStructuringElement(cv2.MORPH_RECT, (25, 25))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, k)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9)))
    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)
    H, W = mask.shape
    boxes = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if w * h >= min_area_frac * H * W and h > 80 and w > 60:
            boxes.append([int(x), int(y), int(w), int(h)])
    boxes.sort(key=lambda b: b[0])
    return boxes, std


def tighten(box, frames):
    """Moving-pixel boxes can miss static background (e.g. a plain wall). Expand the box
    to the surrounding preview image: grow while the border row/column is not UI-dark."""
    x, y, w, h = box
    med = np.median(np.stack(frames[:: max(1, len(frames) // 30)]), axis=0).astype(np.uint8)
    gray = cv2.cvtColor(med, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    def bright(v):  # preview content vs dark ComfyUI node chrome
        return np.mean(v) > 45
    for _ in range(400):
        grown = False
        if x > 0 and bright(gray[y:y + h, x - 1]): x -= 1; w += 1; grown = True
        if x + w < W and bright(gray[y:y + h, x + w]): w += 1; grown = True
        if y > 0 and bright(gray[y - 1, x:x + w]): y -= 1; h += 1; grown = True
        if y + h < H and bright(gray[y + h, x:x + w]): h += 1; grown = True
        if not grown:
            break
    # shrink away flat node-chrome borders (uniform dark gray rows/cols)
    def chrome(v):
        return v.std() < 4 and 25 < v.mean() < 75
    for _ in range(200):
        shrunk = False
        if w > 40 and chrome(gray[y:y + h, x]): x += 1; w -= 1; shrunk = True
        if w > 40 and chrome(gray[y:y + h, x + w - 1]): w -= 1; shrunk = True
        if h > 40 and chrome(gray[y, x:x + w]): y += 1; h -= 1; shrunk = True
        if h > 40 and chrome(gray[y + h - 1, x:x + w]): h -= 1; shrunk = True
        if not shrunk:
            break
    return [x, y, w, h]


def dedupe(seq, thr=1.5):
    """Drop frames that are (almost) identical to the previous kept frame."""
    out = [seq[0]]
    for f in seq[1:]:
        if np.abs(f.astype(np.int16) - out[-1].astype(np.int16)).mean() > thr:
            out.append(f)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('video'); ap.add_argument('out')
    ap.add_argument('--min-area', type=float, default=0.01)
    ap.add_argument('--no-tighten', action='store_true')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    frames, fps = read_frames(a.video)
    boxes, std = find_panels(frames, a.min_area)
    if not a.no_tighten:
        boxes = [tighten(b, frames) for b in boxes]
    vis = frames[len(frames) // 2].copy()
    meta = {'source': a.video, 'fps_recording': fps, 'panels': []}
    for i, (x, y, w, h) in enumerate(boxes):
        cv2.rectangle(vis, (x, y), (x + w, y + h), (0, 0, 255), 3)
        cv2.putText(vis, str(i), (x + 5, y + 30), 0, 1.0, (0, 0, 255), 2)
        seq = dedupe([f[y:y + h, x:x + w] for f in frames])
        d = os.path.join(a.out, f'panel{i}')
        os.makedirs(d, exist_ok=True)
        for j, f in enumerate(seq):
            cv2.imencode('.png', f)[1].tofile(os.path.join(d, f'{j:04d}.png'))
        meta['panels'].append({'idx': i, 'box': [x, y, w, h], 'unique_frames': len(seq)})
    cv2.imencode('.jpg', cv2.resize(vis, None, fx=0.5, fy=0.5))[1].tofile(os.path.join(a.out, 'panels.jpg'))
    with open(os.path.join(a.out, 'meta.json'), 'w', encoding='utf-8') as fp:
        json.dump(meta, fp, ensure_ascii=False, indent=1)
    print(os.path.basename(a.video), [(p['box'], p['unique_frames']) for p in meta['panels']])


if __name__ == '__main__':
    main()
