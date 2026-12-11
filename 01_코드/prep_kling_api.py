"""Convert kling_inputs to the Kling API limits (kling-video-v3_0_omni via omni_ref_video).
 video_1: 24-60 fps, 720-2160 px, 3-10 s  -> repeat frames to 24 fps, upscale short edge to 720 (Lanczos), same duration/content
 image_*: short edge >= 300 px            -> pad to 2:3 on white, upscale so short edge >= 720
Content is not changed (no re-timing, no cropping), only resampled.
usage: python prep_kling_api.py <fourcc>
"""
import cv2, glob, os, sys, numpy as np

SRC = r'D:\thesis_work\kling_inputs'
DST = r'D:\thesis_work\kling_inputs_api'
FOURCC = sys.argv[1] if len(sys.argv) > 1 else 'avc1'
os.makedirs(DST + r'\motion', exist_ok=True); os.makedirs(DST + r'\character', exist_ok=True)


def even(x): return -(-int(round(x)) // 2) * 2  # round up to even


for f in sorted(glob.glob(SRC + r'\motion\*.mp4')):
    c = cv2.VideoCapture(f); fps = c.get(5); frames = []
    while True:
        ok, im = c.read()
        if not ok: break
        frames.append(im)
    h, w = frames[0].shape[:2]; s = 720 / min(h, w)
    W, H = even(w * s), even(h * s)
    dur = len(frames) / fps; n_out = int(round(dur * 24))
    out = os.path.join(DST, 'motion', os.path.basename(f))
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*FOURCC), 24, (W, H))
    if not vw.isOpened(): sys.exit(f'cannot open writer with {FOURCC}')
    for i in range(n_out):
        vw.write(cv2.resize(frames[min(int(i / 24 * fps), len(frames) - 1)], (W, H), interpolation=cv2.INTER_LANCZOS4))
    vw.release()
    print(os.path.basename(f), f'{w}x{h}@{fps:.1f} -> {W}x{H}@24, {n_out / 24:.2f}s')

for f in sorted(glob.glob(SRC + r'\character\*')):
    im = cv2.imread(f); h, w = im.shape[:2]
    # pad to aspect 2:3 (w:h) so the image is within 0.4-2.5 and similar framing for every character
    tw, th = (w, even(w * 1.5)) if h < w * 1.5 else (even(h / 1.5), h)
    canvas = np.full((th, tw, 3), 255, np.uint8)
    y, x = (th - h) // 2, (tw - w) // 2; canvas[y:y + h, x:x + w] = im
    s = max(1.0, 720 / min(tw, th))
    canvas = cv2.resize(canvas, (even(tw * s), even(th * s)), interpolation=cv2.INTER_LANCZOS4)
    out = os.path.join(DST, 'character', os.path.splitext(os.path.basename(f))[0] + '.png')
    cv2.imwrite(out, canvas)
    print(os.path.basename(f), f'{w}x{h} -> {canvas.shape[1]}x{canvas.shape[0]}')

