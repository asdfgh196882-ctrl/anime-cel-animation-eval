r"""Multi-view pilot: cut the two driving recordings to Kling's video_1 limits (3-10 s, 720-2160 px, 24-60 fps).
 A: D:\Rec\2026-11-03 00-36-42.mp4  (seated, frontal, eating; screen recording) -> 44.0-49.0 s (no YouTube overlay 26-53.5 s)
 B: D:\Rec\2026-03-27 00-21-27.mkv  (two anime characters turning)           ->  0.5-5.5 s (last cut excluded)
B is cropped to rows 159-1279 (letterbox removed). Short edge scaled to 720, 30 fps, plus 8 fps driving frames for evaluation and a contact sheet.
"""
import cv2, os

OUT = r'D:\thesis_work\pilot'
CLIPS = {'mA': (r'D:\Rec\2026-11-03 00-36-42.mp4', 44.0, 49.0, None),
         'mB': (r'D:\Rec\2026-03-27 00-21-27.mkv', 0.5, 5.5, (159, 1280))}
FPS = 30

for name, (src, t0, t1, crop) in CLIPS.items():
    cap = cv2.VideoCapture(src); fps = cap.get(5)
    a, b = int(t0 * fps), int(t1 * fps); frames = []; j = 0
    while j < b:
        if not cap.grab(): break
        if j >= a:
            ok, f = cap.retrieve()
            if crop: f = f[crop[0]:crop[1]]
            h, w = f.shape[:2]; W, H = int(round(w * 720 / h / 2)) * 2, 720
            frames.append(cv2.resize(f, (W, H), interpolation=cv2.INTER_AREA))
        j += 1
    os.makedirs(rf'{OUT}\input', exist_ok=True)
    vw = cv2.VideoWriter(rf'{OUT}\input\{name}.mp4', cv2.VideoWriter_fourcc(*'avc1'), FPS, (W, H))
    n_out = int(round((t1 - t0) * FPS))
    for i in range(n_out): vw.write(frames[min(int(i / FPS * fps), len(frames) - 1)])
    vw.release()
    d = rf'{OUT}\driving\{name}'; os.makedirs(d, exist_ok=True)
    k = 0
    for i in range(int((t1 - t0) * 8)):
        cv2.imwrite(rf'{d}\{k:04d}.png', frames[min(int(i / 8 * fps), len(frames) - 1)]); k += 1
    sheet = [cv2.resize(frames[int(len(frames) * (i + 0.5) / 6)], (320, int(320 * H / W))) for i in range(6)]
    cv2.imwrite(rf'{OUT}\input\{name}_sheet.jpg', cv2.hconcat(sheet))
    print(name, len(frames), 'src frames ->', n_out, 'out frames,', k, 'driving frames')
