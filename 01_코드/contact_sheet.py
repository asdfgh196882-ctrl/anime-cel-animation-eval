"""Make a contact sheet (grid of sampled frames) for each video, to see what it contains."""
import sys, os, cv2, numpy as np

def sheet(path, out, n=6, width=320):
    cap = cv2.VideoCapture(path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    fps = cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    # read sequentially: seeking (CAP_PROP_POS_FRAMES) returns wrong frames on some H.264 files
    want = {int(total * (i + 0.5) / n) for i in range(n)}
    tiles, k = [], 0
    while len(tiles) < len(want):
        ok, f = cap.read()
        if not ok:
            break
        if k in want:
            s = width / f.shape[1]
            tiles.append(cv2.resize(f, (width, int(f.shape[0] * s))))
        k += 1
    cap.release()
    if not tiles:
        print(f"FAIL {path}"); return
    th = max(t.shape[0] for t in tiles)
    tiles = [cv2.copyMakeBorder(t, 0, th - t.shape[0], 0, 2, cv2.BORDER_CONSTANT) for t in tiles]
    rows = [np.hstack(tiles[i:i + 3]) for i in range(0, len(tiles), 3)]
    rw = max(r.shape[1] for r in rows)
    rows = [cv2.copyMakeBorder(r, 0, 2, 0, rw - r.shape[1], cv2.BORDER_CONSTANT) for r in rows]
    img = np.vstack(rows)
    cv2.imencode('.jpg', img)[1].tofile(out)
    print(f"{os.path.basename(path)} | {w}x{h} {fps:.1f}fps {total}f -> {out}")

if __name__ == '__main__':
    outdir = sys.argv[1]; os.makedirs(outdir, exist_ok=True)
    for i, p in enumerate(sys.argv[2:]):
        sheet(p, os.path.join(outdir, f"{i:02d}.jpg"))
