"""Evaluate the multi-view pilot (single reference vs. concept + 3 auto-generated views).

clips (pilot/generation_log.csv):
  pA_<char>_<cond>  motion A (seated, frontal, no turning)  -> control condition
  pB_<cond>         motion B (two characters, head/body turns) -> c12 left, c18 right
For B the frame is split at the vertical centre and each half is evaluated as a single-character clip
(the two characters stay on their side for the whole clip), against the matching half of the driving clip.
Identity is always measured against the ORIGINAL concept image (never against the generated views,
which are inputs of the multi-view condition only). For B we additionally report the cross-identity
margin: sim(own concept) - sim(the other character's concept) per frame (negative = the two
characters are confused / swapped).
outputs: results/pilot/summary.csv, results/pilot/frames_<clip>.json
"""
import csv, json, os, shutil, subprocess, sys, glob
import numpy as np, cv2
from evaluate import Models, evaluate, imread, crop_box

D = r'D:\thesis_work'
P = D + r'\pilot'
OUT = D + r'\results\pilot'
CONCEPT = {'c12': D + r'\kling_inputs_api\character\c12_redhead_blue_shorts.png',
           'c18': D + r'\kling_inputs_api\character\c18_blue_hoodie.png'}


def frames(video, out):
    if not glob.glob(out + r'\*.png'):
        subprocess.run([sys.executable, D + r'\code\video_to_frames.py', video, out, '--fps', '8'], check=True)
    return out


def halves(src, dst_l, dst_r):
    for d in (dst_l, dst_r): os.makedirs(d, exist_ok=True)
    if glob.glob(dst_l + r'\*.png'): return
    for f in sorted(glob.glob(src + r'\*.png')):
        im = imread(f); w = im.shape[1] // 2; n = os.path.basename(f)
        cv2.imencode('.png', im[:, :w])[1].tofile(os.path.join(dst_l, n))
        cv2.imencode('.png', im[:, w:])[1].tofile(os.path.join(dst_r, n))


def main():
    os.makedirs(OUT, exist_ok=True)
    m = Models()
    cemb, cface = {}, {}
    for c, f in CONCEPT.items():
        im = imread(f); p = m.pose(im); crop = crop_box(im, p[0]) if p else im
        cemb[c] = m.embed([crop])[0]; cface[c] = m.embed([m.detect_face(crop)])[0]
    rows = []
    halves(P + r'\driving\mB', P + r'\driving\mB_L', P + r'\driving\mB_R')
    for r in csv.DictReader(open(P + r'\generation_log.csv', encoding='utf-8')):
        clip, video = r['clip'], rf"{P}\output\{r['clip']}.mp4"
        if not os.path.exists(video): print('missing', video); continue
        g = frames(video, rf'{P}\frames\{clip}')
        if r['motion'] == 'mA':
            jobs = [(r['character'], P + r'\driving\mA', g, None)]
        else:
            halves(g, g + '_L', g + '_R')
            jobs = [('c12', P + r'\driving\mB_L', g + '_L', 'c18'), ('c18', P + r'\driving\mB_R', g + '_R', 'c12')]
        for char, drv, gen, other in jobs:
            res, fr, gcrops, _ = evaluate(m, drv, gen, CONCEPT[char])
            row = {'clip': clip, 'motion': r['motion'], 'character': char, 'condition': r['condition'], **res}
            if other:
                e = m.embed(gcrops); margin = e @ cemb[char] - e @ cemb[other]
                row['cross_margin_mean'] = float(margin.mean()); row['cross_swap_rate'] = float((margin < 0).mean())
                fr['cross_margin'] = margin.tolist()
                # whole-crop DINOv2 similarity is biased by the background (dark night scene vs. the dark
                # c18 concept), so the same margin is also computed on anime-face crops only
                fs = [m.detect_face(c) for c in gcrops]; fs = [f for f in fs if f is not None]
                if fs:
                    ef = m.embed(fs); fm = ef @ cface[char] - ef @ cface[other]
                    row['face_cross_margin_mean'] = float(fm.mean()); row['face_swap_rate'] = float((fm < 0).mean())
                    row['face_n'] = len(fs)
            rows.append(row)
            json.dump(fr, open(rf'{OUT}\frames_{clip}_{char}.json', 'w'))
            print(clip, char, {k: round(v, 3) for k, v in row.items() if isinstance(v, float)})
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in ('clip', 'motion', 'character', 'condition'), k))
    with open(OUT + r'\summary.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


if __name__ == '__main__':
    main()
