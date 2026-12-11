"""Automatic multi-view reference construction: canonical anchor, candidate selection, identity filter.

Kling image-o1 generated 2 candidates per requested view from the single concept image.
  0. Canonical anchor. If the concept is not a full-body figure on a plain background (c18: upper body on
     a dark painted background), a 'front' full-body white-background view is generated first and used
     as the anchor. It is accepted only if its anime face is closer (DINOv2) to the concept's face than
     to the face of every other concept in the 8-character pool. (Comparing whole images across the
     two backgrounds is dominated by the background, so only the face is compared at this step.)
  1. A view candidate is accepted if exactly one person is detected, the body is complete (both ankles,
     score > 0.3) and its DINOv2 embedding (person crop, CLS + mean patch, as in evaluate.py) is closer to
     its own anchor than to every other character's anchor/concept (no identity swap).
  2. The requested view label is not trusted (Kling sometimes draws a back view when asked for a side
     view, and face/keypoint based view detection was unreliable on small anime faces). Instead N_REF=3
     views are picked by maximal marginal relevance: high similarity to the anchor minus the highest
     similarity to an already picked view, so the picked views cover different viewpoints.
input : pilot/views/candidates.csv  (char, view, idx, url, ...)
output: pilot/refs/<char>_ref<k>.png, pilot/views/selection.csv, pilot/views/sheet_<char>.jpg
"""
import csv, glob, os, urllib.request
import cv2, numpy as np
from evaluate import Models, crop_box, imread

ROOT = r'D:\thesis_work\pilot'
CONCEPTS = r'D:\thesis_work\kling_inputs_api\character'
ANKLES = (15, 16)
N_REF = 3


def pad23(im):
    h, w = im.shape[:2]
    tw, th = (w, int(w * 1.5)) if h < w * 1.5 else (int(h / 1.5), h)
    c = np.full((th, tw, 3), 255, np.uint8); y, x = (th - h) // 2, (tw - w) // 2
    c[y:y + h, x:x + w] = im
    s = max(1.0, 720 / min(th, tw))
    return cv2.resize(c, (int(tw * s) // 2 * 2, int(th * s) // 2 * 2), interpolation=cv2.INTER_LANCZOS4)


def main():
    m = Models()
    os.makedirs(ROOT + r'\refs', exist_ok=True)
    pool, face = {}, {}
    for f in glob.glob(CONCEPTS + r'\c*.png'):
        c = os.path.basename(f)[:3]; im = imread(f); p = m.pose(im)
        crop = crop_box(im, p[0]) if p else im
        pool[c] = m.embed([crop])[0]
        fc = m.detect_face(crop); face[c] = m.embed([fc])[0] if fc is not None else None
    fnames = [c for c in sorted(face) if face[c] is not None]; F = np.stack([face[c] for c in fnames])

    rows = list(csv.DictReader(open(ROOT + r'\views\candidates.csv', encoding='utf-8')))
    info = []
    for r in rows:
        fn = rf"{ROOT}\views\{r['char']}_{r['view']}_{r['idx']}.png"
        if not os.path.exists(fn): urllib.request.urlretrieve(r['url'], fn)
        im = imread(fn); p = m.pose(im); boxes = m.wb.det_model(im)
        crop = crop_box(im, p[0]) if p else im
        fc = m.detect_face(crop)
        d = dict(char=r['char'], view=r['view'], idx=r['idx'], file=fn,
                 people=0 if boxes is None else len(boxes),
                 full_body=bool(p is not None and all(p[2][k] > 0.3 for k in ANKLES)),
                 face_found=fc is not None, emb=m.embed([crop])[0], femb=m.embed([fc])[0] if fc is not None else None)
        if p is not None:
            sw = np.linalg.norm(p[1][5] - p[1][6]); th = np.linalg.norm((p[1][5] + p[1][6]) / 2 - (p[1][11] + p[1][12]) / 2) + 1e-6
            d['detected_view'] = 'back' if fc is None else ('side' if sw / th < 0.35 else 'q34')
        else:
            d['detected_view'] = ''
        info.append(d)

    # step 0: canonical anchors
    anchor = dict(pool)
    for c in sorted({d['char'] for d in info if d['view'] == 'front'}):
        best = None
        for d in [d for d in info if d['char'] == c and d['view'] == 'front']:
            ok = d['people'] == 1 and d['full_body'] and d['femb'] is not None and c in fnames
            if ok:
                fs = F @ d['femb']; own = float(fs[fnames.index(c)])
                other = max(float(s) for k, s in zip(fnames, fs) if k != c)
                d['own_sim'], d['best_other_sim'] = round(own, 3), round(other, 3)
                ok = own > other
            d['accepted'] = ok; d['detected_view'] = 'front'
            if ok and (best is None or d['own_sim'] > best['own_sim']): best = d
        if best is not None:
            anchor[c] = best['emb']
    names = sorted(anchor); P = np.stack([anchor[c] for c in names])

    # step 1: identity filter for the view candidates
    for d in [d for d in info if d['view'] != 'front']:
        s = P @ d['emb']; own = float(s[names.index(d['char'])])
        other = max(float(v) for k, v in zip(names, s) if k != d['char'])
        d['own_sim'], d['best_other_sim'] = round(own, 3), round(other, 3)
        d['accepted'] = d['people'] == 1 and d['full_body'] and own > other
    # step 2: pick N_REF views by maximal marginal relevance: similar to the anchor, but as different
    # from the views already picked as possible (= covers the most new viewpoints). The canonical front
    # (if any) competes like any other view.
    chosen = {}
    for c in sorted({d['char'] for d in info}):
        cand = [d for d in info if d['char'] == c and d.get('accepted')]
        for d in cand:
            if d['view'] == 'front': d['own_sim'] = round(float(anchor[c] @ d['emb']), 3)
        pick = []
        while cand and len(pick) < N_REF:
            def score(d): return d['own_sim'] - (max(float(d['emb'] @ q['emb']) for q in pick) if pick else 0)
            b = max(cand, key=score); pick.append(b); cand.remove(b)
        chosen[c] = pick
        for i, d in enumerate(pick):
            d['selected'] = True; d['rank'] = i + 1
            cv2.imwrite(rf'{ROOT}\refs\{c}_ref{i + 1}.png', pad23(imread(d['file'])))

    cols = ['char', 'view', 'idx', 'detected_view', 'people', 'full_body', 'face_found', 'own_sim',
            'best_other_sim', 'accepted', 'selected', 'rank']
    with open(ROOT + r'\views\selection.csv', 'w', newline='', encoding='utf-8') as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction='ignore'); w.writeheader()
        for d in info: d.setdefault('selected', False); w.writerow(d)
    for c in sorted({d['char'] for d in info}):
        band = lambda: np.full((80, 240, 3), 255, np.uint8)  # white label band under each tile
        con = band(); cv2.putText(con, 'concept', (40, 52), 0, 1.0, (0, 0, 0), 2)
        tiles = [cv2.vconcat([cv2.resize(pad23(imread(glob.glob(CONCEPTS + rf'\{c}*.png')[0])), (240, 360)), con])]
        for d in [d for d in info if d['char'] == c]:
            t = cv2.resize(pad23(imread(d['file'])), (240, 360))
            col = (0, 160, 0) if d['selected'] else ((128, 128, 128) if d['accepted'] else (0, 0, 255))
            cv2.rectangle(t, (0, 0), (239, 359), col, 8)
            lab = band()
            cv2.putText(lab, f"{d['view']}{d['idx']}", (10, 32), 0, 0.95, col, 2)
            cv2.putText(lab, f"{d.get('own_sim', 0):.2f} / {d.get('best_other_sim', 0):.2f}", (10, 70), 0, 0.95, col, 2)
            tiles.append(cv2.vconcat([t, lab]))
        cv2.imwrite(rf'{ROOT}\views\sheet_{c}.jpg', cv2.hconcat(tiles))
    for d in info: print({k: d.get(k) for k in cols})
    print({c: [os.path.basename(d['file']) for d in p] for c, p in chosen.items()})


if __name__ == '__main__':
    main()
