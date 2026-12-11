"""Qualitative figure: for a sample, show concept image + driving / method frames at a few
time points, plus the per-frame identity similarity curve of each method.
usage: python make_examples.py <sample_id> <out.png> [method=dir ...]
default methods: ComfyUI pass1/pass2 from the capstone extraction (+ kling if given).
"""
import glob, json, os, sys
import cv2
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False
CAP = r'D:\thesis_work\data\capstone'
RES = r'D:\thesis_work\results'


def frames(d):
    return sorted(glob.glob(os.path.join(d, '*.png')))


def im(p, h=260):
    x = cv2.cvtColor(cv2.imdecode(np.fromfile(p, np.uint8), 1), cv2.COLOR_BGR2RGB)
    return cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h))


def main(sid, out, extra):
    man = pd.read_csv(r'D:\thesis_work\data\manifest_capstone.csv')
    concept = man[man.sample_id == sid].concept.iloc[0]
    rows = [('동작 영상', os.path.join(CAP, sid, 'panel0'), None),
            ('ComfyUI 1차', os.path.join(CAP, sid, 'panel1'), 'comfy_pass1'),
            ('ComfyUI 2차', os.path.join(CAP, sid, 'panel2'), 'comfy_pass2')]
    for e in extra:
        k, v = e.split('=', 1); rows.append(('Kling', v, k))
    T = 5
    fig = plt.figure(figsize=(2.0 * (T + 1) + 4, 2.3 * len(rows)))
    gs = fig.add_gridspec(len(rows), T + 2, width_ratios=[1] * (T + 1) + [2.2])
    ax = fig.add_subplot(gs[:, 0]); ax.imshow(im(concept, 400)); ax.set_title('컨셉 이미지', fontsize=9); ax.axis('off')
    for r, (lab, d, meth) in enumerate(rows):
        fs = frames(d)
        for t in range(T):
            ax = fig.add_subplot(gs[r, t + 1])
            ax.imshow(im(fs[int(len(fs) * (t + 0.5) / T)])); ax.axis('off')
            if t == 0:
                ax.text(-0.08, 0.5, lab, transform=ax.transAxes, rotation=90, va='center', ha='right', fontsize=9)
    ax = fig.add_subplot(gs[:, -1])
    for lab, d, meth in rows[1:]:
        tag = 'capstone' if meth.startswith('comfy') else 'kling'
        fp = os.path.join(RES, tag, 'frames', f'{sid}__{meth}.json')
        if os.path.exists(fp):
            s = json.load(open(fp))['identity_sim']
            ax.plot(np.linspace(0, 1, len(s)), s, label=lab)
    ax.set_xlabel('정규화 시간'); ax.set_ylabel('컨셉 외형 유사도'); ax.legend(fontsize=8, frameon=False)
    ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(out, dpi=170); plt.close(fig)
    print('saved', out)


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
