"""Figures for the multi-view pilot.
 fig_pilot_B.png      : clip B, rows = input / single / multi (Elements) x2 / multi (direct) x2, 5 time points
 fig_pilot_views.png  : view sheets of c12 and c18 (concept, candidates; green = selected, grey = passed, red = rejected)
"""
import cv2, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
plt.rcParams['font.family'] = 'Malgun Gothic'

P = r'D:\thesis_work\pilot'
OUT = r'D:\thesis_work\results\pilot'
T = [0.3, 0.45, 0.6, 0.75, 0.9]


def grab(path, fracs):
    cap = cv2.VideoCapture(path); n = int(cap.get(7)); want = {int(n * f): i for i, f in enumerate(fracs)}
    out = [None] * len(fracs); k = 0
    while k <= max(want):
        ok, f = cap.read()
        if not ok: break
        if k in want: out[want[k]] = cv2.cvtColor(f, cv2.COLOR_BGR2RGB)
        k += 1
    return out


rows = [('입력 동작 영상', P + r'\input\mB.mp4'), ('단일 참조', P + r'\output\pB_single.mp4'),
        ('다중뷰·Elements (1회)', P + r'\output\pB_multi.mp4'), ('다중뷰·Elements (2회)', P + r'\output\pB_multi_r2.mp4'),
        ('다중뷰·직접 입력 (1회)', P + r'\output\pB_multi_direct.mp4'), ('다중뷰·직접 입력 (2회)', P + r'\output\pB_multi_direct_r2.mp4')]
fig, ax = plt.subplots(len(rows), len(T), figsize=(15, 1.35 * len(rows)))
for r, (name, path) in enumerate(rows):
    for c, im in enumerate(grab(path, T)):
        ax[r, c].imshow(im); ax[r, c].set_xticks([]); ax[r, c].set_yticks([])
        if r == 0: ax[r, c].set_title(f'{T[c] * 5:.1f}초', fontsize=20)
    ax[r, 0].set_ylabel(name.replace(' (', '\n('), fontsize=20, rotation=0, ha='right', va='center')
plt.tight_layout(); plt.savefig(OUT + r'\fig_pilot_B.png', dpi=130, bbox_inches='tight')

fig, ax = plt.subplots(2, 1, figsize=(15, 6.2))
for i, c in enumerate(['c12', 'c18']):
    im = cv2.cvtColor(cv2.imread(P + rf'\views\sheet_{c}.jpg'), cv2.COLOR_BGR2RGB)
    ax[i].imshow(im); ax[i].axis('off'); ax[i].set_title(f'{c}: 맨 왼쪽은 원본 컨셉', fontsize=18, loc='left')
plt.tight_layout(); plt.savefig(OUT + r'\fig_pilot_views.png', dpi=130, bbox_inches='tight')
print('ok')
