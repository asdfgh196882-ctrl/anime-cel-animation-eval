"""Aggregate summary.csv files into tables and figures for the report.
usage: python analyze.py <out_dir> <summary.csv> [<summary.csv> ...]
"""
import json, os, sys
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

plt.rcParams['font.family'] = 'Malgun Gothic'
plt.rcParams['axes.unicode_minus'] = False

METHOD_LABEL = {'comfy_pass1': 'ComfyUI 1차', 'comfy_pass2': 'ComfyUI 2차(얼굴 보정)', 'kling': 'Kling'}
METHOD_COLOR = {'comfy_pass1': '#9aa5b1', 'comfy_pass2': '#3b6ea5', 'kling': '#d9822b'}
METRICS = [
    ('pose_angle_err_mean', '포즈 방향각 오차(°) ↓'),
    ('identity_sim_mean', '컨셉 외형 유사도 ↑'),
    ('identity_sim_std', '외형 유사도 표준편차 ↓'),
    ('face_detect_rate', '얼굴 탐지율 ↑'),
    ('temporal_adjacent_sim', '인접 프레임 유사도 ↑'),
]


def main(out, paths):
    os.makedirs(out, exist_ok=True)
    df = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    df['set'] = np.where(df['sample_id'].str[1:].astype(int) <= 10, 'A', 'B')
    methods = [m for m in METHOD_LABEL if m in set(df['method'])]

    # Table: mean ± std per method (overall and per set)
    cols = [m for m, _ in METRICS] + ['pose_within_20deg', 'identity_sim_min', 'face_sim_mean', 'gen_person_detect_rate']
    tab = df.groupby('method')[cols].agg(['mean', 'std']).loc[methods]
    tab.to_csv(os.path.join(out, 'table_overall.csv'), encoding='utf-8-sig')
    df.groupby(['set', 'method'])[cols].mean().to_csv(os.path.join(out, 'table_by_set.csv'), encoding='utf-8-sig')

    # Paired comparison pass1 vs pass2 (same clips): mean diff + Wilcoxon
    from scipy.stats import wilcoxon
    paired = []
    pv = df.pivot_table(index='sample_id', columns='method', values=cols)
    for a, b in [('comfy_pass1', 'comfy_pass2'), ('comfy_pass2', 'kling'), ('comfy_pass1', 'kling')]:
        if a in methods and b in methods:
            for c in cols:
                x, y = pv[(c, a)], pv[(c, b)]
                ok = x.notna() & y.notna()
                if ok.sum() >= 5:
                    try:
                        p = wilcoxon(x[ok], y[ok]).pvalue
                    except ValueError:
                        p = np.nan
                    paired.append({'A': a, 'B': b, 'metric': c, 'n': int(ok.sum()),
                                   'mean_A': x[ok].mean(), 'mean_B': y[ok].mean(),
                                   'diff_B_minus_A': (y[ok] - x[ok]).mean(), 'wilcoxon_p': p})
    pd.DataFrame(paired).to_csv(os.path.join(out, 'paired_tests.csv'), index=False, encoding='utf-8-sig')

    # Figure 1: overall bars, on the clips every method has (so all bars average the same clips)
    common = set.intersection(*[set(df[df.method == k].sample_id) for k in methods])
    dc = df[df.sample_id.isin(common)]
    dc.groupby('method')[cols].agg(['mean', 'std']).loc[methods].to_csv(
        os.path.join(out, 'table_common_clips.csv'), encoding='utf-8-sig')
    dc.groupby(['set', 'method'])[cols].mean().to_csv(os.path.join(out, 'table_common_by_set.csv'), encoding='utf-8-sig')
    fig, axes = plt.subplots(1, len(METRICS), figsize=(3.2 * len(METRICS), 3.4))
    for ax, (m, lab) in zip(axes, METRICS):
        g = dc.groupby('method')[m]
        mu, sd = g.mean().reindex(methods), g.std().reindex(methods)
        ax.bar(range(len(methods)), mu, yerr=sd, color=[METHOD_COLOR[k] for k in methods], capsize=3)
        ax.set_xticks(range(len(methods)), [METHOD_LABEL[k].replace('(', '\n(') for k in methods], fontsize=8)
        ax.set_title(lab, fontsize=10)
        ax.spines[['top', 'right']].set_visible(False)
    fig.tight_layout(); fig.savefig(os.path.join(out, 'fig_overall.png'), dpi=200); plt.close(fig)

    # Figure 2: per-clip pose error and identity
    for m, lab in [METRICS[0], METRICS[1], METRICS[3]]:
        fig, ax = plt.subplots(figsize=(10, 3.2))
        ids = sorted(df['sample_id'].unique())
        w = 0.8 / len(methods)
        for k, meth in enumerate(methods):
            s = df[df['method'] == meth].set_index('sample_id')[m].reindex(ids)
            ax.bar(np.arange(len(ids)) + k * w, s, w, label=METHOD_LABEL[meth], color=METHOD_COLOR[meth])
        ax.set_xticks(np.arange(len(ids)) + w * (len(methods) - 1) / 2, ids, fontsize=8)
        ax.axvline(10.5 + w, color='k', lw=0.6, ls='--')
        top = ax.get_ylim()[1] * 1.12; ax.set_ylim(0, top)
        ax.text(5, top * 0.95, '세트 A: 캐릭터 고정, 동작 변화', ha='center', fontsize=8)
        ax.text(14.5, top * 0.95, '세트 B: 동작 고정, 캐릭터 변화', ha='center', fontsize=8)
        ax.set_ylabel(lab)
        ax.legend(fontsize=8, frameon=False, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=len(methods))
        ax.spines[['top', 'right']].set_visible(False)
        fig.tight_layout(); fig.savefig(os.path.join(out, f'fig_per_clip_{m}.png'), dpi=200); plt.close(fig)

    print(tab.round(3).to_string())
    print(pd.DataFrame(paired).round(4).to_string())


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2:])
