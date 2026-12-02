#!/usr/bin/env python
"""
Rebuilds Figures 5 and 6, the motif concentration bias analysis, from the
seven-configuration sweep. One file per evaluation set, in the style of the
current manuscript figures.

  figure_05_motif_bias_core.pdf      2016 Core Set
  figure_06_motif_bias_holdout.pdf   2019 Holdout Set
  figures_5_6_values.csv             the numbers behind both

Reads the *_results.csv files written by immudecaps_capacity_v2.py and
immugraph_matched_v2.py. Both write the same column names, so one glob covers
all four models.

Two styles:
  --style dual   bars for Rp on the left axis, lines for RMSE on the right.
                 Matches the current manuscript figures. Default.
  --style split  two stacked panels, Rp above and RMSE below, one scale each.
                 Same colours and markers, no second axis.

Usage
  python make_figures_5_6.py --results "immu*_results.csv" --outdir figures
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

CONFIGS = ['P', 'L', 'I', 'PL', 'PI', 'LI', 'PLI']

# Colours and hatches follow the current manuscript figures so the rebuilt
# plots sit beside the unchanged ones without a visible style break.
MODELS = [
    ('ImmuGraph',     '#1f77b4', '//',   'o', '-'),
    ('SynImmuGraph',  '#ff7f0e', '..',   's', (0, (5, 2))),
    ('ImmuDeCaps',    '#2ca02c', '\\\\', '^', (0, (1.5, 1.5))),
    ('ImmuDeCaps-CR', '#b22222', 'xx',   'D', (0, (6, 1.5, 1.5, 1.5))),
]

TEXT, MUTED, GRID = '#191919', '#555555', '#d9d9d9'

SETS = {
    'core':    ('2016 Core Set Performance',    'figure_05_motif_bias_core'),
    'holdout': ('2019 Holdout Set Performance', 'figure_06_motif_bias_holdout'),
}


def style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Nimbus Roman'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'legend.fontsize': 7.5, 'xtick.labelsize': 9, 'ytick.labelsize': 8,
        'axes.edgecolor': MUTED, 'axes.linewidth': 0.8,
        'axes.labelcolor': TEXT, 'text.color': TEXT,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'hatch.linewidth': 0.6,
    })


def load(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    need = {'model', 'combination', 'core_rp', 'core_rmse',
            'holdout_rp', 'holdout_rmse'}
    missing = need - set(df.columns)
    if missing:
        sys.exit(f"results are missing columns {sorted(missing)}")
    print(f"{len(files)} file(s), {len(df)} run row(s)")
    return df


def series(df, model, metric):
    """Mean over seeds per configuration, NaN where a run is absent."""
    out, sd = [], []
    for c in CONFIGS:
        s = df[(df.model == model) & (df.combination == c)][metric]
        out.append(float(s.mean()) if len(s) else np.nan)
        sd.append(float(s.std(ddof=1)) if len(s) > 1 else 0.0)
    return np.array(out, float), np.nan_to_num(np.array(sd, float))


def report_missing(df):
    gaps = []
    for m, _, _, _, _ in MODELS:
        for c in CONFIGS:
            if df[(df.model == m) & (df.combination == c)].empty:
                gaps.append(f"{m}/{c}")
    if gaps:
        print(f"  WARNING: {len(gaps)} of {len(MODELS) * len(CONFIGS)} "
              f"model-configuration cells have no run:")
        print("    " + ", ".join(gaps))
    return gaps


def legend_handles():
    bars = [Patch(facecolor=c, hatch=h, edgecolor='white',
                  label=f'{m} ($R_p$)') for m, c, h, _, _ls in MODELS]
    lines = [Line2D([0], [0], color=c, marker=mk, markersize=4, linewidth=1.4,
                    linestyle=ls, label=f'{m} (RMSE)')
             for m, c, _, mk, ls in MODELS]
    # interleave so each model's two entries sit in the same legend column
    out = []
    for b, l in zip(bars, lines):
        out += [b, l]
    return out


def dual(df, es, outdir):
    title, base = SETS[es]
    fig, ax = plt.subplots(figsize=(7.0, 3.8))
    ax2 = ax.twinx()
    w = 0.2
    xs = np.arange(len(CONFIGS))

    for i, (m, colour, hatch, marker, ls) in enumerate(MODELS):
        rp, rpsd = series(df, m, f'{es}_rp')
        off = (i - 1.5) * w
        ax.bar(xs + off, rp, w * 0.9, yerr=rpsd, capsize=2,
               color=colour, hatch=hatch, edgecolor='white', linewidth=0.7,
               error_kw=dict(ecolor=MUTED, elinewidth=0.6, capthick=0.6),
               zorder=3)

    allr = []
    for i, (m, colour, hatch, marker, ls) in enumerate(MODELS):
        rmse, _ = series(df, m, f'{es}_rmse')
        allr.append(rmse)
        ax2.plot(xs, rmse, color=colour, marker=marker, markersize=4,
                 linewidth=1.3, linestyle=ls, markeredgecolor='white',
                 markeredgewidth=0.5, zorder=5)
    # pad the RMSE axis. Auto-scaling fits it to the data range exactly,
    # which magnifies every crossing into a visual spike.
    allr = np.concatenate([a[np.isfinite(a)] for a in allr])
    lo, hi = float(allr.min()), float(allr.max())
    pad = 0.45 * (hi - lo)
    ax2.set_ylim(lo - pad, hi + pad)

    ax.set_xticks(xs)
    ax.set_xticklabels(CONFIGS)
    # The published axis label reads "Models"; the axis is in fact the graph
    # configuration, and the label is corrected here.
    ax.set_xlabel('Graph configuration')
    ax.set_ylabel('$R_p$')
    ax2.set_ylabel('RMSE (pK units)')
    fig.suptitle(title, y=1.16, fontsize=10)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.set_ylim(0, 1.0)
    ax.spines['top'].set_visible(False)
    ax2.spines['top'].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    ax2.tick_params(length=3, width=0.8)

    # The legend sat inside the axes in the published figures and covered the
    # leftmost bars. It is moved above the plot.
    fig.legend(handles=legend_handles(), frameon=False, ncol=4,
               loc='upper center', bbox_to_anchor=(0.5, 1.08),
               handlelength=1.6, columnspacing=1.4, labelspacing=0.3)

    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'{base}.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)


def split(df, es, outdir):
    title, base = SETS[es]
    fig, axes = plt.subplots(2, 1, figsize=(7.0, 5.4), sharex=True)
    w = 0.2
    xs = np.arange(len(CONFIGS))

    for i, (m, colour, hatch, marker, ls) in enumerate(MODELS):
        rp, rpsd = series(df, m, f'{es}_rp')
        off = (i - 1.5) * w
        axes[0].bar(xs + off, rp, w * 0.9, yerr=rpsd, capsize=2,
                    color=colour, hatch=hatch, edgecolor='white',
                    linewidth=0.7,
                    error_kw=dict(ecolor=MUTED, elinewidth=0.6,
                                  capthick=0.6), zorder=3)
        rmse, rmsesd = series(df, m, f'{es}_rmse')
        axes[1].bar(xs + off, rmse, w * 0.9, yerr=rmsesd, capsize=2,
                    color=colour, hatch=hatch, edgecolor='white',
                    linewidth=0.7,
                    error_kw=dict(ecolor=MUTED, elinewidth=0.6,
                                  capthick=0.6), zorder=3)

    axes[0].set_ylabel('$R_p$')
    axes[1].set_ylabel('RMSE (pK units)')
    axes[1].set_xlabel('Graph configuration')
    axes[1].set_xticks(xs)
    axes[1].set_xticklabels(CONFIGS)
    fig.suptitle(title, y=1.06, fontsize=10)
    for ax in axes:
        ax.set_axisbelow(True)
        ax.yaxis.grid(True, color=GRID, linewidth=0.6)
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        ax.tick_params(length=3, width=0.8)
    axes[0].set_ylim(0, 1.0)

    handles = [Patch(facecolor=c, hatch=h, edgecolor='white', label=m)
               for m, c, h, _, _ls in MODELS]
    fig.legend(handles=handles, frameon=False, ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, 1.0), handlelength=1.6,
               columnspacing=1.8)

    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'{base}_split.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)


def table(df, outdir):
    rows = []
    for m, _c, _h, _mk, _ls in MODELS:
        for c in CONFIGS:
            s = df[(df.model == m) & (df.combination == c)]
            if s.empty:
                continue
            r = {'Model': m, 'Configuration': c, 'Seeds': len(s)}
            for lab, col in (('Core RMSE', 'core_rmse'),
                             ('Core Rp', 'core_rp'),
                             ('Holdout RMSE', 'holdout_rmse'),
                             ('Holdout Rp', 'holdout_rp')):
                r[lab] = round(float(s[col].mean()), 3)
                if len(s) > 1:
                    r[lab + ' SD'] = round(float(s[col].std(ddof=1)), 3)
            rows.append(r)
    t = pd.DataFrame(rows)
    p = os.path.join(outdir, 'figures_5_6_values.csv')
    t.to_csv(p, index=False)
    print(f"  wrote {p}")
    print()
    print(t.to_string(index=False))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', type=str, default='immu*_results.csv')
    ap.add_argument('--style', choices=['dual', 'split', 'both'],
                    default='dual')
    ap.add_argument('--outdir', type=str, default='figures')
    a = ap.parse_args()

    os.makedirs(a.outdir, exist_ok=True)
    style()
    df = load(a.results)
    report_missing(df)

    for es in ('core', 'holdout'):
        print(f"\n{SETS[es][0]}")
        if a.style in ('dual', 'both'):
            dual(df, es, a.outdir)
        if a.style in ('split', 'both'):
            split(df, es, a.outdir)

    print()
    table(df, a.outdir)


if __name__ == '__main__':
    main()
