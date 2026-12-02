#!/usr/bin/env python
"""
Figures 7 to 10, routing distribution against performance across the seven
graph configurations.

These must be regenerated: Figure 9's right axis runs to 1.000 and shows the
Core correlations of 0.958 and 0.975 that the Table 4 arithmetic shows are
unattainable. The routing coefficients are now recorded directly by the
model at evaluation time, with an across-batch standard deviation, so the
bars are measurements rather than derived quantities.

  Figure 7   routing distribution with Core Set RMSE
  Figure 8   routing distribution with Holdout Set RMSE
  Figure 9   routing distribution with Core Set Rp
  Figure 10  routing distribution with Holdout Set Rp

Layout follows the published figures: stacked routing coefficients on the
left axis, two stacks per configuration for ImmuDeCaps and ImmuDeCaps-CR,
with performance overlaid as dotted lines on the right axis. The three
coefficients sum to one by construction, since they are a softmax.

Usage
  python make_figures_7_10.py --results "*sweep*_results.csv" --outdir figures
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

CFG = ['P', 'L', 'I', 'PL', 'PI', 'LI', 'PLI']
MODELS = ['ImmuDeCaps', 'ImmuDeCaps-CR']

# channel colours match the published figures; the CR stack is the same hue
# hatched, so the pair reads as one model family per configuration
CHANNELS = [
    ('intra_protein_attention',   'P', '#1f77b4', '#9ecae1'),
    ('intra_ligand_attention',    'L', '#ff7f0e', '#fdbe85'),
    ('inter_connection_attention', 'I', '#2ca02c', '#a1d99b'),
]
HATCH = {'ImmuDeCaps': '', 'ImmuDeCaps-CR': '///'}
LINE = {'ImmuDeCaps': ('#00205b', 'o', ':'),
        'ImmuDeCaps-CR': ('#5bc0de', 's', ':')}
TEXT, MUTED, GRID = '#191919', '#555555', '#d9d9d9'

FIGS = [
    ('core', 'rmse', 'RMSE', 'figure_07_routing_core_rmse',
     'RMSE vs graph configuration with routing distribution, 2016 Core Set'),
    ('holdout', 'rmse', 'RMSE', 'figure_08_routing_holdout_rmse',
     'RMSE vs graph configuration with routing distribution, 2019 Holdout Set'),
    ('core', 'rp', '$R_p$', 'figure_09_routing_core_rp',
     '$R_p$ vs graph configuration with routing distribution, 2016 Core Set'),
    ('holdout', 'rp', '$R_p$', 'figure_10_routing_holdout_rp',
     '$R_p$ vs graph configuration with routing distribution, 2019 Holdout Set'),
]


def style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Nimbus Roman'],
        'font.size': 8.5, 'axes.labelsize': 9, 'legend.fontsize': 6.6,
        'xtick.labelsize': 9, 'ytick.labelsize': 8,
        'axes.edgecolor': MUTED, 'axes.linewidth': 0.8,
        'axes.labelcolor': TEXT, 'text.color': TEXT,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'hatch.linewidth': 0.6,
    })


def load(pattern):
    files = sorted(set(glob.glob(pattern)))
    if not files:
        sys.exit(f"no files match {pattern}")
    d = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    d = d[d.model.isin(MODELS) & d.combination.isin(CFG)]
    need = [f'{s}_{c}' for s in ('core', 'holdout') for c, _, _, _ in CHANNELS]
    missing = [c for c in need if c not in d.columns]
    if missing:
        sys.exit("routing columns absent from the results: "
                 f"{missing[:3]}...\nRe-run with the current "
                 "immudecaps_capacity_v2.py, which records them.")
    print(f"{len(files)} files, {len(d)} capsule rows")
    return d


def build(d, es, metric, mlabel, base, title, outdir):
    fig, ax = plt.subplots(figsize=(7.0, 3.9))
    ax2 = ax.twinx()
    w, xs = 0.34, np.arange(len(CFG))

    for mi, model in enumerate(MODELS):
        off = (mi - 0.5) * w
        bottom = np.zeros(len(CFG))
        for col, letter, c_main, c_alt in CHANNELS:
            vals = np.array([
                d[(d.combination == c) & (d.model == model)]
                [f'{es}_{col}'].mean() for c in CFG], float)
            vals = np.nan_to_num(vals)
            ax.bar(xs + off, vals, w * 0.9, bottom=bottom,
                   color=(c_main if model == 'ImmuDeCaps' else c_alt),
                   hatch=HATCH[model], edgecolor='white', linewidth=0.6,
                   zorder=3)
            bottom += vals

    allp = []
    for model in MODELS:
        colour, marker, ls = LINE[model]
        perf = np.array([
            d[(d.combination == c) & (d.model == model)]
            [f'{es}_{metric}'].mean() for c in CFG], float)
        allp.append(perf)
        ax2.plot(xs, perf, color=colour, marker=marker, markersize=4.5,
                 linewidth=1.3, linestyle=ls, markeredgecolor='white',
                 markeredgewidth=0.5, zorder=6)
    # Pad the right axis. Auto-scaling fits it to the data range exactly,
    # which turns a spread of a few hundredths into a dramatic zigzag and
    # overstates differences between configurations.
    allp = np.concatenate([a[np.isfinite(a)] for a in allp])
    lo, hi = float(allp.min()), float(allp.max())
    pad = max(0.45 * (hi - lo), 0.02)
    ax2.set_ylim(lo - pad, hi + pad)

    ax.set_xticks(xs); ax.set_xticklabels(CFG)
    ax.set_xlabel('Graph configuration')
    ax.set_ylabel('Routing coefficients (stacked)')
    ax.set_ylim(0, 1.02)
    ax2.set_ylabel(f'{mlabel}' + (' (pK units)' if metric == 'rmse' else ''))
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    for a in (ax, ax2):
        a.spines['top'].set_visible(False)
        a.tick_params(length=3, width=0.8)
    fig.suptitle(title, y=1.10, fontsize=9.5)

    handles = []
    for col, letter, c_main, c_alt in CHANNELS:
        handles.append(Patch(facecolor=c_main, edgecolor='white',
                             label=f'ImmuDeCaps: routing to {letter}'))
        handles.append(Patch(facecolor=c_alt, hatch='///', edgecolor='white',
                             label=f'ImmuDeCaps-CR: routing to {letter}'))
    for model in MODELS:
        colour, marker, ls = LINE[model]
        handles.append(Line2D([0], [0], color=colour, marker=marker,
                              linestyle=ls, markersize=4,
                              label=f'{model} {mlabel}'))
    fig.legend(handles=handles, frameon=False, ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, 1.07), handlelength=1.4,
               columnspacing=1.1, labelspacing=0.3)

    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'{base}.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)


def table(d, outdir):
    rows = []
    for model in MODELS:
        for c in CFG:
            s = d[(d.combination == c) & (d.model == model)]
            if s.empty:
                continue
            r = {'Model': model, 'Configuration': c, 'Seeds': len(s)}
            for col, letter, _, _ in CHANNELS:
                for es in ('core', 'holdout'):
                    r[f'{es} routing {letter}'] = round(
                        float(s[f'{es}_{col}'].mean()), 4)
            tot = sum(r[f'core routing {l}'] for _, l, _, _ in CHANNELS)
            r['core routing sum'] = round(tot, 4)
            for es in ('core', 'holdout'):
                r[f'{es} RMSE'] = round(float(s[f'{es}_rmse'].mean()), 3)
                r[f'{es} Rp'] = round(float(s[f'{es}_rp'].mean()), 3)
            rows.append(r)
    t = pd.DataFrame(rows)
    p = os.path.join(outdir, 'figures_7_10_values.csv')
    t.to_csv(p, index=False)
    print(f"  wrote {p}")
    bad = t[(t['core routing sum'] - 1.0).abs() > 0.01]
    print("\nrouting coefficients sum to 1 in every row:" if bad.empty
          else "\nWARNING, routing coefficients do not sum to 1 in:")
    if not bad.empty:
        print(bad[['Model', 'Configuration', 'core routing sum']]
              .to_string(index=False))
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--results', default='*sweep*_results.csv')
    ap.add_argument('--outdir', default='figures')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    style()
    d = load(a.results)
    for es, metric, mlabel, base, title in FIGS:
        print(f"\n{title}")
        build(d, es, metric, mlabel, base, title, a.outdir)
    print()
    t = table(d, a.outdir)
    print()
    cols = ['Model', 'Configuration', 'core routing P', 'core routing L',
            'core routing I', 'core RMSE', 'core Rp']
    print(t[[c for c in cols if c in t.columns]].to_string(index=False))


if __name__ == '__main__':
    main()
