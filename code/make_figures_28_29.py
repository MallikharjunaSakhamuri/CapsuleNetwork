#!/usr/bin/env python
"""
Builds the replacement Figures 28 and 29 and the replacement Table C.7.

Figure 28  Mean routing coefficients by graph configuration.
           Grouped bar chart, seven configurations, three edge-type capsules.
           Source: the *_results.csv files written by immudecaps_capacity_v2.py
           across a seven-configuration sweep.

Figure 29  Effect of removing interaction edges at inference.
           Grouped bar chart, two panels (Core, Holdout), three conditions.
           Source: the CSV written by edge_perturbation_eval.py.

Table C.7  Per-configuration RMSE, Rp and routing allocation, as CSV and as a
           LaTeX tabular, written from the same dataframe that produced
           Figure 28 so the figure and the table cannot disagree.

Usage
  python make_figures_28_29.py \
      --sweep "immudecaps_*_results.csv" \
      --perturbation perturbation_immudecaps.csv \
      --outdir figures

Only one of --sweep and --perturbation is required; each drives its own figure.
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
from matplotlib.ticker import MultipleLocator

# ----------------------------------------------------------------------
# Palette: categorical slots 1 to 3 of the validated default palette.
# Validated with scripts/validate_palette.js, light mode, --pairs all:
#   lightness band PASS, chroma floor PASS,
#   worst all-pairs CVD dE 12.6 (deutan), worst normal-vision dE 23.0,
#   contrast WARN on slots 2 and 3, which obliges relief. Relief is supplied
#   two ways here: direct value labels on every bar, and Table C.7 as the
#   table view. Hatching is added as secondary encoding so the figures survive
#   greyscale printing and colour-blind readers without relying on hue.
# ----------------------------------------------------------------------
BLUE, ORANGE, AQUA = '#257de0', '#f47230', '#00b894'
TEXT = '#191919'
MUTED = '#666666'
GRID = '#d9d9d9'

CONFIGS = ['P', 'L', 'I', 'PL', 'PI', 'LI', 'PLI']

ROUTING = [
    ('core_intra_protein_attention', 'Intra-protein', BLUE, '///'),
    ('core_intra_ligand_attention', 'Intra-ligand', ORANGE, '\\\\\\'),
    ('core_inter_connection_attention', 'Protein-ligand interaction', AQUA, 'xxx'),
]

CONDITIONS = [
    ('full', 'Full PLI graph', BLUE, '///'),
    ('no_inter', 'Interaction edges removed', ORANGE, '\\\\\\'),
    ('rand_intra', 'Random intra-molecular edges removed\n(degree-matched control)',
     AQUA, 'xxx'),
]


def style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Nimbus Roman'],
        'font.size': 9,
        'axes.labelsize': 9,
        'axes.titlesize': 10,
        'legend.fontsize': 8,
        'xtick.labelsize': 9,
        'ytick.labelsize': 8,
        'axes.edgecolor': MUTED,
        'axes.linewidth': 0.8,
        'axes.labelcolor': TEXT,
        'text.color': TEXT,
        'xtick.color': MUTED,
        'ytick.color': MUTED,
        'figure.dpi': 300,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'hatch.linewidth': 0.6,
    })


def recede(ax, ymajor=None):
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.xaxis.grid(False)
    if ymajor:
        ax.yaxis.set_major_locator(MultipleLocator(ymajor))
    ax.tick_params(length=3, width=0.8)


# ----------------------------------------------------------------------
def load_sweep(pattern):
    files = sorted(glob.glob(pattern))
    if not files:
        sys.exit(f"no files match {pattern}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    print(f"sweep: {len(files)} file(s), {len(df)} run row(s)")
    missing = [k for k, _, _, _ in ROUTING if k not in df.columns]
    if missing:
        sys.exit("sweep CSVs lack routing columns "
                 f"{missing}. Re-run with the current "
                 "immudecaps_capacity_v2.py, which records them.")
    have = [c for c in CONFIGS if c in set(df.combination)]
    absent = [c for c in CONFIGS if c not in have]
    if absent:
        print(f"  WARNING: no runs for configuration(s) {absent}; "
              "those groups will be blank")
    return df, have


def figure_28(df, have, outdir, model=None):
    if model:
        df = df[df.model == model]
        if df.empty:
            sys.exit(f"no rows for model {model}")
    mname = sorted(df.model.unique())
    title_model = mname[0] if len(mname) == 1 else ' and '.join(mname)

    # Aggregation order, as stated in Appendix C: within-run means first
    # (already per-batch averaged by evaluate), then across seeds.
    g = df.groupby('combination')
    fig, ax = plt.subplots(figsize=(6.9, 2.9))
    w = 0.26
    xs = np.arange(len(have))

    means, errs = [], []
    for col, _, _, _ in ROUTING:
        means.append(np.array([g.get_group(c)[col].mean() for c in have],
                              float))
        # error bar: across-batch SD recorded per run, averaged over seeds;
        # falls back to the across-seed SD when the SD column is absent
        sdcol = col + '_sd'
        if sdcol in df.columns:
            e = np.array([g.get_group(c)[sdcol].mean() for c in have], float)
        else:
            e = np.array([g.get_group(c)[col].std(ddof=1) for c in have],
                         float)
        errs.append(np.nan_to_num(e))
    means, errs = np.vstack(means), np.vstack(errs)

    for i, (col, label, colour, hatch) in enumerate(ROUTING):
        off = (i - 1) * w
        ax.bar(xs + off, means[i], w * 0.92, yerr=errs[i], capsize=2,
               color=colour, hatch=hatch, edgecolor='white', linewidth=0.8,
               error_kw=dict(ecolor=MUTED, elinewidth=0.7, capthick=0.7),
               label=label, zorder=3)

    # Selective direct labels: the dominant channel in each configuration,
    # which is the quantity the section's claim rests on. The remaining values
    # are in Table C.7, which is also the table view the contrast WARN on
    # slots 2 and 3 of the palette obliges.
    top = means.argmax(axis=0)
    for j in range(len(have)):
        i = int(top[j])
        ax.text(xs[j] + (i - 1) * w, means[i, j] + errs[i, j] + 0.03,
                f"{means[i, j]:.2f}", ha='center', va='bottom',
                fontsize=7, color=TEXT, zorder=4)

    ax.set_xticks(xs)
    ax.set_xticklabels(have)
    ax.set_xlabel('Graph configuration')
    ax.set_ylabel('Mean routing coefficient')
    ax.set_ylim(0, 1.0)
    recede(ax, ymajor=0.2)
    ax.legend(frameon=False, ncol=3, loc='upper center',
              bbox_to_anchor=(0.5, 1.26), handlelength=1.6,
              columnspacing=1.2)
    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'figure_28_routing_coefficients.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)
    return title_model


def table_c7(df, have, outdir):
    rows = []
    for c in have:
        s = df[df.combination == c]
        r = {'Configuration': c, 'Model': ', '.join(sorted(s.model.unique())),
             'Seeds': len(s)}
        for lab, col in (('Core RMSE', 'core_rmse'), ('Core Rp', 'core_rp'),
                         ('Holdout RMSE', 'holdout_rmse'),
                         ('Holdout Rp', 'holdout_rp')):
            r[lab] = round(float(s[col].mean()), 3)
            if len(s) > 1:
                r[lab + ' SD'] = round(float(s[col].std(ddof=1)), 3)
        for col, lab, _, _ in ROUTING:
            r[lab] = round(float(s[col].mean()), 3)
        r['Core n'] = int(s['core_n'].iloc[0])
        r['Holdout n'] = int(s['holdout_n'].iloc[0])
        rows.append(r)
    t = pd.DataFrame(rows)
    p = os.path.join(outdir, 'table_C7_per_configuration.csv')
    t.to_csv(p, index=False)
    print(f"  wrote {p}")

    cols = ['Configuration', 'Core RMSE', 'Core Rp', 'Holdout RMSE',
            'Holdout Rp', 'Intra-protein', 'Intra-ligand',
            'Protein-ligand interaction']
    cols = [c for c in cols if c in t.columns]
    tex = t[cols].to_latex(index=False, escape=True, float_format='%.3f')
    p = os.path.join(outdir, 'table_C7_per_configuration.tex')
    with open(p, 'w') as fh:
        fh.write(tex)
    print(f"  wrote {p}")
    print()
    print(t[cols].to_string(index=False))
    return t


# ----------------------------------------------------------------------
def figure_29(path, outdir):
    df = pd.read_csv(path)
    print(f"perturbation: {len(df)} row(s) from {path}")
    models = sorted(df.model.unique())
    sets = [s for s in ('core', 'holdout') if s in set(df.eval_set)]

    # Two rows. RMSE alone understates the effect: error rises modestly while
    # the correlation is destroyed, and the second row is what carries that.
    metrics = [('rmse', 'RMSE (pK units)', 0.25),
               ('rp', 'Pearson correlation', 0.25)]
    fig, axes = plt.subplots(len(metrics), len(sets),
                             figsize=(6.6, 5.4), sharey='row',
                             squeeze=False)
    w = 0.24
    xs = np.arange(len(models))

    for row, (metric, ylab, step) in enumerate(metrics):
        mn, mx = float(df[metric].min()), float(df[metric].max())
        span = mx - min(0.0, mn)
        # headroom for the two-line value labels, below the axis as well as
        # above it, so a negative bar's label cannot land on the tick labels
        lo = min(0.0, mn - 0.30 * span)
        hi = mx + 0.22 * span
        for col, es in enumerate(sets):
            ax = axes[row][col]
            sub = df[df.eval_set == es]
            base = {m: sub[(sub.model == m) & (sub.condition == 'full')]
                    [metric].mean() for m in models}
            for i, (cond, label, colour, hatch) in enumerate(CONDITIONS):
                vals, errs = [], []
                for m in models:
                    r = sub[(sub.model == m) & (sub.condition == cond)]
                    vals.append(float(r[metric].mean()) if len(r) else np.nan)
                    e = (float(r['rmse_sd_over_reps'].mean())
                         if metric == 'rmse' and 'rmse_sd_over_reps' in r
                         and len(r) else 0.0)
                    errs.append(e)
                vals, errs = np.array(vals, float), np.nan_to_num(errs)
                off = (i - 1) * w
                ax.bar(xs + off, vals, w * 0.92, yerr=errs, capsize=2,
                       color=colour, hatch=hatch, edgecolor='white',
                       linewidth=0.8,
                       label=label if (row == 0 and col == 0) else None,
                       error_kw=dict(ecolor=MUTED, elinewidth=0.7,
                                     capthick=0.7),
                       zorder=3)
                for x, v, m in zip(xs + off, vals, models):
                    if not np.isfinite(v):
                        continue
                    d = v - base[m]
                    txt = (f"{v:.3f}" if cond == 'full'
                           else f"{v:.3f}\n{d:+.3f}")
                    va = 'bottom' if v >= 0 else 'top'
                    pad = 0.012 * (hi - lo) * (1 if v >= 0 else -1)
                    ax.text(x, v + pad, txt, ha='center', va=va,
                            fontsize=6.5, color=TEXT, linespacing=1.25,
                            zorder=4)

            ax.set_xticks(xs)
            ax.set_xticklabels(models if row == len(metrics) - 1
                               else [''] * len(models))
            if row == 0:
                ax.set_title('2016 Core Set' if es == 'core'
                             else '2019 Holdout Set', pad=6)
            recede(ax, ymajor=step)
            ax.set_ylim(lo, hi)
            if lo < 0:
                ax.axhline(0, color=MUTED, linewidth=0.8, zorder=2)
        axes[row][0].set_ylabel(ylab)

    fig.legend(frameon=False, ncol=3, loc='lower center',
               bbox_to_anchor=(0.5, -0.09), handlelength=1.6,
               columnspacing=1.4)
    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'figure_29_interaction_edge_ablation.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)

    piv = df.pivot_table(index=['model', 'eval_set'], columns='condition',
                         values=['rmse', 'delta_rmse'])
    p = os.path.join(outdir, 'figure_29_values.csv')
    piv.round(4).to_csv(p)
    print(f"  wrote {p}")
    print()
    print(piv.round(4).to_string())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--sweep', type=str, default='',
                    help='glob for the *_results.csv files of the '
                         'seven-configuration sweep')
    ap.add_argument('--model', type=str, default='',
                    help='restrict Figure 28 to one model name')
    ap.add_argument('--perturbation', type=str, default='',
                    help='CSV written by edge_perturbation_eval.py')
    ap.add_argument('--outdir', type=str, default='figures')
    a = ap.parse_args()

    if not a.sweep and not a.perturbation:
        sys.exit("give --sweep, --perturbation, or both")
    os.makedirs(a.outdir, exist_ok=True)
    style()

    if a.sweep:
        print("Figure 28 and Table C.7")
        df, have = load_sweep(a.sweep)
        figure_28(df, have, a.outdir, a.model or None)
        table_c7(df, have, a.outdir)
        print()

    if a.perturbation:
        print("Figure 29")
        figure_29(a.perturbation, a.outdir)


if __name__ == '__main__':
    main()
