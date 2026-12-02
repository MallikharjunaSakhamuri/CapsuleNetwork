#!/usr/bin/env python
"""
Representation separation metrics and Figure 14, Comments 6.1 and 6.9.

Two changes from the published analysis.

First, the metrics are computed in the embedding space, not on a UMAP
projection. The published values come from a file named for UMAP
coordinates. A silhouette coefficient is a distance statistic, and UMAP does
not preserve distances; it optimises a neighbourhood objective and the
global geometry of its output is not metric. A silhouette computed on UMAP
output therefore describes the projection rather than the representation.
Computing it on the embeddings removes that objection, and the projection is
retained only for display.

Second, every value carries an uncertainty and a null. A silhouette is
bounded and always returns a number, including for a partition with no
structure at all, so a bare value cannot be interpreted. Each is reported
with a bootstrap interval and against a label-permutation null, which is the
distribution of the same statistic under no association between the labels
and the embedding.

What this does and does not establish, which is the substance of Comment
6.1: these are statements about the geometry of the representation. They do
not establish a difference in predictive error between subgroups. The
subgroup error question is answered by groupwise_error_analysis.py, and the
manuscript text and the Highlights are aligned to that division.

Usage
  python cluster_separation_metrics.py --embeddings embeddings \
      --annotations bias_annotations.csv --outdir figures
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
from matplotlib.patches import Patch

from sklearn.metrics import silhouette_score

MODELS = [
    ('ImmuGraph',     '#1f77b4', '//'),
    ('SynImmuGraph',  '#ff7f0e', '..'),
    ('ImmuDeCaps',    '#2ca02c', '\\\\'),
    ('ImmuDeCaps-CR', '#b22222', 'xx'),
]
# the three bias categories of the published figure, and the annotation
# column each is derived from
CATEGORIES = [
    # The annotations column is pfam_accessions, holding the set of Pfam
    # domains on the chain. Each distinct combination is treated as one
    # group, which is the right grouping for a clustering statistic: two
    # chains with the same domain architecture belong together.
    ('Protein family', 'pfam_accessions', None),
    ('Ligand frequency', 'ligand_frequency_band', None),
    ('Scaffold type', 'scaffold_type', None),
]
TEXT, MUTED, GRID = '#191919', '#555555', '#d9d9d9'
NPERM, NBOOT, MIN_GROUP = 200, 500, 10
# Pfam has 1394 distinct keys in training, so on 249 core complexes most
# groups are singletons. metrics() already drops groups below MIN_GROUP,
# which leaves the families that are actually populated; the retained
# sample size and group count are both reported so the reader can see how
# much of the set the statistic rests on.


def style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Nimbus Roman'],
        'font.size': 9, 'axes.labelsize': 9, 'legend.fontsize': 8,
        'xtick.labelsize': 8.5, 'ytick.labelsize': 8,
        'axes.edgecolor': MUTED, 'axes.linewidth': 0.8,
        'axes.labelcolor': TEXT, 'text.color': TEXT,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'hatch.linewidth': 0.6,
    })


def derive_categories(ann):
    """Build the three grouping columns the figure needs."""
    ann = ann.copy()
    ann['pdb_id'] = ann.PDB_ID.astype(str).str.lower()

    # Ligand frequency band: how often this ligand's scaffold appears in the
    # training complexes, cut into five bands on rank so ties do not collapse
    # the edges.
    if 'murcko_scaffold' in ann.columns:
        tr = ann[ann.split == 'train']
        freq = tr.murcko_scaffold.astype(str).value_counts()
        f = ann.murcko_scaffold.astype(str).map(freq).fillna(0)
        order = f.rank(method='first')
        ann['ligand_frequency_band'] = pd.qcut(
            order, 5, labels=[f'B{i+1}' for i in range(5)]).astype(str)
        # Scaffold type: present in training or not, the two-group split the
        # published figure uses. Its k of 2 is why its silhouette is the
        # largest of the three and why it is the least informative.
        known = set(tr.murcko_scaffold.dropna().astype(str)) - {'nan', ''}
        ann['scaffold_type'] = np.where(
            ann.murcko_scaffold.astype(str).isin(known),
            'seen scaffold', 'unseen scaffold')
    return ann


def metrics(X, labels, seed=0):
    """Silhouette with a bootstrap interval and a permutation null."""
    keep = pd.Series(labels).groupby(labels).transform('size') >= MIN_GROUP
    keep = keep.to_numpy()
    X, labels = X[keep], np.asarray(labels)[keep]
    k = len(set(labels))
    if k < 2 or len(X) < 3 * k:
        return None
    rng = np.random.default_rng(seed)
    obs = float(silhouette_score(X, labels))

    # intra and inter cluster distances, as the published table reports them
    cent = np.vstack([X[labels == g].mean(0) for g in sorted(set(labels))])
    intra = float(np.mean([
        np.linalg.norm(X[labels == g] - cent[i], axis=1).mean()
        for i, g in enumerate(sorted(set(labels)))]))
    d = np.linalg.norm(cent[:, None, :] - cent[None, :, :], axis=2)
    inter = float(d[np.triu_indices(len(cent), 1)].mean()) if len(cent) > 1 \
        else float('nan')

    n = len(X)
    # Subsampling without replacement, not a bootstrap. Resampling with
    # replacement duplicates points, and a duplicated point sits at distance
    # zero from its copy, which inflates the silhouette systematically: the
    # resulting interval does not contain the observed value. Subsampling
    # 80 per cent of the points avoids that and still measures the stability
    # of the statistic under perturbation of the sample.
    boot, m_sub = [], max(int(0.8 * n), 3 * k)
    for _ in range(NBOOT):
        idx = rng.choice(n, size=min(m_sub, n), replace=False)
        if len(set(labels[idx])) < 2:
            continue
        try:
            boot.append(silhouette_score(X[idx], labels[idx]))
        except ValueError:
            continue
    null = []
    for _ in range(NPERM):
        null.append(silhouette_score(X, rng.permutation(labels)))
    null = np.asarray(null, float)
    return dict(
        n_samples=int(n), n_groups=int(k), silhouette=round(obs, 4),
        silhouette_q_low=round(float(np.percentile(boot, 2.5)), 4)
        if boot else float('nan'),
        silhouette_q_high=round(float(np.percentile(boot, 97.5)), 4)
        if boot else float('nan'),
        null_mean=round(float(null.mean()), 4),
        null_p=round(float((null >= obs).mean()), 4),
        mean_intra_distance=round(intra, 4),
        mean_inter_distance=round(inter, 4),
        separation_ratio=round(inter / intra, 4) if intra > 0 else
        float('nan'))


def load_embeddings(d):
    """Every exported npz, keyed by model and evaluation set."""
    out = {}
    for f in sorted(glob.glob(os.path.join(d, '*_embeddings.npz'))):
        z = np.load(f, allow_pickle=True)
        key = 'pooled' if 'pooled' in z.files else (
            'capsules' if 'capsules' in z.files else None)
        if key is None:
            continue
        X = z[key]
        if X.ndim > 2:
            X = X.reshape(len(X), -1)
        ids = np.asarray([str(i).lower() for i in z['pdb_id']])
        base = os.path.basename(f)
        # Longest prefix first: "immudecaps_cr_..." also starts with
        # "immudecaps", so an unordered match assigns ImmuDeCaps-CR files to
        # ImmuDeCaps and loses the CR model entirely.
        model = next((m for m in sorted(
            (m for m, _, _ in MODELS),
            key=lambda x: -len(x))
            if base.startswith(m.lower().replace('-', '_'))), None)
        split = 'core' if '_core_' in base else (
            'holdout' if '_holdout_' in base else 'other')
        if model:
            out[(model, split)] = (ids, X)
            print(f"  {model:14s} {split:8s} {X.shape}")
    return out


def figure(t, outdir):
    cats = [c for c, _, _ in CATEGORIES if c in set(t.category)]
    if not cats:
        return
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    xs, w = np.arange(len(cats)), 0.2
    for i, (m, colour, hatch) in enumerate(MODELS):
        sub = t[t.model == m].set_index('category').reindex(cats)
        vals = sub.silhouette.to_numpy(float)
        err = np.vstack([vals - sub.silhouette_q_low.to_numpy(float),
                         sub.silhouette_q_high.to_numpy(float) - vals])
        ax.bar(xs + (i - 1.5) * w, vals, w * 0.9,
               yerr=np.nan_to_num(np.abs(err)), capsize=2, color=colour,
               hatch=hatch, edgecolor='white', linewidth=0.7,
               error_kw=dict(ecolor=MUTED, elinewidth=0.6, capthick=0.6),
               zorder=3)
    # the permutation null, drawn once per category as a reference line
    for j, c in enumerate(cats):
        nm = t[t.category == c].null_mean.mean()
        ax.plot([xs[j] - 0.45, xs[j] + 0.45], [nm, nm], color=MUTED,
                linewidth=1.0, linestyle=(0, (3, 2)), zorder=5)
    ax.axhline(0, color=MUTED, linewidth=0.9, zorder=4)
    ks = [int(t[t.category == c].n_groups.max()) for c in cats]
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{c}\nk={k}" for c, k in zip(cats, ks)])
    ax.set_ylabel('Silhouette coefficient')
    ax.set_xlabel('Bias category')
    fig.suptitle('Separation of the learned representation by bias category',
                 y=1.05, fontsize=10)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    for sp in ('top', 'right'):
        ax.spines[sp].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    handles = [Patch(facecolor=c, hatch=h, edgecolor='white', label=m)
               for m, c, h in MODELS]
    handles.append(plt.Line2D([0], [0], color=MUTED, linestyle=(0, (3, 2)),
                              label='permutation null'))
    fig.legend(handles=handles, frameon=False, ncol=5, loc='upper center',
               bbox_to_anchor=(0.5, 1.00), handlelength=1.5,
               columnspacing=1.3)
    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'figure_14_representation_separation.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--embeddings', default='embeddings')
    ap.add_argument('--annotations', default='bias_annotations.csv')
    ap.add_argument('--split', default='core')
    ap.add_argument('--outdir', default='figures')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    style()

    if not os.path.exists(a.annotations):
        sys.exit(f"{a.annotations} not found; run build_bias_annotations.py")
    ann = derive_categories(pd.read_csv(a.annotations, dtype={'PDB_ID': str}))
    print("embeddings found:")
    emb = load_embeddings(a.embeddings)
    if not emb:
        sys.exit(f"no *_embeddings.npz in {a.embeddings}; "
                 "run export_embeddings.py first")

    rows = []
    for (model, split), (ids, X) in sorted(emb.items()):
        if split != a.split:
            continue
        idx = pd.DataFrame({'pdb_id': ids, 'row': np.arange(len(ids))})
        j = idx.merge(ann, on='pdb_id', how='left')
        for cat, col, _ in CATEGORIES:
            if col not in j.columns:
                continue
            lab = j[col].astype(str).to_numpy()
            ok = ~pd.isna(j[col]) & ~np.isin(lab, ['nan', 'None', ''])
            if ok.sum() < 30:
                continue
            m = metrics(X[j.row.to_numpy()[ok]], lab[ok])
            if m:
                rows.append(dict(model=model, evaluation_set=split,
                                 category=cat, **m))
    if not rows:
        sys.exit("no category had enough annotated complexes")
    t = pd.DataFrame(rows)
    p = os.path.join(a.outdir, 'figure_14_separation_values.csv')
    t.to_csv(p, index=False)
    print(f"\nwrote {p}")
    print(t.to_string(index=False))
    figure(t, a.outdir)

    print("\nReading, for Comments 6.1 and 6.9:")
    for cat in t.category.unique():
        s = t[t.category == cat]
        weak = (s.silhouette <= s.null_mean + 0.05).all()
        print(f"  {cat} (k={int(s.n_groups.max())}): silhouette "
              f"{s.silhouette.min():.3f} to {s.silhouette.max():.3f}, "
              f"null {s.null_mean.mean():.3f}"
              + ("  no separation beyond the null" if weak else ""))
    print("\n  These are properties of the representation geometry. They do "
          "not\n  establish a difference in predictive error between "
          "subgroups; see\n  groupwise_error_analysis.py for that question.")


if __name__ == '__main__':
    main()
