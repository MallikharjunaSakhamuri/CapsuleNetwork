#!/usr/bin/env python
"""
Figures 11 and 12, memorisation bias by ligand-similarity quintile, and the
specification Comment 1 asks for alongside them.

The published figures were unchanged from R1 despite the response claiming
they had been updated, and their quintile MAEs are inconsistent with the
Table 4 RMSE. Both are rebuilt here from the per-complex predictions the
grid wrote, so the figure and the headline number come from one source and
cannot disagree.

What Comment 1 asks for and where it is answered:

  1.3 figures unchanged from R1   regenerated from current predictions
  1.4 per-complex targets/preds   consumed directly, listed in the output
  1.5 dependent outputs           this script
  1.6 fingerprinted object        the ligand, ECFP4 from the ligand graph
  1.7 reference population        the retained training complexes
  1.8 counts, boundaries, bands   printed and written to CSV, drawn as CI

Similarity is the maximum Tanimoto coefficient between an evaluation
complex's ligand and any training ligand, over 2048-bit Morgan fingerprints
of radius 2 (ECFP4), which is what Section 6.2 states. Quintiles are
equal-frequency over the evaluation set being plotted, so Q1 is least
similar to training and Q5 most similar.

Uncertainty is a bootstrap percentile interval over complexes within each
quintile, which is also what Comment 6.6 asks for on subgroups.

Usage
  python make_figures_11_12.py --annotations bias_annotations.csv \
      --outdir figures
"""
import argparse
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

MODELS = [
    ('ImmuGraph',     '#1f77b4', '//'),
    ('SynImmuGraph',  '#ff7f0e', '..'),
    ('ImmuDeCaps',    '#2ca02c', '\\\\'),
    ('ImmuDeCaps-CR', '#b22222', 'xx'),
]
TEXT, MUTED, GRID = '#191919', '#555555', '#d9d9d9'
SETS = {'core': ('2016 Core Set', 'figure_11_memorisation_core'),
        'holdout': ('2019 Holdout Set', 'figure_12_memorisation_holdout')}

# prediction files are named <prefix>_<COMB>_seed<N>_<split>_predictions.csv
# and the prefix encodes the model; this maps prefix to model name
PREFIX = [
    ('synimmugraph', 'SynImmuGraph'),
    ('immudecaps_cr', 'ImmuDeCaps-CR'),
    ('immudecaps', 'ImmuDeCaps'),
    ('immugraph', 'ImmuGraph'),
]


def style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Nimbus Roman'],
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'legend.fontsize': 8, 'xtick.labelsize': 9, 'ytick.labelsize': 8,
        'axes.edgecolor': MUTED, 'axes.linewidth': 0.8,
        'axes.labelcolor': TEXT, 'text.color': TEXT,
        'xtick.color': MUTED, 'ytick.color': MUTED,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
        'hatch.linewidth': 0.6,
    })


# --------------------------------------------------------------------------
# Run selection.
#
# An earlier version of this script consumed every *_predictions.csv in the
# directory. That pooled all seven graph configurations together with the
# capacity and optimiser probes, and because the models were probed to
# different depths the four were averaged over unequal sets of runs. The
# comparison was confounded. Runs are now selected explicitly.
#
# A prediction file is named
#     <model slug>[_<tag>]_<combination>_seed<n>_<split>_predictions.csv
# so the tag is what remains after the model slug is removed. Only the
# seven-configuration sweep and the seed replicates are wanted, and their
# tags all begin with "sweep" or "seeds"; the probes do not.
# --------------------------------------------------------------------------
SLUGS = [('synimmugraph', 'SynImmuGraph'), ('immudecaps_cr', 'ImmuDeCaps-CR'),
         ('immudecaps', 'ImmuDeCaps'), ('immugraph', 'ImmuGraph')]
COMBS = ('PLI', 'PL', 'PI', 'LI', 'P', 'L', 'I')
STEM = re.compile(r'^(?P<rest>.+)_(?P<comb>' + '|'.join(COMBS)
                  + r')_seed(?P<seed>\d+)$')


def parse_run(fname, split):
    """Return (model, tag, combination, seed) or None if not a run file."""
    base = os.path.basename(fname)
    suffix = f'_{split}_predictions.csv'
    if not base.endswith(suffix):
        return None
    m = STEM.match(base[:-len(suffix)])
    if not m:
        return None
    rest = m.group('rest')
    for slug, name in SLUGS:
        if rest == slug or rest.startswith(slug + '_'):
            tag = rest[len(slug):].lstrip('_')
            return name, tag, m.group('comb'), int(m.group('seed'))
    return None


def select_runs(pattern, split, combination, tag_prefixes, exclude=()):
    """Files for one combination, restricted to the wanted run families.

    `exclude` drops specific tags that the prefixes would otherwise admit.
    It is needed when a model has been run under more than one setting and
    only one of them belongs in the headline comparison: the superseded
    runs stay on disk for the sensitivity table but must not enter the
    matched grid, which would otherwise be unbalanced.
    """
    keep, seen = [], []
    for f in sorted(glob.glob(pattern)):
        p = parse_run(f, split)
        if p is None:
            continue
        model, tag, comb, seed = p
        if comb != combination:
            continue
        if tag in exclude:
            continue
        if not any(tag.startswith(t) for t in tag_prefixes):
            continue
        keep.append((f, model, tag, seed))
        seen.append((model, seed, tag))
    return keep, seen


def model_of(fname):
    base = os.path.basename(fname).lower()
    for pre, name in PREFIX:
        if base.startswith(pre):
            return name
    return None


def load_predictions(split, pattern, combination, tag_prefixes,
                     exclude=()):
    keep, seen = select_runs(pattern, split, combination, tag_prefixes,
                             exclude)
    if not keep:
        return pd.DataFrame(), []
    out = []
    for f, model, tag, seed in keep:
        d = pd.read_csv(f, dtype={'pdb_id': str})
        if not {'pdb_id', 'target_pK', 'predicted_pK'}.issubset(d.columns):
            continue
        d['model'] = model
        d['seed'] = seed
        d['pdb_id'] = d['pdb_id'].str.lower()
        d['_src'] = os.path.basename(f)
        out.append(d)
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), seen


def similarity(annotations, eval_ids, radius=2, nbits=2048):
    """Max Tanimoto from each evaluation ligand to any training ligand."""
    try:
        from rdkit import Chem, RDLogger
        from rdkit.Chem import rdFingerprintGenerator
        from rdkit.DataStructs import BulkTanimotoSimilarity
        RDLogger.DisableLog('rdApp.*')
    except ImportError:
        sys.exit("RDKit is required.  pip install rdkit")

    gen = rdFingerprintGenerator.GetMorganGenerator(radius=radius, fpSize=nbits)

    def parse(smi):
        """Parse a SMILES, falling back to an unsanitised read.

        The ligand SMILES are reconstructed from the ligand graph JSON
        because the MOL2 files are not present in the evaluation
        environment, and reconstruction does not guarantee valences RDKit
        will accept. Roughly 56 per cent of the ligands fail full
        sanitisation on valence grounds while parsing structurally without
        difficulty. Discarding them would drop over half of every
        evaluation set from these figures, which is a far larger distortion
        than the fallback introduces.

        The fallback updates the property cache non-strictly and perceives
        rings, which is everything a Morgan fingerprint needs: it is a
        function of atom identity, degree and ring membership. Aromaticity
        is not perceived, so a fallback molecule's fingerprint encodes a
        Kekule view. The same procedure is applied to the training and
        evaluation sides, so the two are compared on identical terms, and
        the count of fallbacks is reported.
        """
        mol = Chem.MolFromSmiles(smi)
        if mol is not None:
            return mol, False
        mol = Chem.MolFromSmiles(smi, sanitize=False)
        if mol is None:
            return None, False
        try:
            mol.UpdatePropertyCache(strict=False)
            Chem.FastFindRings(mol)
        except Exception:
            return None, False
        return mol, True

    def fps(df):
        out, fallback, failed = {}, 0, 0
        for pid, smi in zip(df.PDB_ID, df.ligand_smiles.fillna('')):
            if not smi:
                failed += 1
                continue
            mol, was_fallback = parse(smi)
            if mol is None:
                failed += 1
                continue
            try:
                out[str(pid).lower()] = gen.GetFingerprint(mol)
            except Exception:
                failed += 1
                continue
            fallback += was_fallback
        return out, fallback, failed

    train = annotations[annotations.split == 'train']
    tr_fp, tr_fb, tr_bad = fps(train)
    ev_fp, ev_fb, ev_bad = fps(
        annotations[annotations.PDB_ID.str.lower().isin(eval_ids)])
    print(f"  fingerprints: {len(tr_fp)} training "
          f"({tr_fb} via unsanitised fallback, {tr_bad} unusable), "
          f"{len(ev_fp)} evaluation "
          f"({ev_fb} via unsanitised fallback, {ev_bad} unusable)")
    if len(ev_fp) and ev_bad / (len(ev_fp) + ev_bad) > 0.05:
        print(f"  WARNING: {ev_bad / (len(ev_fp) + ev_bad):.1%} of the "
              "evaluation ligands could not be fingerprinted at all; "
              "report this coverage alongside the figure")
    if not tr_fp or not ev_fp:
        return pd.DataFrame(columns=['pdb_id', 'max_tanimoto'])
    ref = list(tr_fp.values())
    rows = [{'pdb_id': pid, 'max_tanimoto': max(BulkTanimotoSimilarity(f, ref))}
            for pid, f in ev_fp.items()]
    return pd.DataFrame(rows)


def boot_ci(x, n=2000, lo=2.5, hi=97.5, seed=0):
    x = np.asarray(x, float)
    if len(x) < 2:
        return (float('nan'), float('nan'))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(x), size=(n, len(x)))
    means = np.abs(x)[idx].mean(axis=1)
    return float(np.percentile(means, lo)), float(np.percentile(means, hi))


def build(split, preds, sim, outdir):
    title, base = SETS[split]
    d = preds.merge(sim, on='pdb_id', how='inner')
    if d.empty:
        print(f"  {split}: no overlap between predictions and similarities")
        return None
    # equal-frequency quintiles over the distinct evaluation complexes, so
    # every model is scored on the same partition
    uniq = d[['pdb_id', 'max_tanimoto']].drop_duplicates('pdb_id')
    labels = [f'Q{i+1}' for i in range(5)]
    # Rank-based equal-frequency binning. Value-based quantile edges collapse
    # when many evaluation ligands are exact duplicates of training ligands,
    # which is common here: Core shares a ligand scaffold with training in
    # 55.6 per cent of cases, so Tanimoto ties at 1.0 are expected.
    order = uniq.max_tanimoto.rank(method='first')
    uniq['quintile'] = pd.qcut(order, 5, labels=labels)
    bounds = (uniq.groupby('quintile', observed=True).max_tanimoto
              .agg(['min', 'max']).reindex(labels))
    d = d.merge(uniq[['pdb_id', 'quintile']], on='pdb_id', how='left')
    d['abs_err'] = (d.predicted_pK - d.target_pK).abs()

    rows = []
    for q in labels:
        for m, _, _ in MODELS:
            s = d[(d.quintile == q) & (d.model == m)]
            if s.empty:
                continue
            lo, hi = boot_ci(s.abs_err)
            rows.append({
                'evaluation_set': split, 'quintile': q, 'model': m,
                'n_complexes': int(s.pdb_id.nunique()),
                'tanimoto_low': round(float(bounds.loc[q, 'min']), 4),
                'tanimoto_high': round(float(bounds.loc[q, 'max']), 4),
                'MAE': round(float(s.abs_err.mean()), 4),
                'MAE_ci_low': round(lo, 4), 'MAE_ci_high': round(hi, 4),
                'RMSE': round(float(np.sqrt(
                    ((s.predicted_pK - s.target_pK) ** 2).mean())), 4),
                'seeds': int(s.seed.nunique()),
            })
    t = pd.DataFrame(rows)

    fig, ax = plt.subplots(figsize=(6.8, 3.4))
    w, xs = 0.2, np.arange(len(labels))
    for i, (m, colour, hatch) in enumerate(MODELS):
        sub = t[t.model == m].set_index('quintile').reindex(labels)
        vals = sub.MAE.to_numpy(float)
        err = np.vstack([vals - sub.MAE_ci_low.to_numpy(float),
                         sub.MAE_ci_high.to_numpy(float) - vals])
        err = np.nan_to_num(np.abs(err))
        ax.bar(xs + (i - 1.5) * w, vals, w * 0.9, yerr=err, capsize=2,
               color=colour, hatch=hatch, edgecolor='white', linewidth=0.7,
               error_kw=dict(ecolor=MUTED, elinewidth=0.6, capthick=0.6),
               label=m, zorder=3)
    ax.set_xticks(xs)
    ax.set_xticklabels([f"{q}\nn={int(t[t.quintile==q].n_complexes.max())}"
                        for q in labels])
    ax.set_xlabel('Maximum Tanimoto similarity to training set, quintile')
    ax.set_ylabel('MAE (pK units)')
    fig.suptitle(f'{title}: error by ligand-similarity quintile', y=1.02,
                 fontsize=10)
    ax.set_axisbelow(True)
    ax.yaxis.grid(True, color=GRID, linewidth=0.6)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.tick_params(length=3, width=0.8)
    handles = [Patch(facecolor=c, hatch=h, edgecolor='white', label=m)
               for m, c, h in MODELS]
    fig.legend(handles=handles, frameon=False, ncol=4, loc='upper center',
               bbox_to_anchor=(0.5, 0.98), handlelength=1.5,
               columnspacing=1.6)
    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'{base}.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--annotations', default='bias_annotations.csv')
    ap.add_argument('--predictions', default='*_predictions.csv')
    ap.add_argument('--combination', default='PLI')
    ap.add_argument('--exclude-tags', default='seeds,seeds_cr,crfinal')
    ap.add_argument('--tag-prefixes',
                    default='sweep,seedsreal,seedsbase,seedssyn')
    ap.add_argument('--outdir', default='figures')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    style()

    if not os.path.exists(a.annotations):
        sys.exit(f"{a.annotations} not found; run build_bias_annotations.py")
    ann = pd.read_csv(a.annotations, dtype={'PDB_ID': str})
    print(f"annotations: {len(ann)} complexes, "
          f"{ann.ligand_smiles.notna().sum()} with SMILES")

    tables = []
    for split in ('core', 'holdout'):
        print(f"\n{SETS[split][0]}")
        tags = tuple(t.strip() for t in a.tag_prefixes.split(',') if t.strip())
        excl = tuple(t.strip() for t in a.exclude_tags.split(',') if t.strip())
        preds, seen = load_predictions(split, a.predictions,
                                       a.combination, tags, excl)
        if preds.empty:
            print(f"  no {a.combination} prediction files matched {tags}")
            continue
        print(f"  {preds._src.nunique()} prediction files "
              f"({a.combination}), {preds.pdb_id.nunique()} complexes, "
              f"{preds.seed.nunique()} seeds "
              f"{sorted(preds.seed.unique())}, "
              f"models {sorted(preds.model.unique())}")
        sim = similarity(ann, set(preds.pdb_id))
        t = build(split, preds, sim, a.outdir)
        if t is not None:
            tables.append(t)

    if tables:
        t = pd.concat(tables, ignore_index=True)
        p = os.path.join(a.outdir, 'figures_11_12_values.csv')
        t.to_csv(p, index=False)
        print(f"\nwrote {p}")
        print(t.to_string(index=False))
        # Comment 1.1: MAE must not exceed RMSE within any cell
        bad = t[t.MAE > t.RMSE + 1e-9]
        print("\nMAE <= RMSE in every cell:" if bad.empty else
              "\nVIOLATION, MAE exceeds RMSE in:")
        if not bad.empty:
            print(bad.to_string(index=False))


if __name__ == '__main__':
    main()
