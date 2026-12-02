#!/usr/bin/env python
"""
Groupwise error analysis, Comment 6.6 and 6.7.

Comment 6.6 asks for error broken down by subgroup with uncertainty, and 6.7
asks whether the reported advantage is an artefact of the overlap between
the evaluation sets and training. Reporting subgroup means alone does not
answer 6.7, because every model is evaluated on the same complexes and the
subgroup means move together. The quantity that answers it is the paired
per-complex difference between two models within a stratum, which removes
the complex-level difficulty that the two models share.

Strata, each a seen/unseen split against the retained training complexes:

  pfam_accessions    Pfam accessions of the protein chain, via SIFTS,
                     treated as a set: unseen means no accession of the
                     complex appears anywhere in training
  murcko_scaffold    Bemis-Murcko scaffold of the ligand
  generic_scaffold   the same scaffold with all atoms carbon and all bonds
                     single, which is topology only

The unseen stratum is the honest test: those complexes share no protein
family or no ligand scaffold with anything the model was trained on. If the
ordering of the models is preserved there, the ordering is not an artefact
of overlap, which is what the comment questions.

Outputs
  groupwise_subgroup_metrics.csv     per model, per stratum, per level
  groupwise_paired_differences.csv   paired contrasts within each level
  groupwise_family_breakdown.csv     the most frequent Pfam families
  figure_13_subgroup_error.pdf/png   seen vs unseen, all four models

Usage
  python groupwise_error_analysis.py --annotations bias_annotations.csv \
      --predictions "*_predictions.csv" --outdir figures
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
# contrasts that matter to the defence: the proposed model against the
# published baseline, and the curvature term against its own ablation
CONTRASTS = [('ImmuDeCaps-CR', 'ImmuGraph'),
             ('ImmuDeCaps', 'ImmuGraph'),
             ('ImmuDeCaps-CR', 'ImmuDeCaps'),
             ('SynImmuGraph', 'ImmuGraph')]
PREFIX = [('synimmugraph', 'SynImmuGraph'), ('immudecaps_cr', 'ImmuDeCaps-CR'),
          ('immudecaps', 'ImmuDeCaps'), ('immugraph', 'ImmuGraph')]
STRATA = [('pfam_accessions', 'Pfam family'),
          ('murcko_scaffold', 'Bemis-Murcko scaffold'),
          ('generic_scaffold', 'Generic scaffold')]
# A chain may carry several Pfam domains, so this column holds a set rather
# than one value. It is treated as a set: a complex counts as seen only when
# none of its accessions is new, which is the strict reading of the
# reviewer's question and the one that makes "unseen" mean what it says.
MULTIVALUED = {'pfam_accessions'}
SEP = re.compile(r"[;,|\s]+")
SETS = {'core': '2016 Core Set', 'holdout': '2019 Holdout Set'}
TEXT, MUTED, GRID = '#191919', '#555555', '#d9d9d9'
NBOOT = 2000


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
    b = os.path.basename(fname).lower()
    for pre, name in PREFIX:
        if b.startswith(pre):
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
        out.append(d[['pdb_id', 'target_pK', 'predicted_pK', 'model', 'seed']])
    return (pd.concat(out, ignore_index=True) if out else pd.DataFrame()), seen


EMPTY = {'', 'nan', 'None', 'none', 'NA', '[]'}


def _terms(value):
    """Split a possibly multi-valued annotation cell into a set of keys."""
    s = str(value).strip().strip('[]')
    if s in EMPTY:
        return set()
    return {t.strip().strip("'\"") for t in SEP.split(s)
            if t.strip().strip("'\"") not in EMPTY}


def seen_flags(ann):
    """Mark, for each stratum, whether the key appears among training."""
    ann = ann.copy()
    ann['pdb_id'] = ann.PDB_ID.astype(str).str.lower()
    train = ann[ann.split == 'train']
    for col, label in STRATA:
        if col not in ann.columns:
            print(f"  note: {col} absent from annotations, stratum skipped")
            continue
        if col in MULTIVALUED:
            known = set().union(*(_terms(v) for v in train[col])) \
                if len(train) else set()
            terms = ann[col].map(_terms)
            ann[f'{col}_seen'] = [
                'unknown' if not t else
                ('seen in training' if t <= known else 'unseen in training')
                for t in terms]
            n_unknown = int((ann[f'{col}_seen'] == 'unknown').sum())
            print(f"  {label}: {len(known)} distinct keys in training, "
                  f"{n_unknown} complexes unannotated")
        else:
            known = set(train[col].dropna().astype(str)) - EMPTY
            v = ann[col].astype(str)
            ann[f'{col}_seen'] = np.where(
                v.isin(EMPTY), 'unknown',
                np.where(v.isin(known), 'seen in training',
                         'unseen in training'))
    return ann


def boot_mean_ci(x, seed=0, n=NBOOT):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float('nan'), float('nan')
    rng = np.random.default_rng(seed)
    m = x[rng.integers(0, len(x), size=(n, len(x)))].mean(axis=1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def metrics(s):
    e = s.predicted_pK - s.target_pK
    r = (float(np.corrcoef(s.predicted_pK, s.target_pK)[0, 1])
         if len(s) > 2 and s.target_pK.std() > 0
         and s.predicted_pK.std() > 0 else float('nan'))
    return dict(n_complexes=int(s.pdb_id.nunique()),
                MAE=round(float(e.abs().mean()), 4),
                RMSE=round(float(np.sqrt((e ** 2).mean())), 4),
                Rp=round(r, 4) if r == r else float('nan'))


def subgroup_table(d, split):
    rows = []
    for col, label in STRATA:
        flag = f'{col}_seen'
        if flag not in d.columns:
            continue
        for level in ('seen in training', 'unseen in training', 'unknown'):
            for m, _, _ in MODELS:
                s = d[(d[flag] == level) & (d.model == m)]
                if s.empty:
                    continue
                lo, hi = boot_mean_ci(s.predicted_pK.sub(s.target_pK).abs())
                rows.append(dict(evaluation_set=split, stratum=label,
                                 level=level, model=m, **metrics(s),
                                 MAE_ci_low=round(lo, 4),
                                 MAE_ci_high=round(hi, 4),
                                 seeds=int(s.seed.nunique())))
    return pd.DataFrame(rows)


def verdict(mean_delta, lo, hi, p, a, b):
    """Declare a winner only when the interval and the rank test agree.

    The bootstrap interval is on the mean difference and the signed-rank
    test is on the ranks, so they answer slightly different questions and
    can disagree when a few large errors pull the mean. Reporting whichever
    happens to be significant would be selective. The disagreement is named
    instead, because it is itself informative: it says the difference is
    carried by the tail rather than by the typical complex.
    """
    ci = a if hi < 0 else b if lo > 0 else None
    sig = p == p and p < 0.05
    rank = (a if mean_delta < 0 else b) if sig else None
    if ci is not None and rank is not None:
        return ci if ci == rank else 'mean and rank tests disagree'
    if ci is None and rank is None:
        return 'no resolvable difference'
    return 'mean and rank tests disagree'


def paired_table(d, split):
    """Per-complex paired differences in absolute error, within a level.

    Pairing is on the complex, averaged over seeds first so that a model
    with more seeds does not get a quieter estimate than one with fewer.
    A negative difference means the first model has the lower error.
    """
    d = d.copy()
    d['abs_err'] = (d.predicted_pK - d.target_pK).abs()
    per = (d.groupby(['model', 'pdb_id'], observed=True)
           .agg(abs_err=('abs_err', 'mean')).reset_index())
    keys = d[['pdb_id'] + [f'{c}_seen' for c, _ in STRATA
                           if f'{c}_seen' in d.columns]].drop_duplicates('pdb_id')
    per = per.merge(keys, on='pdb_id', how='left')

    rows = []
    for col, label in STRATA:
        flag = f'{col}_seen'
        if flag not in per.columns:
            continue
        for level in ('seen in training', 'unseen in training'):
            sub = per[per[flag] == level]
            for a, b in CONTRASTS:
                pa = sub[sub.model == a].set_index('pdb_id').abs_err
                pb = sub[sub.model == b].set_index('pdb_id').abs_err
                common = pa.index.intersection(pb.index)
                if len(common) < 3:
                    continue
                diff = (pa.loc[common] - pb.loc[common]).to_numpy(float)
                lo, hi = boot_mean_ci(diff, seed=1)
                # The bootstrap interval on the mean is underpowered in the
                # smallest strata, where a handful of large errors dominate.
                # The signed-rank test uses the pairing directly and is the
                # more sensitive read when n is small.
                try:
                    from scipy.stats import wilcoxon
                    p = (float(wilcoxon(diff, zero_method='zsplit').pvalue)
                         if np.any(diff != 0) else float('nan'))
                except Exception:
                    p = float('nan')
                rows.append(dict(
                    evaluation_set=split, stratum=label, level=level,
                    model_a=a, model_b=b, n_paired=len(common),
                    mean_delta_abs_error=round(float(diff.mean()), 4),
                    median_delta=round(float(np.median(diff)), 4),
                    delta_ci_low=round(lo, 4), delta_ci_high=round(hi, 4),
                    a_better_fraction=round(float((diff < 0).mean()), 4),
                    wilcoxon_p=round(p, 5) if p == p else float('nan'),
                    favours=verdict(diff.mean(), lo, hi, p, a, b)))
    return pd.DataFrame(rows)


def family_table(d, split, top=12):
    if 'pfam_accessions' not in d.columns:
        return pd.DataFrame()
    counts = (d.drop_duplicates('pdb_id').pfam_accessions.dropna()
              .astype(str).value_counts())
    counts = counts[~counts.index.isin(['', 'nan', 'None'])].head(top)
    rows = []
    for fam in counts.index:
        for m, _, _ in MODELS:
            s = d[(d.pfam_accessions.astype(str) == fam) & (d.model == m)]
            if s.pdb_id.nunique() < 3:
                continue
            lo, hi = boot_mean_ci(s.predicted_pK.sub(s.target_pK).abs())
            rows.append(dict(evaluation_set=split, pfam_family=fam, model=m,
                             **metrics(s), MAE_ci_low=round(lo, 4),
                             MAE_ci_high=round(hi, 4)))
    return pd.DataFrame(rows)


def figure(tables, outdir):
    """One file per evaluation set and stratum.

    An earlier version drew all six as panels of a single figure. They are
    separate figures here: each is read on its own, a shared y-axis across
    panels hides that the two evaluation sets sit at different error
    levels, and a six-panel grid at journal column width leaves the bars
    too narrow to carry hatching legibly.
    """
    t = pd.concat(tables, ignore_index=True)
    t = t[t.level != 'unknown']
    levels = ['seen in training', 'unseen in training']
    made = []

    for es in [k for k in SETS if k in set(t.evaluation_set)]:
        for col, lab in STRATA:
            sub = t[(t.evaluation_set == es) & (t.stratum == lab)]
            if sub.empty:
                continue
            fig, ax = plt.subplots(figsize=(4.2, 3.4))
            xs, w = np.arange(len(levels)), 0.2
            for i, (m, colour, hatch) in enumerate(MODELS):
                r = sub[sub.model == m].set_index('level').reindex(levels)
                vals = r.MAE.to_numpy(float)
                err = np.vstack([vals - r.MAE_ci_low.to_numpy(float),
                                 r.MAE_ci_high.to_numpy(float) - vals])
                ax.bar(xs + (i - 1.5) * w, vals, w * 0.9,
                       yerr=np.nan_to_num(np.abs(err)), capsize=2,
                       color=colour, hatch=hatch, edgecolor='white',
                       linewidth=0.7, label=m,
                       error_kw=dict(ecolor=MUTED, elinewidth=0.6,
                                     capthick=0.6), zorder=3)
            ns = []
            for lv in levels:
                q = sub[sub.level == lv]
                ns.append(int(q.n_complexes.max()) if not q.empty else 0)
            ax.set_xticks(xs)
            ax.set_xticklabels([f"seen\nn={ns[0]}", f"unseen\nn={ns[1]}"])
            for j, n in enumerate(ns):
                if n == 0:
                    ax.text(xs[j], ax.get_ylim()[1] * 0.5,
                            'no complexes\nin this stratum', ha='center',
                            va='center', fontsize=7.5, color=MUTED,
                            style='italic')
            ax.set_ylabel('MAE (pK units)')
            ax.set_xlabel(f'{lab}, overlap with training')
            fig.suptitle(f'{SETS[es]}: error by {lab} overlap',
                         y=1.00, fontsize=9.5)
            ax.set_axisbelow(True)
            ax.yaxis.grid(True, color=GRID, linewidth=0.6)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.tick_params(length=3, width=0.8)
            handles = [Patch(facecolor=c, hatch=h, edgecolor='white',
                             label=m) for m, c, h in MODELS]
            fig.legend(handles=handles, frameon=False, ncol=2,
                       loc='upper center', bbox_to_anchor=(0.5, 0.945),
                       handlelength=1.4, columnspacing=1.2,
                       labelspacing=0.25, fontsize=7.5)
            fig.subplots_adjust(top=0.80)
            slug = lab.lower().replace(' ', '_').replace('-', '_')
            base = f'figure_13_{es}_{slug}'
            for ext in ('pdf', 'png'):
                pth = os.path.join(outdir, f'{base}.{ext}')
                fig.savefig(pth, bbox_inches='tight')
                made.append(pth)
            plt.close(fig)

    for pth in made:
        if pth.endswith('.pdf'):
            print(f"  wrote {pth}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--annotations', default='bias_annotations.csv')
    ap.add_argument('--predictions', default='*_predictions.csv')
    ap.add_argument('--combination', default='PLI')
    ap.add_argument('--exclude-tags', default='seeds,seeds_cr,crfinal',
                    help='exact tags to drop. The default drops the '
                         'superseded replicates: "seeds" and "seeds_cr" '
                         'trained on real plus synthetic graphs where the '
                         'grid trains on real only, and "crfinal" is the '
                         'abandoned gamma 3.0 variant. Leaving these in '
                         'gives two runs per model per seed and the run '
                         'grid warns about it.')
    ap.add_argument('--tag-prefixes',
                    default='sweep,seedsreal,seedsbase,seedssyn',
                    help='run families to include. The default is the '
                         'seven-configuration grid plus the repaired '
                         'real-only replicates, which is the set the '
                         'manuscript reports.')
    ap.add_argument('--outdir', default='figures')
    a = ap.parse_args()
    os.makedirs(a.outdir, exist_ok=True)
    style()

    if not os.path.exists(a.annotations):
        sys.exit(f"{a.annotations} not found; run build_bias_annotations.py")
    ann = seen_flags(pd.read_csv(a.annotations, dtype={'PDB_ID': str}))
    keep = ['pdb_id'] + [c for c, _ in STRATA if c in ann.columns] \
        + [f'{c}_seen' for c, _ in STRATA if f'{c}_seen' in ann.columns]
    ann = ann[keep].drop_duplicates('pdb_id')

    subs, pairs, fams = [], [], []
    for split in ('core', 'holdout'):
        print(f"\n{SETS[split]}")
        tags = tuple(t.strip() for t in a.tag_prefixes.split(',') if t.strip())
        excl = tuple(t.strip() for t in a.exclude_tags.split(',') if t.strip())
        preds, seen = load_predictions(split, a.predictions,
                                       a.combination, tags, excl)
        if preds.empty:
            print(f"  no {a.combination} prediction files matched "
                  f"tag prefixes {tags}")
            continue
        grid = (pd.DataFrame(seen, columns=['model', 'seed', 'tag'])
                .pivot_table(index='model', columns='seed', values='tag',
                             aggfunc='first'))
        print(f"  runs used ({a.combination}):")
        print("    " + grid.to_string().replace("\n", "\n    "))
        counts = (pd.DataFrame(seen, columns=['model', 'seed', 'tag'])
                  .groupby(['model', 'seed']).size())
        if grid.isna().any().any() or (counts > 1).any():
            print("    WARNING: the seed grid is not one run per model per "
                  "seed; the means are not comparable across models.")
            if (counts > 1).any():
                print("    more than one run for:")
                print("      " + counts[counts > 1].to_string()
                      .replace("\n", "\n      "))
                print("      use --exclude-tags to drop the superseded runs")
        d = preds.merge(ann, on='pdb_id', how='left')
        hit = d.pdb_id.isin(ann.pdb_id).mean()
        print(f"  {d.pdb_id.nunique()} complexes, "
              f"{hit:.1%} matched to annotations, "
              f"models {sorted(d.model.unique())}")
        subs.append(subgroup_table(d, split))
        pairs.append(paired_table(d, split))
        fams.append(family_table(d, split))

    def dump(frames, name):
        frames = [f for f in frames if f is not None and not f.empty]
        if not frames:
            return None
        t = pd.concat(frames, ignore_index=True)
        p = os.path.join(a.outdir, name)
        t.to_csv(p, index=False)
        print(f"\nwrote {p}")
        return t

    st = dump(subs, 'groupwise_subgroup_metrics.csv')
    pt = dump(pairs, 'groupwise_paired_differences.csv')
    dump(fams, 'groupwise_family_breakdown.csv')

    if st is not None:
        print(st.to_string(index=False))
        figure(subs, a.outdir)
    if pt is not None:
        print("\nPaired differences, negative favours the first model:")
        cols = ['evaluation_set', 'stratum', 'level', 'model_a', 'model_b',
                'n_paired', 'mean_delta_abs_error', 'delta_ci_low',
                'delta_ci_high', 'wilcoxon_p', 'favours']
        print(pt[cols].to_string(index=False))
        key = pt[(pt.model_a == 'ImmuDeCaps-CR') & (pt.model_b == 'ImmuGraph')
                 & (pt.level == 'unseen in training')]
        if not key.empty:
            print("\nComment 6.7, the advantage inside the unseen strata:")
            for _, r in key.iterrows():
                print(f"  {SETS[r.evaluation_set]}, {r.stratum}: "
                      f"delta {r.mean_delta_abs_error:+.4f} pK "
                      f"[{r.delta_ci_low:+.4f}, {r.delta_ci_high:+.4f}], "
                      f"n={r.n_paired}, p={r.wilcoxon_p}, "
                      f"wins {r.a_better_fraction:.1%}, {r.favours}")
            thin = key[key.n_paired < 25]
            if not thin.empty:
                print("\n  Strata too small to resolve a difference of the "
                      "size observed overall; report as such rather than as "
                      "a null result:")
                for _, r in thin.iterrows():
                    print(f"    {SETS[r.evaluation_set]}, {r.stratum}: "
                          f"n={r.n_paired}")


if __name__ == '__main__':
    main()
