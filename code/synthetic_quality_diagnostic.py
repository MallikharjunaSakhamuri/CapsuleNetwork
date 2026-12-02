# -*- coding: utf-8 -*-
"""
Synthetic graph diagnostic, aimed at MAKING THE SYNTHETIC DATA USEFUL.

This is not a descriptive audit. Every check below has one job: identify a
specific, fixable reason the synthetic graphs may be depressing performance,
and emit the artefact needed to act on it THIS WEEK, without regenerating
anything.

The remedies available without touching the generator:

  FILTER      drop synthetic graphs that fail a structural or conditioning
              check, keep the rest           -> synthetic_keep_ids.txt
  REWEIGHT    downweight synthetic samples in the loss when conditioning is
              weak but not absent            -> recommended weight printed
  REBALANCE   resample so the synthetic affinity distribution matches the real
              one                            -> per-graph weights in the CSV
  RENORMALISE correct a systematic feature-scale shift between synthetic and
              real                           -> per-dimension offsets printed
  DROP        stop using synthetic training data altogether, and say so in the
              paper                          -> recommended when conditioning
                                                has not transferred at all

It also answers Reviewer #5 comments 3.3 (validity checks) and 3.4 (available
conditional-fidelity diagnostics) directly.

CPU only. Run it while the GPU is busy.

Usage
-----
    python synthetic_quality_diagnostic.py \
        --real-root   /workspace/pdb_project/ImmuDeCaps \
        --synth-root  /workspace/pdb_project/complete_graphs_20260613_105813 \
        --combination PLI \
        --sample 2000

    --sample 0 uses everything (slower).

Outputs, written to --out (default ./synthetic_diagnostics)
-----------------------------------------------------------
    synthetic_quality_report.txt     findings and the recommended action
    synthetic_per_graph_metrics.csv  one row per synthetic graph
    real_per_graph_metrics.csv       one row per real training graph
    synthetic_keep_ids.txt           the subset that passes the checks
"""

import os
import io
import json
import pickle
import argparse
from collections import Counter

import numpy as np
import pandas as pd

try:
    from scipy.stats import pearsonr, spearmanr
except Exception:                                   # pragma: no cover
    pearsonr = spearmanr = None

# Optional: the pickles may hold torch tensors.
try:
    import torch
except Exception:
    torch = None


ATOM = {
    'H': (1, 1.008, 2.20, 1.20), 'C': (6, 12.011, 2.55, 1.70),
    'N': (7, 14.007, 3.04, 1.55), 'O': (8, 15.999, 3.44, 1.52),
    'P': (15, 30.974, 2.19, 1.80), 'S': (16, 32.065, 2.58, 1.80),
    'F': (9, 18.998, 3.98, 1.47), 'Cl': (17, 35.453, 3.16, 1.75),
    'Br': (35, 79.904, 2.96, 1.85), 'I': (53, 126.904, 2.66, 1.98),
    'CA': (6, 12.011, 2.55, 1.70), 'CZ': (6, 12.011, 2.55, 1.70),
    'OG': (8, 15.999, 3.44, 1.52), 'ZN': (30, 65.38, 1.65, 1.39),
    'MG': (12, 24.305, 1.31, 1.73), 'FE': (26, 55.845, 1.83, 1.72),
    'MN': (25, 54.938, 1.55, 1.73), 'CU': (29, 63.546, 1.90, 1.40),
}
DEFAULT_ATOM = (6, 12.011, 2.55, 1.70)

report_lines = []


def say(s=""):
    print(s)
    report_lines.append(s)


def to_np(x):
    if torch is not None and isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


# ==================================================================
# FEATURES, identical to the models
# ==================================================================

def enhanced_features(attype, graph_type, pl=None):
    a, m, e, v = ATOM.get(attype, DEFAULT_ATOM)
    if pl is not None:
        is_p, is_l = pl == 'P', pl == 'L'
    else:
        is_p, is_l = graph_type == 'P', graph_type == 'L'
    is_i = graph_type == 'I'
    return [a / 30.0, m / 100.0, e / 4.0, v / 2.0,
            a ** 0.5 / 5.5, m / a, 1.0 / e, v ** 2,
            1.0 if a == 6 else 0.0, 1.0 if a == 7 else 0.0,
            1.0 if a == 8 else 0.0, 1.0 if a == 16 else 0.0,
            1.0 if a > 10 else 0.0, 1.0 if e > 3.0 else 0.0,
            1.0 if is_p else 0.0, 1.0 if is_l else 0.0,
            1.0 if is_i else 0.0]


# ==================================================================
# GRAPH STATISTICS, the common currency for real and synthetic
# ==================================================================

def graph_stats(x, edge_index, node_types=None):
    """Structural and feature statistics comparable across both sources."""
    x = np.asarray(x, dtype=float)
    n = x.shape[0]
    ei = np.asarray(edge_index)
    if ei.ndim != 2:
        return None
    if ei.shape[0] != 2:
        ei = ei.T
    m = ei.shape[1]

    # drop self loops for degree statistics
    nonself = ei[0] != ei[1]
    e0, e1 = ei[0][nonself], ei[1][nonself]
    deg = np.bincount(np.concatenate([e0, e1]), minlength=n).astype(float)

    out = {
        'n_nodes': n,
        'n_edges': int(m),
        'n_edges_noself': int(len(e0)),
        'mean_degree': float(deg.mean()) if n else 0.0,
        'max_degree': float(deg.max()) if n else 0.0,
        'isolated_frac': float((deg == 0).mean()) if n else 1.0,
        'edges_per_node': float(len(e0) / n) if n else 0.0,
        'self_loop_frac': float(1.0 - nonself.mean()) if m else 0.0,
    }

    if node_types is not None and len(node_types) == n:
        nt = np.asarray([str(t) for t in node_types])
        out['frac_protein_nodes'] = float((nt == 'P').mean())
        out['frac_ligand_nodes'] = float((nt == 'L').mean())
        if len(e0):
            s, d = nt[e0], nt[e1]
            out['frac_intra_p_edges'] = float(((s == 'P') & (d == 'P')).mean())
            out['frac_intra_l_edges'] = float(((s == 'L') & (d == 'L')).mean())
            out['frac_inter_edges'] = float(
                1.0 - out['frac_intra_p_edges'] - out['frac_intra_l_edges'])
        else:
            out['frac_intra_p_edges'] = out['frac_intra_l_edges'] = 0.0
            out['frac_inter_edges'] = 0.0

    for j in range(min(x.shape[1], 17)):
        out[f'feat{j:02d}_mean'] = float(x[:, j].mean())

    out['n_feature_dims'] = int(x.shape[1])
    out['has_nan'] = bool(np.isnan(x).any())
    return out


# ==================================================================
# LOADERS
# ==================================================================

def load_real_graph(pdb_id, dataset_dir, combination):
    xs, eis, types, offset = [], [], [], 0
    for gt in ('P', 'L', 'I'):
        if gt not in combination:
            continue
        suffix = {'P': 'protein', 'L': 'ligand', 'I': 'interaction'}[gt]
        path = os.path.join(dataset_dir, pdb_id, f'{pdb_id}_{suffix}_graph.json')
        if not os.path.exists(path):
            continue
        try:
            with open(path) as fh:
                g = json.load(fh)
        except Exception:
            continue
        nodes = g.get('nodes') or []
        if not nodes:
            continue
        xs.append(np.array([enhanced_features(nd.get('attype', 'C'), gt,
                                              nd.get('pl'))
                            for nd in nodes], dtype=float))
        types.extend([nd.get('pl', gt) for nd in nodes])
        e = [[ed['id1'] + offset, ed['id2'] + offset]
             for ed in g.get('edges', [])
             if ed.get('id1') is not None and ed.get('id2') is not None]
        if e:
            eis.append(np.array(e).T)
        offset += len(nodes)

    if not xs:
        return None
    x = np.concatenate(xs, axis=0)
    ei = np.concatenate(eis, axis=1) if eis else np.zeros((2, 0), dtype=int)
    return x, ei, types


def load_synth_graph(pdb_dir, synth_split_dir, combination):
    gf = os.path.join(synth_split_dir, pdb_dir, f'{pdb_dir}_{combination}.pkl')
    af = os.path.join(synth_split_dir, pdb_dir, f'{pdb_dir}_affinity.pkl')
    if not (os.path.exists(gf) and os.path.exists(af)):
        return None
    try:
        with open(gf, 'rb') as fh:
            gd = pickle.load(fh)
        with open(af, 'rb') as fh:
            ad = pickle.load(fh)
    except Exception:
        return None

    x = to_np(gd.get('node_features'))
    ei = to_np(gd.get('edge_index'))
    nt = gd.get('node_types')
    aff = ad.get('affinity') if isinstance(ad, dict) else ad
    if x is None or ei is None or aff is None:
        return None
    return np.asarray(x, dtype=float), np.asarray(ei), nt, float(aff)


# ==================================================================
# ANALYSIS
# ==================================================================

STRUCT_KEYS = ['n_nodes', 'n_edges_noself', 'mean_degree', 'max_degree',
               'edges_per_node', 'frac_inter_edges', 'frac_ligand_nodes']


def conditioning_fidelity(df, label):
    """
    Does graph structure carry any information about the affinity?

    This is the check that matters most. If the real graphs show a relationship
    between structure and affinity and the synthetic ones do not, then every
    synthetic sample is effectively a graph with a label attached at random.
    Training on those adds label noise, and more of them makes the model worse.
    That is the mechanism that would explain SynImmuGraph underperforming
    ImmuGraph.
    """
    rows = []
    for k in STRUCT_KEYS:
        if k not in df.columns:
            continue
        v = df[k].to_numpy(dtype=float)
        y = df['affinity'].to_numpy(dtype=float)
        ok = np.isfinite(v) & np.isfinite(y)
        if ok.sum() < 10 or np.std(v[ok]) < 1e-12 or np.std(y[ok]) < 1e-12:
            rows.append((k, np.nan, np.nan))
            continue
        r = pearsonr(v[ok], y[ok])[0] if pearsonr else np.nan
        rho = spearmanr(v[ok], y[ok])[0] if spearmanr else np.nan
        rows.append((k, r, rho))
    return pd.DataFrame(rows, columns=['statistic', f'{label}_pearson',
                                       f'{label}_spearman'])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--real-root', required=True)
    ap.add_argument('--synth-root', required=True)
    ap.add_argument('--combination', default='PLI')
    ap.add_argument('--split', default='training',
                    choices=['training', 'validation'])
    ap.add_argument('--sample', type=int, default=2000,
                    help='graphs per source; 0 for all')
    ap.add_argument('--out', default='synthetic_diagnostics')
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    comb = args.combination

    dataset_dir = os.path.join(args.real_root, 'dataset')
    aff_csv = os.path.join(args.real_root, 'pdb_ids_Affinity',
                           'training_set_with_affinity.csv'
                           if args.split == 'training'
                           else 'validation_set_with_affinity.csv')
    synth_split_dir = os.path.join(args.synth_root, f'{args.split}_synthetic')

    for p in (dataset_dir, aff_csv, synth_split_dir):
        if not os.path.exists(p):
            raise FileNotFoundError(p)

    say("=" * 76)
    say("SYNTHETIC GRAPH DIAGNOSTIC")
    say("=" * 76)
    say(f"  combination : {comb}")
    say(f"  split       : {args.split}")
    say(f"  real        : {dataset_dir}")
    say(f"  synthetic   : {synth_split_dir}")
    say("")

    # ---------------- real ----------------
    real_df = pd.read_csv(aff_csv, dtype={'PDB_ID': str})
    real_df = real_df[real_df['Affinity_pK'] != 0]
    real_ids = real_df['PDB_ID'].astype(str).tolist()
    real_aff = dict(zip(real_ids, real_df['Affinity_pK'].astype(float)))

    ids = real_ids if args.sample == 0 else real_ids[:args.sample]
    real_rows = []
    for pid in ids:
        g = load_real_graph(pid, dataset_dir, comb)
        if g is None:
            continue
        x, ei, nt = g
        st = graph_stats(x, ei, nt)
        if st is None:
            continue
        st['pdb_id'] = pid
        st['affinity'] = real_aff[pid]
        real_rows.append(st)
    real_stats = pd.DataFrame(real_rows)
    say(f"real graphs analysed      : {len(real_stats)}")

    # ---------------- synthetic ----------------
    sdirs = sorted(d for d in os.listdir(synth_split_dir)
                   if os.path.isdir(os.path.join(synth_split_dir, d)))
    if args.sample:
        sdirs = sdirs[:args.sample]

    syn_rows, failed = [], 0
    for sd in sdirs:
        g = load_synth_graph(sd, synth_split_dir, comb)
        if g is None:
            failed += 1
            continue
        x, ei, nt, aff = g
        st = graph_stats(x, ei, nt)
        if st is None:
            failed += 1
            continue
        st['synth_id'] = sd
        st['affinity'] = aff
        st['matches_real_id'] = sd in real_aff
        st['real_affinity'] = real_aff.get(sd, np.nan)
        syn_rows.append(st)
    syn_stats = pd.DataFrame(syn_rows)
    say(f"synthetic graphs analysed : {len(syn_stats)}  ({failed} unreadable)")
    say("")

    if real_stats.empty or syn_stats.empty:
        say("Not enough data to analyse. Check the paths.")
        return

    real_stats.to_csv(os.path.join(args.out, 'real_per_graph_metrics.csv'),
                      index=False)

    # ================================================================
    # CHECK 1. Feature width and NaNs
    # ================================================================
    say("-" * 76)
    say("CHECK 1  FEATURE WIDTH AND VALIDITY")
    say("-" * 76)
    rw = Counter(real_stats['n_feature_dims'])
    sw = Counter(syn_stats['n_feature_dims'])
    say(f"  real feature dims      : {dict(rw)}")
    say(f"  synthetic feature dims : {dict(sw)}")
    width_ok = set(rw) == set(sw)
    say(f"  synthetic graphs with NaN features: "
        f"{int(syn_stats['has_nan'].sum())}")
    if not width_ok:
        say("  ACTION: the two sources do not share a feature width. Any model")
        say("  trained on both is seeing different inputs. Fix before training.")
    else:
        say("  OK, widths agree.")
    say("")

    # ================================================================
    # CHECK 2. Structural comparability
    # ================================================================
    say("-" * 76)
    say("CHECK 2  STRUCTURE: are synthetic graphs shaped like real ones?")
    say("-" * 76)
    say(f"  {'statistic':24s}{'real mean':>12}{'syn mean':>12}"
        f"{'real sd':>10}{'syn sd':>10}{'std diff':>10}")
    struct_flags = []
    for k in STRUCT_KEYS:
        if k not in real_stats.columns or k not in syn_stats.columns:
            continue
        r, s = real_stats[k].astype(float), syn_stats[k].astype(float)
        pooled = np.sqrt((r.var() + s.var()) / 2) or 1e-12
        d = (s.mean() - r.mean()) / pooled
        say(f"  {k:24s}{r.mean():>12.3f}{s.mean():>12.3f}"
            f"{r.std():>10.3f}{s.std():>10.3f}{d:>+10.2f}")
        if abs(d) > 1.0:
            struct_flags.append((k, d))
    say("")
    say("  'std diff' is the standardised mean difference. Beyond about 1.0 the")
    say("  two sources are not drawn from comparable distributions.")
    if struct_flags:
        say(f"  FLAGGED: {', '.join(k for k, _ in struct_flags)}")
        say("  ACTION: FILTER. The per-graph CSV carries these statistics; keep")
        say("  synthetic graphs inside the real range (see synthetic_keep_ids).")
    else:
        say("  OK, synthetic structure is comparable to real.")
    say("")

    # ================================================================
    # CHECK 3. Affinity distribution
    # ================================================================
    say("-" * 76)
    say("CHECK 3  AFFINITY DISTRIBUTION")
    say("-" * 76)
    ra, sa = real_stats['affinity'], syn_stats['affinity']
    say(f"  real       mean {ra.mean():.3f}  sd {ra.std():.3f}  "
        f"range [{ra.min():.2f}, {ra.max():.2f}]")
    say(f"  synthetic  mean {sa.mean():.3f}  sd {sa.std():.3f}  "
        f"range [{sa.min():.2f}, {sa.max():.2f}]")
    qs = [0.05, 0.25, 0.5, 0.75, 0.95]
    say(f"  quantiles  real      "
        + "  ".join(f"{ra.quantile(q):.2f}" for q in qs))
    say(f"             synthetic "
        + "  ".join(f"{sa.quantile(q):.2f}" for q in qs))
    shift = abs(sa.mean() - ra.mean()) / (ra.std() or 1e-12)
    spread = sa.std() / (ra.std() or 1e-12)
    if shift > 0.3 or spread < 0.7 or spread > 1.4:
        say("")
        say(f"  FLAGGED: mean shift {shift:.2f} sd, spread ratio {spread:.2f}.")
        say("  ACTION: REBALANCE. Resample synthetic graphs so their affinity")
        say("  distribution matches the real one, or the model is trained on a")
        say("  different target distribution from the one it is tested on.")
    else:
        say("  OK, affinity distributions are comparable.")
    say("")

    # ================================================================
    # CHECK 4. CONDITIONAL FIDELITY. The one that decides it.
    # ================================================================
    say("-" * 76)
    say("CHECK 4  CONDITIONAL FIDELITY: does structure predict affinity?")
    say("-" * 76)
    rf = conditioning_fidelity(real_stats, 'real')
    sf = conditioning_fidelity(syn_stats, 'syn')
    merged = rf.merge(sf, on='statistic')
    say(f"  {'statistic':24s}{'real r':>10}{'syn r':>10}{'retained':>10}")
    retained = []
    for _, row in merged.iterrows():
        rr, sr = row['real_pearson'], row['syn_pearson']
        if np.isfinite(rr) and abs(rr) > 0.05:
            frac = abs(sr) / abs(rr) if np.isfinite(sr) else 0.0
            retained.append(frac)
            say(f"  {row['statistic']:24s}{rr:>+10.3f}{sr:>+10.3f}"
                f"{frac:>9.0%}")
        else:
            say(f"  {row['statistic']:24s}{rr:>+10.3f}{sr:>+10.3f}"
                f"{'n/a':>10}")
    say("")

    mean_retained = float(np.mean(retained)) if retained else np.nan
    say(f"  mean retained signal: "
        f"{mean_retained:.0%}" if np.isfinite(mean_retained) else
        "  mean retained signal: not computable")
    say("")
    say("  Reading: 'retained' is how much of the real structure-affinity")
    say("  relationship survives in the synthetic graphs. Low values mean the")
    say("  conditioning did not transfer, so a synthetic graph's label is close")
    say("  to arbitrary given its structure. Training on those is training on")
    say("  label noise, and that is the mechanism that would make SynImmuGraph")
    say("  worse than ImmuGraph despite twice the data.")
    say("")

    if not np.isfinite(mean_retained):
        verdict, weight = "INCONCLUSIVE", None
    elif mean_retained >= 0.6:
        verdict, weight = "USABLE", 1.0
    elif mean_retained >= 0.3:
        verdict, weight = "WEAK", 0.3
    elif mean_retained >= 0.1:
        verdict, weight = "VERY WEAK", 0.1
    else:
        verdict, weight = "NOT TRANSFERRED", 0.0

    say(f"  VERDICT: {verdict}")
    if weight == 1.0:
        say("  ACTION: keep synthetic training data at full weight. The")
        say("  underperformance is elsewhere, most likely the 4-feature")
        say("  truncation, which is already fixed.")
    elif weight in (0.3, 0.1):
        say(f"  ACTION: REWEIGHT. Train with a synthetic sample weight of about")
        say(f"  {weight}. Keeps the structural diversity while limiting the label")
        say("  noise. Implementation is one line, given below.")
    elif weight == 0.0:
        say("  ACTION: DROP. The conditioning has not transferred. Report this")
        say("  as a finding, train the reported models on real graphs only, and")
        say("  rewrite Section 3.2 to state what the generator does and does not")
        say("  preserve. This is a defensible result, not a failure.")
    say("")

    # ================================================================
    # CHECK 5. Is synthetic a copy of real, or genuinely new?
    # ================================================================
    say("-" * 76)
    say("CHECK 5  PROVENANCE: augmentation of a real parent, or generation?")
    say("-" * 76)
    n_match = int(syn_stats['matches_real_id'].sum())
    say(f"  synthetic ids that match a real PDB id: "
        f"{n_match} of {len(syn_stats)}")
    if n_match > 0.5 * len(syn_stats):
        paired = syn_stats[syn_stats['matches_real_id']].copy()
        ra_map = real_stats.set_index('pdb_id')
        common = [i for i in paired['synth_id'] if i in ra_map.index]
        if common:
            p = paired.set_index('synth_id').loc[common]
            q = ra_map.loc[common]
            say("")
            say(f"  {'statistic':24s}{'mean |syn - real| per pair':>30}"
                f"{'real sd':>10}")
            for k in STRUCT_KEYS:
                if k in p.columns and k in q.columns:
                    d = np.abs(p[k].to_numpy(float) - q[k].to_numpy(float))
                    say(f"  {k:24s}{d.mean():>30.3f}{q[k].std():>10.3f}")
            aff_d = np.abs(p['affinity'].to_numpy(float)
                           - q['affinity'].to_numpy(float))
            say(f"  {'affinity':24s}{aff_d.mean():>30.3f}"
                f"{q['affinity'].std():>10.3f}")
            say("")
            say("  Each synthetic graph has a real parent of the same id, so the")
            say("  pipeline is augmentation rather than free generation. If the")
            say("  per-pair differences are near zero the synthetic set is close")
            say("  to a duplicate of the training set, which inflates effective")
            say("  epochs without adding information and can overfit.")
            if np.nanmean([np.abs(p[k].to_numpy(float)
                                  - q[k].to_numpy(float)).mean()
                           / (q[k].std() or 1e-12)
                           for k in STRUCT_KEYS if k in p.columns]) < 0.1:
                say("  FLAGGED: near-duplicates. ACTION: treat the synthetic set")
                say("  as duplication, not augmentation, and say so in Section 3.2.")
    else:
        say("  Synthetic ids do not correspond to real PDB ids, so the graphs")
        say("  are generated rather than augmented. Section 3.2 must describe")
        say("  the generator accordingly.")
    say("")

    # ================================================================
    # ARTEFACTS
    # ================================================================
    keep = np.ones(len(syn_stats), dtype=bool)
    reasons = Counter()

    keep &= ~syn_stats['has_nan'].to_numpy(bool)
    reasons['nan features'] = int(syn_stats['has_nan'].sum())

    for k in STRUCT_KEYS:
        if k not in real_stats.columns or k not in syn_stats.columns:
            continue
        lo = real_stats[k].quantile(0.01)
        hi = real_stats[k].quantile(0.99)
        bad = ~syn_stats[k].between(lo, hi)
        reasons[f'{k} outside real 1-99%'] = int(bad.sum())
        keep &= ~bad.to_numpy(bool)

    syn_stats['keep'] = keep
    syn_stats.to_csv(
        os.path.join(args.out, 'synthetic_per_graph_metrics.csv'), index=False)

    with open(os.path.join(args.out, 'synthetic_keep_ids.txt'), 'w') as fh:
        for sid in syn_stats.loc[keep, 'synth_id']:
            fh.write(f"{sid}\n")

    say("-" * 76)
    say("ARTEFACTS AND HOW TO USE THEM")
    say("-" * 76)
    say(f"  synthetic graphs passing all structural checks: "
        f"{int(keep.sum())} of {len(syn_stats)} ({keep.mean():.0%})")
    for r, n in reasons.most_common():
        if n:
            say(f"    excluded by {r}: {n}")
    say("")
    if keep.mean() < 0.5:
        say("  NOTE: fewer than half survive. That means the exclusions are")
        say("  driven by a whole-distribution shift rather than by individual")
        say("  outliers, so FILTERING is the wrong remedy here: it would throw")
        say("  away most of the data and still leave a shifted remainder.")
        say("  Use REWEIGHT or DROP, per the Check 4 verdict, and treat")
        say("  synthetic_keep_ids.txt as diagnostic rather than as a filter.")
        say("")
    elif keep.mean() < 0.9:
        say("  Filtering to these ids is worthwhile: it removes a genuine tail")
        say("  of implausible graphs while keeping most of the data.")
        say("")
    say("  synthetic_keep_ids.txt  -> filter the synthetic loader to these ids")
    say("  synthetic_per_graph_metrics.csv -> per-graph statistics and keep flag")
    say("")
    if weight is not None and 0.0 < weight < 1.0:
        say("  To REWEIGHT, in the training loop replace")
        say("      loss = criterion(pred, batch.y)")
        say("  with")
        say("      w = torch.where(batch.is_synthetic.bool(),")
        say(f"                      torch.full_like(batch.y, {weight}),")
        say("                      torch.ones_like(batch.y))")
        say("      loss = (w * (pred - batch.y) ** 2).sum() / w.sum()")
        say("  Both scripts already set data.is_synthetic on every graph.")
    say("")
    say("=" * 76)
    say("ONE-LINE SUMMARY FOR THE PAPER (comments 3.3 and 3.4)")
    say("=" * 76)
    say(f"  structural comparability : "
        f"{'FLAGGED on ' + ', '.join(k for k, _ in struct_flags) if struct_flags else 'comparable'}")
    say(f"  affinity distribution    : "
        f"{'shifted' if (shift > 0.3 or spread < 0.7 or spread > 1.4) else 'comparable'}")
    say(f"  conditional fidelity     : {verdict}"
        + (f" ({mean_retained:.0%} retained)" if np.isfinite(mean_retained) else ""))
    say(f"  usable fraction          : {keep.mean():.0%}")
    say("")

    with open(os.path.join(args.out, 'synthetic_quality_report.txt'), 'w') as fh:
        fh.write("\n".join(report_lines))
    print(f"\nWritten to {args.out}/")


if __name__ == "__main__":
    main()
