#!/usr/bin/env python
"""
Interaction-edge perturbation evaluation.

Produces the evidence for revised Figure 29 and for Reviewer #5 Concern #6.
No training. A trained PLI checkpoint is evaluated four times on the same
graphs, with only the edge set presented at inference changed:

  A  full        full PLI graph, reference condition
  B  no_inter    protein-ligand interaction edges removed, edge_type_counts
                 recomputed from the surviving edges, so the routing prior
                 responds to the removal as it would on a graph without them
  C  no_inter_fixed_prior
                 the same edges removed, but edge_type_counts held at the
                 full-graph values, so the routing prior is unchanged and the
                 measured change is attributable to message passing alone
  D  rand_intra  a random subset of intra-molecular edges removed, of the same
                 size as the interaction edge set, averaged over --random-reps
                 draws. Degree-matched control: it establishes that the
                 degradation in B and C is specific to interaction contacts
                 and not a consequence of removing edges as such

Self-loops are never removed, in any condition. Node features are never
changed, so the interaction-subgraph nodes and the feature-17 indicator are
present in every condition.

Usage
  python edge_perturbation_eval.py \
      --checkpoint best_ImmuDeCaps_PLI_seed42_<stamp>.pth \
      --cache ./cache --batch 32 --workers 3 \
      --out perturbation_immudecaps.csv

  Several checkpoints in one call:
      --checkpoint a.pth --checkpoint b.pth
"""
import argparse
import copy
import json
import os
import sys

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch_geometric.loader import DataLoader

import immudecaps_capacity_v2 as M

INTER_TYPE = 2
SELF_LOOP_START = None   # resolved per graph: self-loops are the final N edges


# ----------------------------------------------------------------------
# perturbations
# ----------------------------------------------------------------------
def _split_self_loops(d):
    """Return a mask over edges that is True for the real (non-self-loop) edges.

    build_graph appends self-loops last, one per node, via add_self_loops, so
    the final x.size(0) edges are the self-loops. This is checked rather than
    assumed.
    """
    n = d.x.size(0)
    e = d.edge_index.size(1)
    if e < n:
        raise ValueError(f"fewer edges ({e}) than nodes ({n})")
    tail = d.edge_index[:, e - n:]
    if not bool((tail[0] == tail[1]).all()):
        raise ValueError("final n edges are not all self-loops; "
                         "graph construction has changed")
    mask = torch.ones(e, dtype=torch.bool)
    mask[e - n:] = False
    return mask


def _apply_mask(d, keep, fixed_prior_counts=None):
    """Keep the edges where `keep` is True. Self-loops must already be True."""
    out = copy.copy(d)
    out.edge_index = d.edge_index[:, keep]
    out.edge_attr = d.edge_attr[keep]
    out.edge_types = d.edge_types[keep]
    if hasattr(d, 'edge_curvature') and d.edge_curvature is not None:
        out.edge_curvature = d.edge_curvature[keep]
    if fixed_prior_counts is not None:
        out.edge_type_counts = fixed_prior_counts.clone()
    else:
        out.edge_type_counts = torch.bincount(out.edge_types, minlength=3)
    return out


def perturb(data, condition, rng=None):
    """Return a new list of graphs under the named condition."""
    out = []
    for d in data:
        real = _split_self_loops(d)
        if condition == 'full':
            out.append(d)
            continue

        is_inter = (d.edge_types == INTER_TYPE) & real

        if condition in ('no_inter', 'no_inter_fixed_prior'):
            keep = ~is_inter
            fixed = d.edge_type_counts if condition.endswith('fixed_prior') else None
            out.append(_apply_mask(d, keep, fixed))

        elif condition == 'rand_intra':
            k = int(is_inter.sum())
            intra_idx = torch.nonzero(real & ~is_inter, as_tuple=False).ravel()
            keep = torch.ones(d.edge_index.size(1), dtype=torch.bool)
            if k > 0 and len(intra_idx) > 0:
                k = min(k, len(intra_idx))
                pick = torch.from_numpy(
                    rng.choice(len(intra_idx), size=k, replace=False))
                keep[intra_idx[pick]] = False
            out.append(_apply_mask(d, keep, None))

        else:
            raise ValueError(f"unknown condition {condition}")
    return out


# ----------------------------------------------------------------------
# evaluation
# ----------------------------------------------------------------------
@torch.no_grad()
def run_eval(model, data, dev, batch, workers, y_mu, y_sd, standardise):
    loader = DataLoader(data, batch_size=batch, shuffle=False,
                        num_workers=workers,
                        persistent_workers=workers > 0)
    model.eval()
    P, T, R = [], [], []
    for b in loader:
        ids_len = b.y.numel()
        b = b.to(dev)
        p = model(b.x, b.edge_index, b.edge_attr, b.batch,
                  getattr(b, 'edge_type_counts', None)).squeeze()
        if p.dim() == 0:
            p = p.unsqueeze(0)
        if standardise:
            p = p * y_sd + y_mu
        y = b.y
        if y.dim() == 0:
            y = y.unsqueeze(0)
        P.extend(p.cpu().numpy().tolist()[:ids_len])
        T.extend(y.cpu().numpy().tolist()[:ids_len])
        ra = model.routing_analysis()
        if ra:
            R.append(ra)
    P, T = np.asarray(P, float), np.asarray(T, float)
    rp = (float(pearsonr(P, T)[0])
          if len(P) > 1 and P.std() > 1e-8 and T.std() > 1e-8 else float('nan'))
    rmse = float(np.sqrt(np.mean((P - T) ** 2)))
    mae = float(np.mean(np.abs(P - T)))
    rout = {k: float(np.mean([r[k] for r in R])) for k in R[0]} if R else {}
    return {'n': len(P), 'rp': rp, 'rmse': rmse, 'mae': mae, **rout}


def load_model(ckpt_path, dev):
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    # The model constructor reads CONV_TYPE and READOUT from module globals,
    # so they are set from the checkpoint before construction.
    M.CONV_TYPE = ck.get('conv_type', 'gcn')
    M.READOUT = ck.get('readout', 'caps')
    model = M.EdgeAwareCapsuleGNN(
        input_dim=ck['input_dim'], hidden_dim=ck['hidden_dim'],
        num_layers=ck['num_layers'], capsule_dim=ck['capsule_dim'],
        dropout=0.1)
    model.load_state_dict(ck['model_state_dict'])
    model = model.to(dev)
    meta = {
        'checkpoint': os.path.basename(ckpt_path),
        'model': ck.get('model_name', '?'),
        'combination': ck.get('combination', '?'),
        'seed': ck.get('seed', -1),
        'gamma': ck.get('gamma', 0.0),
        'conv_type': M.CONV_TYPE, 'readout': M.READOUT,
        'hidden_dim': ck['hidden_dim'], 'capsule_dim': ck['capsule_dim'],
        'best_epoch': ck.get('best_epoch', -1),
        'trainable_parameters': ck.get('trainable_parameters', -1),
        'standardise_y': bool(ck.get('standardise_y', False)),
        'y_mu': float(ck.get('y_mu', 0.0)), 'y_sd': float(ck.get('y_sd', 1.0)),
    }
    return model, meta


def edge_census(data):
    """Edge counts by type, excluding self-loops. Reported for the methods text."""
    tot = np.zeros(3, dtype=np.int64)
    for d in data:
        real = _split_self_loops(d)
        t = d.edge_types[real].numpy()
        tot += np.bincount(t, minlength=3)[:3]
    return {'intra_protein_edges': int(tot[0]),
            'intra_ligand_edges': int(tot[1]),
            'interaction_edges': int(tot[2])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', action='append', required=True)
    ap.add_argument('--cache', type=str, default='')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--combination', type=str, default='PLI')
    ap.add_argument('--random-reps', type=int, default=5,
                    help='draws for the degree-matched random-removal control')
    ap.add_argument('--random-seed', type=int, default=20261201)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--out', type=str, default='perturbation_results.csv')
    a = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {dev}")

    ds = os.path.join(M.ROOT, 'dataset')
    aff = os.path.join(M.ROOT, 'pdb_ids_Affinity')
    tag = f"_limit{a.limit}" if a.limit else ""

    def rd(p):
        d = pd.read_csv(p, dtype={'PDB_ID': str})
        d = d[d['Affinity_pK'] != 0]
        return d.head(max(8, a.limit // 10)) if a.limit else d

    sets = {}
    for label, csv in (('core', 'core_set_with_affinity.csv'),
                       ('holdout', 'hold_out_set_with_affinity.csv')):
        key = f"caps_{a.combination}_{label}_real{tag}"
        sets[label] = M.cached(
            a.cache, key,
            lambda c=csv, l=label: M.prepare_real(
                rd(os.path.join(aff, c)), ds, a.combination, l))
        print(f"{label}: {len(sets[label])} graphs")
        print(f"  {json.dumps(edge_census(sets[label]))}")

    rng = np.random.default_rng(a.random_seed)
    rows = []

    for cp in a.checkpoint:
        model, meta = load_model(cp, dev)
        print(f"\n{meta['model']} seed {meta['seed']} "
              f"({meta['conv_type']}, h{meta['hidden_dim']}, "
              f"gamma {meta['gamma']}) from {meta['checkpoint']}")

        for label, data in sets.items():
            ref = None
            for cond in ('full', 'no_inter', 'no_inter_fixed_prior',
                         'rand_intra'):
                if cond == 'rand_intra':
                    reps = []
                    for _ in range(a.random_reps):
                        pd_ = perturb(data, cond, rng)
                        reps.append(run_eval(model, pd_, dev, a.batch,
                                             a.workers, meta['y_mu'],
                                             meta['y_sd'],
                                             meta['standardise_y']))
                    r = {k: float(np.mean([x[k] for x in reps]))
                         for k in reps[0]}
                    r['rmse_sd_over_reps'] = float(
                        np.std([x['rmse'] for x in reps], ddof=1)
                        if len(reps) > 1 else 0.0)
                    r['reps'] = a.random_reps
                else:
                    pd_ = perturb(data, cond, rng)
                    r = run_eval(model, pd_, dev, a.batch, a.workers,
                                 meta['y_mu'], meta['y_sd'],
                                 meta['standardise_y'])
                    r['reps'] = 1
                    r['rmse_sd_over_reps'] = 0.0

                if cond == 'full':
                    ref = r
                r['delta_rmse'] = r['rmse'] - ref['rmse']
                r['delta_rp'] = r['rp'] - ref['rp']
                rows.append({**meta, 'eval_set': label,
                             'condition': cond, **r})
                print(f"  {label:8s} {cond:21s} "
                      f"RMSE {r['rmse']:.4f} Rp {r['rp']:.4f} "
                      f"dRMSE {r['delta_rmse']:+.4f}")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}  ({len(df)} rows)")

    print("\nSummary, change in RMSE against the full graph:")
    piv = df[df.condition != 'full'].pivot_table(
        index=['model', 'seed', 'eval_set'], columns='condition',
        values='delta_rmse')
    print(piv.round(4).to_string())


if __name__ == '__main__':
    main()
