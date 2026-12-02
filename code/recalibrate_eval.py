#!/usr/bin/env python
"""
Post-hoc affine recalibration, fitted on validation only.

The GINE capsule configurations rank affinities well and predict them on the
wrong scale: at Core Rp 0.685 the error floor sigma*sqrt(1-Rp^2) is 1.486 but
the measured RMSE is 1.968, a calibration ratio of 1.32. The baseline and the
plain capsule sit at 1.01, essentially perfectly calibrated. The gap is scale,
not ranking.

This script fits y ~ a*pred + b by least squares on the REAL VALIDATION
PARTITION ONLY, then applies that single pair of constants, unchanged, to the
Core and Holdout predictions. No test data of any kind enters the fit.

An affine transform leaves the Pearson correlation exactly unchanged, so the
ranking result is untouched and only the error moves. That is the honest
claim: recalibration cannot manufacture correlation, it can only remove a
scale error.

To keep the Table 4a comparison controlled, run this for EVERY model in the
table, not only the ones it helps. A model already calibrated, such as the
baseline at ratio 1.01, will barely move, and showing that is the point.

Usage
  python recalibrate_eval.py \
      --checkpoint saved_models/ImmuDeCaps/best_...pth \
      --checkpoint saved_models/ImmuGraph/best_...pth \
      --cache graph_cache_caps --batch 32 --workers 0 \
      --out recalibration.csv
"""
import argparse
import os

import numpy as np
import pandas as pd
import torch
from scipy.stats import pearsonr
from torch_geometric.loader import DataLoader

import immudecaps_capacity_v2 as M


# ----------------------------------------------------------------------
def load_any(ckpt_path, dev):
    """Build either architecture from whatever the checkpoint records."""
    ck = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    name = ck.get('model_name', '')
    is_base = name in ('ImmuGraph', 'SynImmuGraph')

    if is_base:
        import immugraph_matched_v2 as B
        model = B.MatchedBaseline(input_dim=ck['input_dim'],
                                  hidden_dim=ck.get('hidden_dim', 64),
                                  num_layers=ck.get('num_layers', 2))
    else:
        M.CONV_TYPE = ck.get('conv_type', 'gcn')
        M.READOUT = ck.get('readout', 'caps')
        model = M.EdgeAwareCapsuleGNN(
            input_dim=ck['input_dim'], hidden_dim=ck['hidden_dim'],
            num_layers=ck['num_layers'], capsule_dim=ck['capsule_dim'],
            dropout=0.1)

    model.load_state_dict(ck['model_state_dict'])
    meta = {
        'checkpoint': os.path.basename(ckpt_path),
        'model': name or '?',
        'combination': ck.get('combination', 'PLI'),
        'seed': ck.get('seed', -1),
        'gamma': ck.get('gamma', 0.0),
        'conv_type': ck.get('conv_type', '-'),
        'readout': ck.get('readout', '-'),
        'hidden_dim': ck.get('hidden_dim', -1),
        'best_epoch': ck.get('best_epoch', -1),
        'standardise_y': bool(ck.get('standardise_y', False)),
        'y_mu': float(ck.get('y_mu', 0.0)),
        'y_sd': float(ck.get('y_sd', 1.0)),
        'architecture': 'baseline' if is_base else 'capsule',
    }
    return model.to(dev), meta, is_base


@torch.no_grad()
def predict(model, data, dev, batch, workers, meta, is_base):
    loader = DataLoader(data, batch_size=batch, shuffle=False,
                        num_workers=workers,
                        persistent_workers=workers > 0)
    model.eval()
    P, T = [], []
    for b in loader:
        n = b.y.numel()
        b = b.to(dev)
        if is_base:
            # MatchedBaseline.forward(x, edge_index, batch): the MPNN
            # aggregates with mean and consumes no edge features.
            p = model(b.x, b.edge_index, b.batch).squeeze()
        else:
            p = model(b.x, b.edge_index, b.edge_attr, b.batch,
                      getattr(b, 'edge_type_counts', None)).squeeze()
        if p.dim() == 0:
            p = p.unsqueeze(0)
        if meta['standardise_y']:
            p = p * meta['y_sd'] + meta['y_mu']
        y = b.y
        if y.dim() == 0:
            y = y.unsqueeze(0)
        P.extend(p.cpu().numpy().tolist()[:n])
        T.extend(y.cpu().numpy().tolist()[:n])
    return np.asarray(P, float), np.asarray(T, float)


def metrics(pred, true):
    rp = (float(pearsonr(pred, true)[0])
          if len(pred) > 1 and pred.std() > 1e-8 and true.std() > 1e-8
          else float('nan'))
    rmse = float(np.sqrt(np.mean((pred - true) ** 2)))
    mae = float(np.mean(np.abs(pred - true)))
    sd = float(true.std(ddof=1))
    floor = sd * np.sqrt(max(0.0, 1 - rp * rp)) if np.isfinite(rp) else np.nan
    return {'n': len(pred), 'rp': rp, 'rmse': rmse, 'mae': mae,
            'target_sd': sd, 'rmse_floor': float(floor),
            'calibration_ratio': float(rmse / floor) if floor else np.nan}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', action='append', required=True)
    ap.add_argument('--cache', type=str, default='')
    ap.add_argument('--combination', type=str, default='PLI')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--out', type=str, default='recalibration.csv')
    a = ap.parse_args()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {dev}")

    ds = os.path.join(M.ROOT, 'dataset')
    aff = os.path.join(M.ROOT, 'pdb_ids_Affinity')

    def rd(p):
        d = pd.read_csv(p, dtype={'PDB_ID': str})
        return d[d['Affinity_pK'] != 0]

    sets = {}
    for label, csv in (('val', 'validation_set_with_affinity.csv'),
                       ('core', 'core_set_with_affinity.csv'),
                       ('holdout', 'hold_out_set_with_affinity.csv')):
        sets[label] = M.cached(
            a.cache, f"caps_{a.combination}_{label}_real",
            lambda c=csv, l=label: M.prepare_real(
                rd(os.path.join(aff, c)), ds, a.combination, l))
        print(f"  {label}: {len(sets[label])} graphs")

    rows = []
    for cp in a.checkpoint:
        model, meta, is_base = load_any(cp, dev)
        print(f"\n{meta['model']} ({meta['architecture']}, "
              f"{meta['conv_type']}, gamma {meta['gamma']}) "
              f"from {meta['checkpoint']}")

        pv, tv = predict(model, sets['val'], dev, a.batch, a.workers,
                         meta, is_base)
        # least squares y = a*pred + b, VALIDATION ONLY
        if pv.std() < 1e-8:
            print("  validation predictions have no variance, "
                  "recalibration undefined; skipping")
            continue
        slope, intercept = np.polyfit(pv, tv, 1)
        print(f"  recalibration fitted on {len(pv)} validation complexes: "
              f"y = {slope:.4f} * pred + {intercept:.4f}")

        for label in ('core', 'holdout'):
            p, t = predict(model, sets[label], dev, a.batch, a.workers,
                           meta, is_base)
            raw = metrics(p, t)
            cal = metrics(slope * p + intercept, t)
            rows.append({**meta, 'eval_set': label,
                         'slope': float(slope), 'intercept': float(intercept),
                         **{f'raw_{k}': v for k, v in raw.items()},
                         **{f'cal_{k}': v for k, v in cal.items()},
                         'rmse_improvement': raw['rmse'] - cal['rmse']})
            print(f"  {label:8s} raw  RMSE {raw['rmse']:.4f} "
                  f"Rp {raw['rp']:.4f} ratio {raw['calibration_ratio']:.3f}")
            print(f"  {label:8s} cal  RMSE {cal['rmse']:.4f} "
                  f"Rp {cal['rp']:.4f} ratio {cal['calibration_ratio']:.3f}"
                  f"   ({raw['rmse'] - cal['rmse']:+.4f})")
            dr = abs(raw['rp'] - cal['rp'])
            if dr > 1e-6:
                print(f"  WARNING: Rp moved by {dr:.2e}. An affine transform "
                      f"cannot change Pearson r; investigate.")

    df = pd.DataFrame(rows)
    df.to_csv(a.out, index=False)
    print(f"\nWrote {a.out}  ({len(df)} rows)")
    cols = ['model', 'conv_type', 'gamma', 'eval_set', 'raw_rmse',
            'cal_rmse', 'raw_rp', 'raw_calibration_ratio',
            'cal_calibration_ratio']
    cols = [c for c in cols if c in df.columns]
    print()
    print(df[cols].round(4).to_string(index=False))


if __name__ == '__main__':
    main()
