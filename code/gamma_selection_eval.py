#!/usr/bin/env python
"""
Gamma selection on the common prediction term, Comments 4.4 and 4.5.

The early-stopping line in the training log reports the total validation
loss, which is

    MSE + lambda_recon * reconstruction + gamma * curvature

That quantity is not comparable across gamma settings, because the
objective itself changes with gamma. Selecting gamma by it would be exactly
the error Comment 4.5 identifies, with a protocol wrapped around it.

The quantity that is common to every setting is the validation MSE, the
prediction term alone. This script loads each saved checkpoint and
evaluates it on the validation set, so the comparison is made at the
checkpoint each run actually stopped at rather than at whichever epoch
happened to be logged.

Validation is real complexes only, as in training.

Usage
  python gamma_selection_eval.py --checkpoint-glob 'saved_models/ImmuDeCaps*/best_*PLI*.pth' \
      --cache cache_gamma --out gamma_selection.csv
"""
import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd
import torch
from torch_geometric.loader import DataLoader

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import immudecaps_capacity_v2 as M
from recalibrate_eval import load_any


@torch.no_grad()
def evaluate(model, data, dev, batch, meta, is_base):
    loader = DataLoader(data, batch_size=batch, shuffle=False, num_workers=0)
    model.eval()
    P, Y = [], []
    for b in loader:
        n = b.y.numel()
        b = b.to(dev)
        if is_base:
            p = model(b.x, b.edge_index, b.batch).squeeze()
        else:
            p = model(b.x, b.edge_index, b.edge_attr, b.batch,
                      getattr(b, 'edge_type_counts', None)).squeeze()
        if p.dim() == 0:
            p = p.unsqueeze(0)
        if meta['standardise_y']:
            p = p * meta['y_sd'] + meta['y_mu']
        P.append(p.cpu().numpy()[:n])
        Y.append(b.y.view(-1).cpu().numpy()[:n])
    p, y = np.concatenate(P), np.concatenate(Y)
    e = p - y
    r = (float(np.corrcoef(p, y)[0, 1])
         if p.std() > 0 and y.std() > 0 else float('nan'))
    return dict(n=int(len(y)), val_mse=float((e ** 2).mean()),
                val_rmse=float(np.sqrt((e ** 2).mean())),
                val_mae=float(np.abs(e).mean()), val_rp=r)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', action='append', default=[])
    ap.add_argument('--checkpoint-glob', default='')
    ap.add_argument('--cache', default='')
    ap.add_argument('--combination', default='PLI')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--out', default='gamma_selection.csv')
    a = ap.parse_args()

    cps = list(a.checkpoint)
    if a.checkpoint_glob:
        cps += sorted(glob.glob(a.checkpoint_glob))
    cps = sorted(set(cps))
    if not cps:
        sys.exit("no checkpoints given")

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {dev}, {len(cps)} checkpoints")

    aff = os.path.join(M.ROOT, 'pdb_ids_Affinity')
    ds = os.path.join(M.ROOT, 'dataset')
    v = pd.read_csv(os.path.join(aff, 'validation_set_with_affinity.csv'),
                    dtype={'PDB_ID': str})
    v = v[v['Affinity_pK'] != 0]
    val = M.cached(a.cache, f"caps_{a.combination}_val_real",
                   lambda: M.prepare_real(v, ds, a.combination, 'val'))
    print(f"validation graphs (real only): {len(val)}")

    rows = []
    for cp in cps:
        try:
            model, meta, is_base = load_any(cp, dev)
        except Exception as e:
            print(f"  skipped {os.path.basename(cp)}: {e}")
            continue
        r = evaluate(model, val, dev, a.batch, meta, is_base)
        rows.append(dict(checkpoint=os.path.basename(cp), model=meta['model'],
                         gamma=meta['gamma'], seed=meta['seed'],
                         best_epoch=meta.get('best_epoch'), **r))
        print(f"  gamma {meta['gamma']:<5} seed {meta['seed']:<5} "
              f"val MSE {r['val_mse']:.4f}  val Rp {r['val_rp']:.4f}  "
              f"{os.path.basename(cp)}")

    t = pd.DataFrame(rows).sort_values(['gamma', 'seed'])
    t.to_csv(a.out, index=False)
    print(f"\nwrote {a.out}")
    print(t[['model', 'gamma', 'seed', 'best_epoch', 'val_mse', 'val_rmse',
             'val_rp']].round(4).to_string(index=False))

    if t.gamma.notna().any():
        best = t.loc[t.val_mse.idxmin()]
        print(f"\nLowest validation MSE: gamma {best.gamma} "
              f"({best.val_mse:.4f})")
        spread = t.groupby('gamma').val_mse.min()
        print("\nMinimum validation MSE per gamma:")
        print(spread.round(4).to_string())
        lo = float(spread.min())
        close = spread[spread <= lo * 1.05]
        if len(close) > 1:
            print(f"\n  Settings within 5 per cent of the minimum: "
                  f"{list(close.index)}. These are not separated by this "
                  f"criterion; report the sweep rather than a single "
                  f"selected value.")


if __name__ == '__main__':
    main()
