#!/usr/bin/env python
"""
Per-complex embedding export, Comment 6.3.

The comment asks for the learned representations themselves rather than
summary statistics derived from them, so that any claim about what the
capsules encode can be checked independently. For every complex in an
evaluation set this writes:

  capsules         the three high-level capsule vectors, (n, 3, capsule_dim)
  capsule_norms    ||h_k||, the agreement magnitudes, (n, 3)
  routing          the routing coefficients c_P, c_L, c_I, summing to one
  pooled           the vector the regression head actually consumes
  node_embeddings  optional, the pre-pool node matrix, off by default
                   because it is large

Written as a .npz of arrays and a .csv of the scalar columns, in the same
row order and keyed on PDB identifier, so the two join without ambiguity.
The .npz is what a reader needs for a projection or a probing classifier;
the .csv is enough to reproduce the subgroup analyses.

Model construction and evaluation-set assembly are imported from
recalibrate_eval, so there is exactly one definition of each in the
repository and this script cannot drift away from it.

Usage
  python export_embeddings.py --checkpoint saved_models/.../best_....pth \
      --cache cache_final --out embeddings
"""
import argparse
import json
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
def export(model, data, dev, batch, workers, meta, is_base, want_nodes):
    loader = DataLoader(data, batch_size=batch, shuffle=False,
                        num_workers=workers, persistent_workers=workers > 0)
    model.eval()
    caps, norms, routing, pooled, nodes, rows = [], [], [], [], [], []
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
        y = b.y.view(-1)

        # Both architectures stash the pooled graph embedding, the vector
        # the regression head consumes. Exporting it for the baselines too
        # is what lets Figure 14 compare all four models rather than only
        # the two capsule variants; the separation statistics are computed
        # on this vector.
        g = model.last_graph_embeddings
        if g is not None:
            pooled.append(g.detach().cpu().numpy()[:n])

        if not is_base:
            # EdgeAwareCapsuleGNN stashes these on the forward pass.
            # _caps_h is (n_graphs, 3 * capsule_dim), flattened capsules.
            f = model._caps_h.detach().cpu().numpy()
            f = f.reshape(f.shape[0], 3, -1)[:n]
            caps.append(f)
            norms.append(np.linalg.norm(f, axis=2))
            r = model.last_routing_coefficients
            if r is not None:
                routing.append(r.detach().cpu().numpy().reshape(-1, 3)[:n])
            if want_nodes:
                nodes.append(model.last_embeddings.detach().cpu().numpy())

        ids = getattr(b, 'pdb_id', None)
        ids = list(ids)[:n] if ids is not None else [''] * n
        rows += [{'pdb_id': str(i).lower(), 'target_pK': float(t),
                  'predicted_pK': float(q)}
                 for i, t, q in zip(ids, y.cpu().numpy()[:n],
                                    p.cpu().numpy()[:n])]

    out = {}
    if caps:
        out['capsules'] = np.concatenate(caps, 0)
        out['capsule_norms'] = np.concatenate(norms, 0)
    if routing:
        out['routing'] = np.concatenate(routing, 0)
    if pooled:
        out['pooled'] = np.concatenate(pooled, 0)
    if nodes:
        out['node_embeddings'] = np.concatenate(nodes, 0)
    return pd.DataFrame(rows), out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--checkpoint', action='append', required=True)
    ap.add_argument('--cache', type=str, default='')
    ap.add_argument('--combination', type=str, default='PLI')
    ap.add_argument('--splits', type=str, default='core,holdout')
    ap.add_argument('--batch', type=int, default=32)
    ap.add_argument('--workers', type=int, default=0)
    ap.add_argument('--node-embeddings', action='store_true',
                    help='also export the pre-pool node matrix, which is '
                         'large; off by default')
    ap.add_argument('--out', type=str, default='embeddings')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"device: {dev}")

    ds = os.path.join(M.ROOT, 'dataset')
    aff = os.path.join(M.ROOT, 'pdb_ids_Affinity')
    CSV = {'val': 'validation_set_with_affinity.csv',
           'core': 'core_set_with_affinity.csv',
           'holdout': 'hold_out_set_with_affinity.csv'}

    def rd(p):
        d = pd.read_csv(p, dtype={'PDB_ID': str})
        return d[d['Affinity_pK'] != 0]

    splits = [s.strip() for s in a.splits.split(',') if s.strip()]
    sets = {}
    for label in splits:
        sets[label] = M.cached(
            a.cache, f"caps_{a.combination}_{label}_real",
            lambda c=CSV[label], l=label: M.prepare_real(
                rd(os.path.join(aff, c)), ds, a.combination, l))
        print(f"  {label}: {len(sets[label])} graphs")

    manifest = []
    for cp in a.checkpoint:
        model, meta, is_base = load_any(cp, dev)
        name = meta['model']
        print(f"\n{name} ({meta['architecture']}, gamma {meta['gamma']}, "
              f"seed {meta['seed']}) from {meta['checkpoint']}")
        if is_base:
            print("  baseline architecture: pooled graph embedding and "
                  "predictions, no capsules or routing")
        for label in splits:
            df, arrays = export(model, sets[label], dev, a.batch, a.workers,
                                meta, is_base, a.node_embeddings)
            stem = (f"{name.lower().replace('-', '_')}_{a.combination}"
                    f"_seed{meta['seed']}_{label}")
            base = os.path.join(a.out, stem)
            if arrays:
                np.savez_compressed(f"{base}_embeddings.npz",
                                    pdb_id=df.pdb_id.to_numpy(), **arrays)
                print("  " + ", ".join(f"{k}{v.shape}"
                                       for k, v in arrays.items()))
            for key, labels in (('routing', 'routing'),
                                ('capsule_norms', 'capsule_norm')):
                if key in arrays:
                    for i, ch in enumerate(('P', 'L', 'I')):
                        df[f'{labels}_{ch}'] = arrays[key][:, i]
            df.to_csv(f"{base}_embeddings.csv", index=False)
            print(f"  wrote {base}_embeddings.csv  {len(df)} complexes")
            manifest.append({
                'model': name, 'evaluation_set': label,
                'checkpoint': meta['checkpoint'], 'seed': meta['seed'],
                'gamma': meta['gamma'], 'combination': a.combination,
                'n_complexes': int(len(df)),
                'arrays': {k: list(v.shape) for k, v in arrays.items()},
                'files': [f"{stem}_embeddings.csv"]
                         + ([f"{stem}_embeddings.npz"] if arrays else []),
            })

    p = os.path.join(a.out, 'embeddings_manifest.json')
    with open(p, 'w') as fh:
        json.dump({
            'description': 'Per-complex learned representations, Comment 6.3',
            'capsule_axis': 'axis 1 of capsules is (protein, ligand, '
                            'interaction)',
            'row_order': 'the pdb_id array in each npz matches its csv rows',
            'units': 'target_pK and predicted_pK are in pK units',
            'exports': manifest,
        }, fh, indent=2)
    print(f"\nwrote {p}  {len(manifest)} exports")


if __name__ == '__main__':
    main()
