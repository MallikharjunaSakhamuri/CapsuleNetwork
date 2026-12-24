#!/usr/bin/env python
"""
Comment 3.9 and 3.10: the split manifests and synthetic provenance records
that the previous response letter promised (PDF p. 102) and did not supply.

3.9  split_manifest_<split>.csv
     Every identifier in every split CSV, with whether it was retained and,
     if not, the specific reason. This is the evidence behind the "249 of 257
     Core complexes" style statements in Methods, which are otherwise
     unverifiable assertions.

3.10 synthetic_provenance.csv
     Every synthetic graph, with its identifier, whether that identifier
     corresponds to a real PDB entry, its source file and its structural
     statistics. This answers whether the synthetic set is generated or
     augmented, per complex rather than in aggregate.

Pure CPU, no GPU contention, no network.

Usage
  python build_manifests.py --out manifests
"""
import argparse
import json
import os
import pickle

import numpy as np
import pandas as pd

SPLITS = {
    'train': 'training_set_with_affinity.csv',
    'validation': 'validation_set_with_affinity.csv',
    'core': 'core_set_with_affinity.csv',
    'holdout': 'hold_out_set_with_affinity.csv',
}
SUBGRAPHS = {'P': 'protein', 'L': 'ligand', 'I': 'interaction'}


def inspect(pdb_id, dataset, combination):
    """Reproduce the loader's accept/reject decision, and say why."""
    reasons, nodes, edges = [], 0, 0
    for g in combination:
        path = os.path.join(dataset, pdb_id,
                            f"{pdb_id}_{SUBGRAPHS[g]}_graph.json")
        if not os.path.exists(path):
            reasons.append(f"{SUBGRAPHS[g]} graph file absent")
            continue
        try:
            d = json.load(open(path))
        except Exception:
            reasons.append(f"{SUBGRAPHS[g]} graph unreadable")
            continue
        n = d.get('nodes') or []
        if not n:
            reasons.append(f"{SUBGRAPHS[g]} graph has no nodes")
            continue
        nodes += len(n)
        edges += len(d.get('edges') or [])
    return reasons, nodes, edges


def manifests(root, out, combination):
    dataset = os.path.join(root, 'dataset')
    aff = os.path.join(root, 'pdb_ids_Affinity')
    summary = []

    for split, csv in SPLITS.items():
        path = os.path.join(aff, csv)
        if not os.path.exists(path):
            print(f"  {split}: {csv} not found, skipped")
            continue
        df = pd.read_csv(path, dtype={'PDB_ID': str})
        rows = []
        for _, r in df.iterrows():
            pid = str(r['PDB_ID']).lower()
            a = r.get('Affinity_pK')
            reasons = []
            if pd.isna(a):
                reasons.append('affinity missing')
            elif float(a) == 0.0:
                reasons.append('affinity recorded as zero')
            gr, n_nodes, n_edges = inspect(pid, dataset, combination)
            reasons += gr
            rows.append({
                'PDB_ID': pid,
                'split': split,
                'affinity_pK': a,
                'n_nodes': n_nodes,
                'n_edges': n_edges,
                'retained': not reasons,
                'exclusion_reason': '; '.join(reasons),
            })
        m = pd.DataFrame(rows)
        f = os.path.join(out, f'split_manifest_{split}.csv')
        m.to_csv(f, index=False)
        kept = int(m.retained.sum())
        print(f"  {split:11s} {kept:5d} retained of {len(m):5d}  -> {f}")
        if not m.retained.all():
            for reason, k in (m[~m.retained].exclusion_reason
                              .value_counts().items()):
                print(f"      {k:5d}  {reason}")
        summary.append({'split': split, 'listed': len(m), 'retained': kept,
                        'excluded': len(m) - kept})

    s = pd.DataFrame(summary)
    s.to_csv(os.path.join(out, 'split_manifest_summary.csv'), index=False)
    print()
    print(s.to_string(index=False))
    return s



def _rel(path):
    """Relative path where possible. On Windows, relpath raises when the file
    and the working directory sit on different drives, so fall back to the
    absolute path."""
    try:
        return os.path.relpath(path, '.')
    except ValueError:
        return os.path.abspath(path)

def provenance(root, synth_root, out, combination, split='training'):
    """One row per synthetic graph: identity, match against real, structure."""
    aff = os.path.join(root, 'pdb_ids_Affinity')
    real_ids = set()
    for csv in SPLITS.values():
        p = os.path.join(aff, csv)
        if os.path.exists(p):
            d = pd.read_csv(p, dtype={'PDB_ID': str})
            real_ids |= {str(x).lower() for x in d['PDB_ID']}

    sdir = os.path.join(synth_root, f'{split}_synthetic')
    if not os.path.isdir(sdir):
        print(f"  synthetic directory not found: {sdir}")
        return None

    rows = []
    for name in sorted(os.listdir(sdir)):
        d = os.path.join(sdir, name)
        if not os.path.isdir(d):
            continue
        gf = os.path.join(d, f'{name}_{combination}.pkl')
        rec = {
            'synthetic_id': name,
            'matches_real_pdb_id': name.lower() in real_ids,
            'file': _rel(gf) if os.path.exists(gf) else '',
            'file_present': os.path.exists(gf),
        }
        if rec['file_present']:
            try:
                with open(gf, 'rb') as fh:
                    g = pickle.load(fh)
                x = np.asarray(g.get('node_features', []))
                ei = np.asarray(g.get('edge_index', [[], []]))
                n = int(x.shape[0]) if x.ndim == 2 else 0
                e = int(ei.shape[1]) if ei.ndim == 2 else 0
                rec.update({
                    'n_nodes': n,
                    'n_features': int(x.shape[1]) if x.ndim == 2 else 0,
                    'n_edges': e,
                    'mean_degree': round(2.0 * e / n, 4) if n else float('nan'),
                    'stored_pdb_id': g.get('pdb_id', ''),
                    'combination': g.get('combination', ''),
                    'load_status': 'ok',
                })
                # The conditioning affinity is written to a sibling file by
                # the generator, not into the graph pickle itself.
                af = os.path.join(d, f'{name}_affinity.pkl')
                if os.path.exists(af):
                    with open(af, 'rb') as fh:
                        a = pickle.load(fh)
                    rec['affinity_pK'] = float(a.get('affinity', float('nan')))
                else:
                    rec['affinity_pK'] = float('nan')
                    rec['load_status'] = 'ok; affinity file absent'
            except Exception as e:
                rec['load_status'] = f'unreadable: {type(e).__name__}'
        else:
            rec['load_status'] = 'file absent'
        rows.append(rec)

    p = pd.DataFrame(rows)
    f = os.path.join(out, 'synthetic_provenance.csv')
    p.to_csv(f, index=False)
    n = len(p)
    matched = int(p.matches_real_pdb_id.sum())
    print(f"\n  synthetic graphs listed : {n}")
    print(f"  identifiers matching a real PDB entry: {matched} "
          f"({100*matched/max(n,1):.1f}%)")
    print(f"  -> {f}")
    if matched == 0:
        print("  No synthetic identifier corresponds to a real PDB entry, so "
              "the set is\n  generated rather than augmented. Section 3.2 "
              "must say so.")
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='ImmuDeCaps')
    ap.add_argument('--synth-root', default='complete_graphs_20260613_105813')
    ap.add_argument('--combination', default='PLI')
    ap.add_argument('--out', default='manifests')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    print("3.9  split manifests")
    manifests(a.root, a.out, a.combination)
    print("\n3.10 synthetic provenance")
    provenance(a.root, a.synth_root, a.out, a.combination)
    print(f"\nAll files written to {a.out}/")


if __name__ == '__main__':
    main()
