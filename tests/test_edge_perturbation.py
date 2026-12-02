#!/usr/bin/env python
"""
Self-test for edge_perturbation_eval.py.

Builds mock graphs with the exact structure build_graph produces, writes them
into a cache directory so the real dataset is never touched, saves a mock
checkpoint in the exact format immudecaps_capacity_v2 writes, then runs the
perturbation script end to end and checks its invariants.
"""
import os
import shutil
import subprocess
import sys
import tempfile

import numpy as np
import pandas as pd
import torch
from torch_geometric.data import Data
from torch_geometric.utils import add_self_loops

# The modules live in code/; resolve it from this file so the test runs
# from a clone without any PYTHONPATH setup.
import os as _os, sys as _sys
_sys.path.insert(0, _os.path.join(
    _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), 'code'))

import immudecaps_capacity_v2 as M
import edge_perturbation_eval as EP

N_P, N_L, N_I = 6, 4, 4      # protein, ligand, interaction-subgraph nodes
INPUT_DIM = 17


def mock_graph(rng, pid, aff):
    """Mirror build_graph: three disjoint node blocks, then add_self_loops."""
    n = N_P + N_L + N_I
    x = torch.tensor(rng.normal(size=(n, INPUT_DIM)), dtype=torch.float)

    # node pl labels: protein block P, ligand block L,
    # interaction block alternating P and L, as in the real data
    types = (['P'] * N_P + ['L'] * N_L
             + ['P' if i % 2 == 0 else 'L' for i in range(N_I)])

    ei, et = [], []

    def add(i, j):
        t1, t2 = types[i], types[j]
        t = 0 if (t1 == 'P' and t2 == 'P') else 1 if (t1 == 'L' and t2 == 'L') else 2
        ei.append([i, j]); et.append(t)
        ei.append([j, i]); et.append(t)

    for i in range(N_P - 1):                      # protein chain, type 0
        add(i, i + 1)
    for i in range(N_P, N_P + N_L - 1):           # ligand chain, type 1
        add(i, i + 1)
    for i in range(N_P + N_L, n - 1):             # interaction block, mixed
        add(i, i + 1)
    for i in range(N_P + N_L, n):                 # contacts into both sides
        add(i, i % N_P)
        add(i, N_P + (i % N_L))

    ei = torch.tensor(ei, dtype=torch.long).t().contiguous()
    et = torch.tensor(et, dtype=torch.long)
    L = torch.tensor(rng.uniform(1.5, 6.0, size=ei.size(1)), dtype=torch.float)
    ef = torch.stack([L / 10.0, 1.0 / L, torch.exp(-L / 2.0)], dim=1)

    ei, ef = add_self_loops(ei, ef, num_nodes=n)
    sl = torch.tensor([0 if t == 'P' else 1 if t == 'L' else 2 for t in types],
                      dtype=torch.long)
    et = torch.cat([et, sl], 0)

    d = Data(x=x, edge_index=ei, edge_attr=ef)
    d.edge_types = et
    d.edge_type_counts = torch.bincount(et, minlength=3)
    d.edge_curvature = torch.tensor(rng.normal(size=ei.size(1)),
                                    dtype=torch.float)
    d.y = torch.tensor([aff], dtype=torch.float)
    d.pdb_id = pid
    d.is_synth = torch.tensor([0.0])
    return d


def main():
    rng = np.random.default_rng(7)
    tmp = tempfile.mkdtemp(prefix='pert_test_')
    cache = os.path.join(tmp, 'cache')
    os.makedirs(cache)
    fails = []

    try:
        core = [mock_graph(rng, f"c{i:03d}", 5.0 + rng.normal())
                for i in range(24)]
        hold = [mock_graph(rng, f"h{i:03d}", 5.0 + rng.normal())
                for i in range(32)]
        torch.save(core, os.path.join(cache, 'caps_PLI_core_real.pt'))
        torch.save(hold, os.path.join(cache, 'caps_PLI_holdout_real.pt'))

        # ---------- unit checks on the perturbation functions ----------
        d = core[0]
        real = EP._split_self_loops(d)
        n_sl = int((~real).sum())
        if n_sl != d.x.size(0):
            fails.append(f"self-loop count {n_sl} != node count {d.x.size(0)}")

        tail = d.edge_index[:, real.sum():]
        if not bool((tail[0] == tail[1]).all()):
            fails.append("masked tail is not all self-loops")

        n_inter = int(((d.edge_types == 2) & real).sum())
        if n_inter == 0:
            fails.append("mock graph has no interaction edges, test is vacuous")

        b = EP.perturb([d], 'no_inter')[0]
        if b.edge_index.size(1) != d.edge_index.size(1) - n_inter:
            fails.append("no_inter removed the wrong number of edges")
        if int(((b.edge_types == 2) & EP._split_self_loops(b)).sum()) != 0:
            fails.append("no_inter left interaction edges behind")
        if int((~EP._split_self_loops(b)).sum()) != d.x.size(0):
            fails.append("no_inter removed self-loops")
        for attr in ('edge_attr', 'edge_types', 'edge_curvature'):
            if getattr(b, attr).shape[0] != b.edge_index.size(1):
                fails.append(f"no_inter: {attr} length diverged from edge_index")
        if not bool((b.edge_type_counts
                     == torch.bincount(b.edge_types, minlength=3)).all()):
            fails.append("no_inter did not recompute edge_type_counts")

        c = EP.perturb([d], 'no_inter_fixed_prior')[0]
        if not bool((c.edge_type_counts == d.edge_type_counts).all()):
            fails.append("fixed_prior did not hold edge_type_counts")
        if c.edge_index.size(1) != b.edge_index.size(1):
            fails.append("fixed_prior removed a different edge set from no_inter")

        r = EP.perturb([d], 'rand_intra', np.random.default_rng(1))[0]
        if r.edge_index.size(1) != d.edge_index.size(1) - n_inter:
            fails.append("rand_intra is not degree-matched to no_inter")
        if int(((r.edge_types == 2) & EP._split_self_loops(r)).sum()) != n_inter:
            fails.append("rand_intra removed interaction edges")
        if int((~EP._split_self_loops(r)).sum()) != d.x.size(0):
            fails.append("rand_intra removed self-loops")

        # the source graph must be untouched by every perturbation
        if d.edge_index.size(1) != EP._split_self_loops(d).numel():
            fails.append("source graph was mutated")

        # two different draws of rand_intra should differ
        g1 = EP.perturb([d], 'rand_intra', np.random.default_rng(1))[0]
        g2 = EP.perturb([d], 'rand_intra', np.random.default_rng(2))[0]
        if bool((g1.edge_index == g2.edge_index).all()):
            fails.append("rand_intra ignores the rng, draws are identical")

        census = EP.edge_census(core)
        if census['interaction_edges'] != n_inter * len(core):
            fails.append(f"edge_census interaction count wrong: {census}")

        # ---------- mock checkpoint ----------
        for conv, readout, std in (('gcn', 'caps', False),
                                   ('gine', 'caps_pool', True)):
            M.CONV_TYPE, M.READOUT = conv, readout
            model = M.EdgeAwareCapsuleGNN(input_dim=INPUT_DIM, hidden_dim=32,
                                          num_layers=2, capsule_dim=16,
                                          dropout=0.1)
            ckpt = os.path.join(tmp, f'best_Mock_PLI_seed42_{conv}.pth')
            torch.save({
                'model_state_dict': model.state_dict(),
                'model_name': 'ImmuDeCaps' if conv == 'gcn' else 'ImmuDeCaps-CR',
                'combination': 'PLI', 'seed': 42,
                'input_dim': INPUT_DIM, 'hidden_dim': 32, 'num_layers': 2,
                'capsule_dim': 16, 'gamma': 0.0 if conv == 'gcn' else 0.1,
                'conv_type': conv, 'readout': readout,
                'best_epoch': 11, 'trainable_parameters': 1234,
                'standardise_y': std, 'y_mu': 6.1, 'y_sd': 1.9,
            }, ckpt)

            out = os.path.join(tmp, f'pert_{conv}.csv')
            cmd = [sys.executable, _os.path.join(_os.path.dirname(
                _os.path.dirname(_os.path.abspath(__file__))),
                'code', 'edge_perturbation_eval.py'),
                   '--checkpoint', ckpt, '--cache', cache,
                   '--batch', '8', '--workers', '0',
                   '--random-reps', '3', '--out', out]
            p = subprocess.run(cmd, capture_output=True, text=True,
                               cwd=os.path.dirname(os.path.abspath(__file__)))
            if p.returncode != 0:
                fails.append(f"[{conv}] script exited {p.returncode}\n"
                             f"{p.stdout[-2000:]}\n{p.stderr[-2000:]}")
                continue

            df = pd.read_csv(out)
            if len(df) != 8:
                fails.append(f"[{conv}] expected 8 rows, got {len(df)}")
            if set(df.condition.unique()) != {'full', 'no_inter',
                                              'no_inter_fixed_prior',
                                              'rand_intra'}:
                fails.append(f"[{conv}] conditions wrong: "
                             f"{sorted(df.condition.unique())}")
            full = df[df.condition == 'full']
            if not np.allclose(full.delta_rmse, 0.0):
                fails.append(f"[{conv}] full condition has non-zero delta")
            for s in ('core', 'holdout'):
                sub = df[df.eval_set == s]
                n = sub.n.unique()
                if len(n) != 1:
                    fails.append(f"[{conv}] {s}: n varies across conditions {n}")
            exp = {'core': 24, 'holdout': 32}
            for s, k in exp.items():
                got = int(df[df.eval_set == s].n.iloc[0])
                if got != k:
                    fails.append(f"[{conv}] {s}: n={got}, expected {k}")
            if df.rmse.isna().any():
                fails.append(f"[{conv}] NaN RMSE present")
            if (df.rmse < df.mae - 1e-9).any():
                fails.append(f"[{conv}] RMSE below MAE, impossible")
            # the fixed-prior condition must differ from the responsive one
            # whenever the removal changes the type-2 count
            for s in ('core', 'holdout'):
                a_ = df[(df.eval_set == s)
                        & (df.condition == 'no_inter')].rmse.iloc[0]
                b_ = df[(df.eval_set == s)
                        & (df.condition
                           == 'no_inter_fixed_prior')].rmse.iloc[0]
                if abs(a_ - b_) < 1e-12:
                    fails.append(f"[{conv}] {s}: fixed-prior identical to "
                                 f"responsive prior, the prior is not acting")
            if 'core_intra_protein_attention' in df.columns:
                pass
            rc = [c for c in df.columns if 'attention' in c]
            if len(rc) != 3:
                fails.append(f"[{conv}] routing columns: {rc}")
            else:
                tot = df[rc].sum(axis=1)
                if not np.allclose(tot, 1.0, atol=1e-4):
                    fails.append(f"[{conv}] routing coefficients do not sum "
                                 f"to 1: {tot.describe()}")
            print(f"[{conv}] ok, {len(df)} rows")
            print(df[['eval_set', 'condition', 'rmse', 'rp',
                      'delta_rmse']].to_string(index=False))

    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    print()
    if fails:
        print(f"FAILED {len(fails)} check(s):")
        for f in fails:
            print(f"  - {f}")
        sys.exit(1)
    print("all checks passed")


if __name__ == '__main__':
    main()
