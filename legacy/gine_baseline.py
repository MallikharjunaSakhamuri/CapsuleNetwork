# -*- coding: utf-8 -*-
"""
Strong conventional GNN baseline (GINE) for Reviewer #6 comment H.

Rationale
---------
Reviewer #6 observes that ImmuGraph underperforms standard literature GCNs and
that the capsule advantage is therefore demonstrated against a weak comparator.
ImmuGraph is retained unchanged as the original controlled minimal baseline.
This file adds a strong non-capsule comparator.

Fairness by construction
------------------------
This module IMPORTS the data pipeline from immudecaps.py rather than
reimplementing it. The baseline therefore receives, by construction and not by
assertion:

  * the same 17-dimensional node features (create_enhanced_features)
  * the same 3-dimensional edge features (length/10, 1/length, exp(-length/2))
  * the same per-graph feature normalisation (fast_normalize)
  * the same self-loop handling
  * the same malformed-edge filtering
  * the same combined real + synthetic training set
  * the same seeds, epoch budget, optimiser, scheduler and clipping

The ONLY differences from ImmuDeCaps are architectural:
  * GINE message passing instead of capsule routing
  * mean + max pooling instead of a capsule graph embedding
  * no reconstruction decoder
  * no curvature regularisation

That isolates the capsule mechanism, which is what the reviewer asked for.

Usage
-----
Place beside immudecaps.py (rename immudecaps_2__1_.py to immudecaps.py) and:

    python3 gine_baseline.py
"""

import os
import csv
import json as _json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch_geometric.nn import GINEConv, global_mean_pool, global_max_pool
from torch_geometric.loader import DataLoader

# ------------------------------------------------------------------
# Import the ImmuDeCaps pipeline. Identical data handling by construction.
# ------------------------------------------------------------------
from immudecaps import (
    load_csv,
    prepare_combined_training_dataset,
    prepare_real_dataset_combined,
    set_global_seed,
    SEEDS,
    USE_EARLY_STOPPING,
    EARLY_STOPPING_PATIENCE,
    SKIP_LOG,
)

COMBINATION = 'PLI'      # this comparison is PLI-only by design
HIDDEN_DIM = 64
NUM_LAYERS = 3
DROPOUT = 0.1
EPOCHS = 150
BATCH_SIZE = 4           # matches ImmuDeCaps
ACCUMULATION_STEPS = 2   # matches ImmuDeCaps (effective batch 8)


# ==================================================================
# MODEL
# ==================================================================

class StrongGINEBaseline(nn.Module):
    """
    Conventional message-passing baseline using GINEConv.

    Consumes the same node and edge features as ImmuDeCaps but has no
    capsules, no routing, no reconstruction decoder and no curvature term.
    """

    def __init__(self, input_dim=17, edge_dim=3, hidden_dim=HIDDEN_DIM,
                 num_layers=NUM_LAYERS, dropout=DROPOUT):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.input_dim = input_dim

        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.edge_proj = nn.Linear(edge_dim, hidden_dim)

        self.convs = nn.ModuleList()
        self.norms = nn.ModuleList()
        for _ in range(num_layers):
            mlp = nn.Sequential(
                nn.Linear(hidden_dim, hidden_dim),
                nn.ReLU(),
                nn.Linear(hidden_dim, hidden_dim),
            )
            self.convs.append(GINEConv(nn=mlp, edge_dim=hidden_dim))
            self.norms.append(nn.LayerNorm(hidden_dim))

        self.dropout = nn.Dropout(dropout)

        graph_dim = hidden_dim * 2      # mean + max pooling
        self.predictor = nn.Sequential(
            nn.Linear(graph_dim, hidden_dim),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1),
        )

        self.last_graph_embeddings = None

    def forward(self, x, edge_index, edge_attr, batch,
                edge_types=None, edge_type_counts=None):
        # edge_types / edge_type_counts are accepted and ignored, so this
        # model is call-compatible with the ImmuDeCaps evaluation helpers.
        x = F.relu(self.input_proj(x))
        e = self.edge_proj(edge_attr)

        for conv, norm in zip(self.convs, self.norms):
            residual = x
            x = conv(x, edge_index, e)
            x = self.dropout(F.relu(norm(x)))
            x = x + residual

        graph_embedding = torch.cat(
            [global_mean_pool(x, batch), global_max_pool(x, batch)], dim=1)
        self.last_graph_embeddings = graph_embedding.detach()
        return self.predictor(graph_embedding)


# ==================================================================
# TRAIN / TEST
# ==================================================================

def train_gine(model, train_loader, val_loader, device, seed, out_dir,
               epochs=EPOCHS):
    """Optimisation protocol identical to ImmuDeCaps, minus the extra losses."""
    model = model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=5, T_mult=2, eta_min=1e-6)

    best_val = float('inf')
    best_state = None
    patience = 0
    epoch_log = []

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)
    wall_start = time.time()

    for epoch in range(epochs):
        model.train()
        epoch_start = time.time()
        total = 0.0
        optimizer.zero_grad()
        pending = False

        for i, batch in enumerate(train_loader):
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.edge_attr,
                         batch.batch).squeeze()
            loss = criterion(pred, batch.y)
            (loss / ACCUMULATION_STEPS).backward()
            pending = True

            if (i + 1) % ACCUMULATION_STEPS == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()
                optimizer.zero_grad()
                pending = False
            total += loss.item()

        if pending:
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            optimizer.zero_grad()

        model.eval()
        val_total = 0.0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch.x, batch.edge_index, batch.edge_attr,
                             batch.batch).squeeze()
                val_total += criterion(pred, batch.y).item()

        avg_val = val_total / max(len(val_loader), 1)
        scheduler.step()

        epoch_log.append({
            'epoch': epoch, 'seed': seed,
            'train_pred': total / max(len(train_loader), 1),
            'val_pred': avg_val,
            'lr': optimizer.param_groups[0]['lr'],
            'epoch_seconds': time.time() - epoch_start,
        })

        # Checkpoint on validation prediction loss only. No test set is used.
        if avg_val < best_val:
            best_val = avg_val
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience = 0
        else:
            patience += 1

        if USE_EARLY_STOPPING and epoch >= 8 and patience >= EARLY_STOPPING_PATIENCE:
            print(f"    Early stopping at epoch {epoch}")
            break

        if epoch % 10 == 0:
            print(f"    Epoch {epoch}: train={total/max(len(train_loader),1):.4f} "
                  f"val={avg_val:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)

    resources = {
        'peak_gpu_memory_mb': (torch.cuda.max_memory_allocated(device) / 1024**2
                               if torch.cuda.is_available() else 0.0),
        'total_wall_seconds': time.time() - wall_start,
        'epochs_run': len(epoch_log),
        'mean_seconds_per_epoch': float(np.mean([e['epoch_seconds'] for e in epoch_log])),
    }

    tag = f'GINE_{COMBINATION}_seed{seed}'
    torch.save({
        'model_state_dict': model.state_dict(),
        'model': 'StrongGINEBaseline',
        'combination': COMBINATION,
        'seed': seed,
        'input_dim': model.input_dim,
        'hidden_dim': model.hidden_dim,
        'num_layers': NUM_LAYERS,
        'best_val_pred_loss': best_val,
        'use_early_stopping': USE_EARLY_STOPPING,
        'resources': resources,
    }, os.path.join(out_dir, f'{tag}_model.pth'))

    with open(os.path.join(out_dir, f'epoch_log_{tag}.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(epoch_log[0].keys()))
        w.writeheader()
        w.writerows(epoch_log)

    with open(os.path.join(out_dir, f'run_config_{tag}.json'), 'w') as f:
        _json.dump({'model': 'StrongGINEBaseline', 'combination': COMBINATION,
                    'seed': seed, 'hidden_dim': HIDDEN_DIM,
                    'num_layers': NUM_LAYERS, 'dropout': DROPOUT,
                    'epochs_requested': epochs, 'batch_size': BATCH_SIZE,
                    'accumulation_steps': ACCUMULATION_STEPS,
                    'optimizer': 'AdamW lr=1e-3 wd=1e-4',
                    'scheduler': 'CosineAnnealingWarmRestarts T_0=5 T_mult=2',
                    'use_early_stopping': USE_EARLY_STOPPING,
                    'resources': resources}, f, indent=2)

    return model, resources


def test_gine(model, loader, device, seed, split_name, out_dir):
    model.eval()
    preds, targets, ids = [], [], []

    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            pred = model(batch.x, batch.edge_index, batch.edge_attr,
                         batch.batch).squeeze()
            if pred.dim() == 0:
                pred = pred.unsqueeze(0)
            y = batch.y if batch.y.dim() > 0 else batch.y.unsqueeze(0)
            preds.extend(pred.cpu().numpy())
            targets.extend(y.cpu().numpy())
            b_ids = getattr(batch, 'pdb_id', None)
            if b_ids is not None:
                ids.extend(b_ids if isinstance(b_ids, list) else [b_ids])
            else:
                ids.extend([None] * pred.size(0))

    preds = np.array(preds)
    targets = np.array(targets)
    rp = (pearsonr(preds, targets)[0]
          if len(preds) > 1 and preds.std() > 0.01 else 0.0)
    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))

    path = os.path.join(out_dir, f'predictions_{split_name}_GINE_seed{seed}.csv')
    with open(path, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['PDB_ID', 'model', 'seed', 'split',
                    'y_true', 'y_pred', 'absolute_error', 'squared_error'])
        for pid, yt, yp in zip(ids, targets, preds):
            w.writerow([pid, 'GINE', seed, split_name, float(yt), float(yp),
                        abs(float(yt) - float(yp)), (float(yt) - float(yp)) ** 2])

    # Graph embeddings for UMAP, with matching identifiers.
    embs = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            model(batch.x, batch.edge_index, batch.edge_attr, batch.batch)
            embs.append(model.last_graph_embeddings.cpu().numpy())
    prefix = os.path.join(out_dir, f'GINE_{COMBINATION}_seed{seed}_{split_name}')
    np.save(f'{prefix}_embeddings.npy', np.vstack(embs))
    np.save(f'{prefix}_pdb_ids.npy', np.array(ids, dtype=object), allow_pickle=True)
    np.save(f'{prefix}_labels.npy', targets)
    np.save(f'{prefix}_predictions.npy', preds)

    return rp, rmse


# ==================================================================
# MAIN
# ==================================================================

def main():
    print('=' * 66)
    print('STRONG GINE BASELINE  (Reviewer #6 comment H)')
    print('=' * 66)

    from pathlib import Path
    ROOT = Path('/workspace/pdb_project/ImmuDeCaps')
    SYNTH = Path('/workspace/pdb_project/complete_graphs_20260613_105813')

    real_train_csv = ROOT / 'pdb_ids_Affinity' / 'training_set_with_affinity.csv'
    real_val_csv = ROOT / 'pdb_ids_Affinity' / 'validation_set_with_affinity.csv'
    real_data_path = ROOT / 'dataset'
    synthetic_train_dir = SYNTH / 'training_synthetic'
    synthetic_val_dir = SYNTH / 'validation_synthetic'
    core_csv = ROOT / 'pdb_ids_Affinity' / 'core_set_with_affinity.csv'
    holdout_csv = ROOT / 'pdb_ids_Affinity' / 'hold_out_set_with_affinity.csv'

    out_dir = '/workspace/pdb_project/runs_GINE'
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Device:', device)
    print('Seeds :', SEEDS, ' (matched to ImmuDeCaps)')
    print()

    # SAME combined real + synthetic dataset as ImmuDeCaps.
    train_data, val_data = prepare_combined_training_dataset(
        real_train_csv, real_val_csv, real_data_path,
        synthetic_train_dir, synthetic_val_dir, COMBINATION, use_half=False)

    core_data = prepare_real_dataset_combined(
        load_csv(core_csv, use_half=False), real_data_path, COMBINATION)
    holdout_data = prepare_real_dataset_combined(
        load_csv(holdout_csv, use_half=False), real_data_path, COMBINATION)

    train_loader = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_data, batch_size=BATCH_SIZE)
    test_loaders = {
        'core2016': DataLoader(core_data, batch_size=BATCH_SIZE) if core_data else None,
        'holdout2019': DataLoader(holdout_data, batch_size=BATCH_SIZE) if holdout_data else None,
    }

    input_dim = train_data[0].x.size(1)
    edge_dim = train_data[0].edge_attr.size(1)
    print(f'  train={len(train_data)} val={len(val_data)} '
          f'core={len(core_data)} holdout={len(holdout_data)}')
    print(f'  input_dim={input_dim} edge_dim={edge_dim}')
    print()

    rows = []
    for seed in SEEDS:
        print(f"{'-'*22} GINE | seed {seed} {'-'*22}")
        set_global_seed(seed)

        model = StrongGINEBaseline(input_dim=input_dim, edge_dim=edge_dim,
                                   hidden_dim=HIDDEN_DIM, num_layers=NUM_LAYERS)
        n_params = sum(p.numel() for p in model.parameters())
        print(f'  Parameters: {n_params:,}')

        model, resources = train_gine(model, train_loader, val_loader,
                                      device, seed, out_dir)

        row = {'model': 'GINE', 'combination': COMBINATION, 'seed': seed,
               'n_parameters': n_params,
               'peak_gpu_memory_mb': resources['peak_gpu_memory_mb'],
               'mean_seconds_per_epoch': resources['mean_seconds_per_epoch'],
               'epochs_run': resources['epochs_run']}

        for split_name, loader in test_loaders.items():
            if loader is None:
                continue
            rp, rmse = test_gine(model, loader, device, seed, split_name, out_dir)
            row[f'{split_name}_rmse'] = rmse
            row[f'{split_name}_rp'] = rp
            print(f'  {split_name}: RMSE={rmse:.4f}  Rp={rp:.4f}')

        rows.append(row)

    summary = os.path.join(out_dir, 'per_seed_metrics_GINE.csv')
    with open(summary, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print()
    print('=' * 66)
    print('GINE BASELINE SUMMARY (mean +/- SD over seeds)')
    print('=' * 66)
    for key in [k for k in rows[0] if k.endswith(('_rmse', '_rp'))]:
        v = np.array([r[key] for r in rows])
        sd = v.std(ddof=1) if len(v) > 1 else 0.0
        print(f'  {key:22s} {v.mean():.4f} +/- {sd:.4f}')

    if SKIP_LOG:
        pd.DataFrame(SKIP_LOG).to_csv(
            os.path.join(out_dir, 'malformed_edge_log_GINE.csv'), index=False)
        print(f'\n  {len(SKIP_LOG)} graph loads had malformed edges (logged)')

    print('\nOutputs:', out_dir)


if __name__ == '__main__':
    main()
