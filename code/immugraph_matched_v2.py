# -*- coding: utf-8 -*-
"""
Matched MPNN baseline for the ImmuDeCaps paper.

ONE file produces BOTH baselines, selected by a single flag:

    USE_SYNTHETIC_TRAIN = False   ->  ImmuGraph      (real training graphs)
    USE_SYNTHETIC_TRAIN = True    ->  SynImmuGraph   (real + synthetic)

Nothing else differs between the two runs. That is deliberate: it is the only
way to attribute a difference to the synthetic data rather than to anything
else, and it is what Reviewer #5 comment 4.2 and 4.3 ask for.

WHAT CHANGED RELATIVE TO THE JUNE SCRIPTS
-----------------------------------------
1. Node features are the SAME 17 used by ImmuDeCaps, via the identical
   create_enhanced_features(). The June baselines used 4 features, and the
   synthetic loader additionally truncated to node_features[:, :4]. That is
   why every baseline checkpoint recorded input_dim=4 against the capsule's 17,
   and why the published comparison measured feature engineering rather than
   architecture.
2. Normalisation is fast_normalize(), identical to the capsule file
   (unbiased=False, clamp to +/- 3). The June baselines clamped to +/- 10.
3. Optimiser and schedule match the capsule exactly: AdamW, lr 1e-3,
   weight decay 1e-4, CosineAnnealingWarmRestarts(T_0=5, T_mult=2).
   The June baselines used Adam at lr 0.01 with no schedule.
4. Stopping rule matches the capsule exactly: 150 epoch budget, patience 8,
   8-epoch grace. The June ImmuGraph run used patience 20 and reached epoch 185.
5. Validation is REAL GRAPHS ONLY, so checkpoint selection is never made on
   synthetic data. The June runs merged synthetic graphs into validation.
6. Three matched seeds, 42 / 123 / 2024, the same as the capsule sweep, so the
   paired comparison in comment 4.1 is valid.
7. Per-complex targets and predictions are written to CSV for Core and Holdout.
   Comment 1.4 asks for these and no June run saved them.
8. input_dim and the full run configuration are READ FROM THE MODEL and stored
   in every checkpoint, so a checkpoint can never again disagree with its run.

NOTE ON PROVENANCE
------------------
Neither immugraph.py nor ColabPro/py_files/ImmuGraph.py contains the patience
logic that appears in ImmuGraph_20260614_232257.log, so the baseline of record
is not reproducible from any surviving file. This run supersedes it.
"""

import os
import json
import pickle
import random
import argparse
import time
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import MessagePassing, global_mean_pool
from torch_geometric.utils import add_self_loops, to_undirected

warnings.filterwarnings('ignore')

# ==================================================================
# CONFIGURATION
# ==================================================================

USE_SYNTHETIC_TRAIN = False      # False -> ImmuGraph, True -> SynImmuGraph

ROOT = "/workspace/pdb_project/ImmuDeCaps"
SYNTH = "/workspace/pdb_project/complete_graphs_20260613_105813"

COMBINATIONS = ['PLI']
SEEDS = [42, 123, 2024]

EPOCHS = 150
PATIENCE = 8
GRACE_EPOCHS = 8
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
OPTIMIZER = 'adamw'        # 'adamw' or 'adam'
USE_SCHEDULER = True       # CosineAnnealingWarmRestarts
RUN_TAG = ''               # namespaces the output files
NUM_WORKERS = 8            # DataLoader collation workers
STANDARDISE_Y = False
Y_MU, Y_SD = 0.0, 1.0
HIDDEN_DIM = 64
NUM_LAYERS = 2

# Validation never contains synthetic graphs. Set True only to reproduce the
# earlier contaminated behaviour for comparison.
MERGE_SYNTHETIC_VAL = False

atom_property_dict = {
    'H': {'atomic_num': 1, 'mass': 1.008, 'electronegativity': 2.20, 'vdw_radius': 1.20},
    'C': {'atomic_num': 6, 'mass': 12.011, 'electronegativity': 2.55, 'vdw_radius': 1.70},
    'N': {'atomic_num': 7, 'mass': 14.007, 'electronegativity': 3.04, 'vdw_radius': 1.55},
    'O': {'atomic_num': 8, 'mass': 15.999, 'electronegativity': 3.44, 'vdw_radius': 1.52},
    'P': {'atomic_num': 15, 'mass': 30.974, 'electronegativity': 2.19, 'vdw_radius': 1.80},
    'S': {'atomic_num': 16, 'mass': 32.065, 'electronegativity': 2.58, 'vdw_radius': 1.80},
    'F': {'atomic_num': 9, 'mass': 18.998, 'electronegativity': 3.98, 'vdw_radius': 1.47},
    'Cl': {'atomic_num': 17, 'mass': 35.453, 'electronegativity': 3.16, 'vdw_radius': 1.75},
    'Br': {'atomic_num': 35, 'mass': 79.904, 'electronegativity': 2.96, 'vdw_radius': 1.85},
    'I': {'atomic_num': 53, 'mass': 126.904, 'electronegativity': 2.66, 'vdw_radius': 1.98},
    'CA': {'atomic_num': 6, 'mass': 12.011, 'electronegativity': 2.55, 'vdw_radius': 1.70},
    'CZ': {'atomic_num': 6, 'mass': 12.011, 'electronegativity': 2.55, 'vdw_radius': 1.70},
    'OG': {'atomic_num': 8, 'mass': 15.999, 'electronegativity': 3.44, 'vdw_radius': 1.52},
    'ZN': {'atomic_num': 30, 'mass': 65.38, 'electronegativity': 1.65, 'vdw_radius': 1.39},
    'MG': {'atomic_num': 12, 'mass': 24.305, 'electronegativity': 1.31, 'vdw_radius': 1.73},
    'FE': {'atomic_num': 26, 'mass': 55.845, 'electronegativity': 1.83, 'vdw_radius': 1.72},
    'MN': {'atomic_num': 25, 'mass': 54.938, 'electronegativity': 1.55, 'vdw_radius': 1.73},
    'CU': {'atomic_num': 29, 'mass': 63.546, 'electronegativity': 1.90, 'vdw_radius': 1.40},
}


# ==================================================================
# FEATURES, identical to ImmuDeCaps
# ==================================================================

def fast_normalize(features):
    """Byte-for-byte the capsule file's normalisation."""
    if features.size(0) <= 1:
        return torch.zeros_like(features)
    mean = features.mean(dim=0, keepdim=True)
    std = features.std(dim=0, keepdim=True, unbiased=False)
    std = torch.clamp(std, min=1e-6)
    return torch.clamp((features - mean) / std, min=-3, max=3)


def create_enhanced_features(node, atom_property_dict, graph_type='P'):
    """Copied verbatim from the capsule implementation. 17 dimensions."""
    atom_type = node['attype']
    prop = atom_property_dict.get(
        atom_type,
        {'atomic_num': 6, 'mass': 12.011, 'electronegativity': 2.55, 'vdw_radius': 1.70})

    if 'pl' in node:
        is_protein = node['pl'] == 'P'
        is_ligand = node['pl'] == 'L'
        is_interaction = graph_type == 'I'
    else:
        is_protein = graph_type == 'P'
        is_ligand = graph_type == 'L'
        is_interaction = graph_type == 'I'

    return [
        prop['atomic_num'] / 30.0, prop['mass'] / 100.0,
        prop['electronegativity'] / 4.0, prop['vdw_radius'] / 2.0,
        prop['atomic_num'] ** 0.5 / 5.5, prop['mass'] / prop['atomic_num'],
        1.0 / prop['electronegativity'], prop['vdw_radius'] ** 2,
        1.0 if prop['atomic_num'] in [6] else 0.0,
        1.0 if prop['atomic_num'] in [7] else 0.0,
        1.0 if prop['atomic_num'] in [8] else 0.0,
        1.0 if prop['atomic_num'] in [16] else 0.0,
        1.0 if prop['atomic_num'] > 10 else 0.0,
        1.0 if prop['electronegativity'] > 3.0 else 0.0,
        1.0 if is_protein else 0.0, 1.0 if is_ligand else 0.0,
        1.0 if is_interaction else 0.0,
    ]


# ==================================================================
# DATA
# ==================================================================

def load_csv(csv_path):
    df = pd.read_csv(csv_path, dtype={'PDB_ID': str})
    df = df[df['Affinity_pK'] != 0]
    return df


def load_single_graph(pdb_id, base_path, graph_type):
    suffix = {'P': 'protein', 'L': 'ligand', 'I': 'interaction'}.get(graph_type)
    if suffix is None:
        return None
    json_path = os.path.join(base_path, pdb_id, f'{pdb_id}_{suffix}_graph.json')

    try:
        with open(json_path, 'r') as fh:
            graph = json.load(fh)
    except (FileNotFoundError, json.JSONDecodeError):
        return None

    if not graph.get('nodes'):
        return None

    node_features = torch.tensor(
        [create_enhanced_features(n, atom_property_dict, graph_type)
         for n in graph['nodes']], dtype=torch.float)

    if torch.isnan(node_features).any() or torch.isinf(node_features).any():
        return None

    edge_index = [[e['id1'], e['id2']] for e in graph.get('edges', [])
                  if e.get('id1') is not None and e.get('id2') is not None]

    if not edge_index:
        n = node_features.size(0)
        edge_index = torch.arange(n).unsqueeze(0).repeat(2, 1)
    else:
        edge_index = torch.tensor(edge_index, dtype=torch.long).t().contiguous()
        edge_index = to_undirected(edge_index)

    return {'node_features': node_features,
            'edge_index': edge_index,
            'num_nodes': node_features.size(0)}


def load_combined_graph(pdb_id, base_path, combination):
    loaded = [load_single_graph(pdb_id, base_path, g)
              for g in ('P', 'L', 'I') if g in combination]

    feats, edges, offset = [], [], 0
    for g in loaded:
        if g is None:
            continue
        feats.append(g['node_features'])
        edges.append(g['edge_index'] + offset)
        offset += g['num_nodes']

    if not feats:
        return None

    x = torch.cat(feats, dim=0)
    ei = torch.cat(edges, dim=1) if edges else torch.empty((2, 0), dtype=torch.long)

    if torch.isnan(x).any() or torch.isinf(x).any():
        return None

    x = fast_normalize(x)
    ei, _ = add_self_loops(ei, num_nodes=x.size(0))
    return Data(x=x, edge_index=ei)


def prepare_real_dataset(df, base_path, combination, label):
    data_list, failed = [], 0
    for _, row in df.iterrows():
        pdb_id, affinity = str(row['PDB_ID']), row['Affinity_pK']
        if np.isnan(affinity) or np.isinf(affinity):
            failed += 1
            continue
        data = load_combined_graph(pdb_id, base_path, combination)
        if data is None:
            failed += 1
            continue
        data.y = torch.tensor([affinity], dtype=torch.float)
        data.pdb_id = pdb_id            # carried for per-complex predictions
        data.is_synthetic = False
        data_list.append(data)
    print(f"  {label} {combination}: {len(data_list)} real graphs, {failed} failed")
    return data_list


def prepare_synthetic_dataset(synthetic_dir, combination, label):
    """
    Loads the FULL synthetic feature vector. The June baseline truncated with
    node_features[:, :4], which is one half of the input-dimension mismatch.
    """
    data_list, failed = [], 0
    if not os.path.isdir(synthetic_dir):
        print(f"  synthetic directory not found: {synthetic_dir}")
        return []

    for pdb_dir in sorted(os.listdir(synthetic_dir)):
        d = os.path.join(synthetic_dir, pdb_dir)
        if not os.path.isdir(d):
            continue
        gf = os.path.join(d, f'{pdb_dir}_{combination}.pkl')
        af = os.path.join(d, f'{pdb_dir}_affinity.pkl')
        if not (os.path.exists(gf) and os.path.exists(af)):
            failed += 1
            continue
        try:
            with open(gf, 'rb') as fh:
                gd = pickle.load(fh)
            with open(af, 'rb') as fh:
                ad = pickle.load(fh)

            affinity = ad.get('affinity')
            if affinity is None or np.isnan(affinity) or np.isinf(affinity):
                failed += 1
                continue

            x = torch.tensor(gd['node_features'], dtype=torch.float)
            ei = torch.tensor(gd['edge_index'], dtype=torch.long)
            if ei.size(0) != 2:
                ei = ei.t()

            if torch.isnan(x).any() or torch.isinf(x).any():
                failed += 1
                continue

            if ei.size(1) > 0:
                ok = (ei[0] < x.size(0)) & (ei[1] < x.size(0))
                ei = ei[:, ok]
            if ei.size(1) == 0:
                ei = torch.arange(x.size(0)).unsqueeze(0).repeat(2, 1)

            x = fast_normalize(x)
            ei, _ = add_self_loops(ei, num_nodes=x.size(0))

            data = Data(x=x, edge_index=ei)
            data.y = torch.tensor([affinity], dtype=torch.float)
            data.pdb_id = f"SYN_{pdb_dir}"
            data.is_synthetic = True
            data_list.append(data)
        except Exception:
            failed += 1
            continue

    print(f"  {label} {combination}: {len(data_list)} synthetic graphs, {failed} failed")
    return data_list


# ==================================================================
# MODEL
# ==================================================================

class SimpleMPNN(MessagePassing):
    def __init__(self, in_channels, out_channels):
        super().__init__(aggr='mean')
        self.mlp = nn.Sequential(
            nn.Linear(in_channels * 2, out_channels),
            nn.ReLU(),
            nn.Linear(out_channels, out_channels))

    def forward(self, x, edge_index):
        return self.propagate(edge_index, x=x)

    def message(self, x_i, x_j):
        return self.mlp(torch.cat([x_i, x_j], dim=1))


class MatchedBaseline(nn.Module):
    """
    2-layer MPNN with mean aggregation. At input_dim=17 this carries 28,097
    trainable parameters against the capsule's 23,937, so the comparison is
    capacity-fair and if anything favours the baseline.
    """

    def __init__(self, input_dim=17, hidden_dim=64, num_layers=2):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.mpnn_layers = nn.ModuleList(
            [SimpleMPNN(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.predictor = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 1))
        self.last_graph_embeddings = None

    def forward(self, x, edge_index, batch):
        x = F.relu(self.input_proj(x))
        for mpnn in self.mpnn_layers:
            x = F.relu(mpnn(x, edge_index))
        x = global_mean_pool(x, batch)
        self.last_graph_embeddings = x.detach()
        return self.predictor(x)


# ==================================================================
# TRAIN AND TEST
# ==================================================================

def cached_split(cache_dir, key, builder):
    """
    Build a split once and reuse it.

    Graph preparation parses roughly 42,000 JSON files for the full dataset and
    dominates wall-clock time. Without a cache that work is repeated for
    ImmuGraph, for SynImmuGraph, and again after any crash or pod restart.

    The cache key includes the preflight limit, so a 200-complex preflight
    cache can never be mistaken for the full dataset.
    """
    if not cache_dir:
        return builder()

    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{key}.pt")

    if os.path.exists(path):
        try:
            try:
                data = torch.load(path, weights_only=False)
            except TypeError:          # torch < 2.6 has no weights_only kwarg
                data = torch.load(path)
            print(f"  cache hit: {key}, {len(data)} graphs")
            return data
        except Exception as exc:
            print(f"  cache unreadable for {key} ({exc}), rebuilding")

    data = builder()
    try:
        torch.save(data, path)
        print(f"  cached: {key} -> {path}")
    except Exception as exc:
        print(f"  could not write cache for {key}: {exc}")
    return data


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(model, train_loader, val_loader, device, seed, model_name,
          combination, save_dir):
    """Optimiser, schedule and stopping rule identical to the capsule runs."""
    model = model.to(device)
    if OPTIMIZER == 'adam':
        optimizer = torch.optim.Adam(model.parameters(), lr=LR)
        opt_desc = f'Adam lr={LR}'
    else:
        optimizer = torch.optim.AdamW(model.parameters(), lr=LR,
                                      weight_decay=WEIGHT_DECAY)
        opt_desc = f'AdamW lr={LR} weight_decay={WEIGHT_DECAY}'
    criterion = nn.MSELoss()
    if USE_SCHEDULER:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=5, T_mult=2, eta_min=1e-6)
        sched_desc = 'CosineAnnealingWarmRestarts T_0=5 T_mult=2 eta_min=1e-6'
    else:
        scheduler = None
        sched_desc = 'none'

    os.makedirs(save_dir, exist_ok=True)
    # Tag and pid are in the stamp because a per-second timestamp collides
    # when concurrent jobs start in the same second, and the losing run's
    # checkpoint is then silently overwritten by the winner.
    stamp = (f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
             f"_{RUN_TAG or 'untagged'}_p{os.getpid()}")
    ckpt_path = os.path.join(
        save_dir, f"best_{model_name}_{combination}_seed{seed}_{stamp}.pth")

    best_val, best_state, best_epoch = float('inf'), None, -1
    patience_counter, epochs_run = 0, 0
    _t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        total, nb = 0.0, 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.batch).squeeze()
            tgt = (batch.y - Y_MU) / Y_SD if STANDARDISE_Y else batch.y
            loss = criterion(pred, tgt)
            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total += loss.item()
            nb += 1

        model.eval()
        vtotal, vnb = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                pred = model(batch.x, batch.edge_index, batch.batch).squeeze()
                p_pk = pred * Y_SD + Y_MU if STANDARDISE_Y else pred
                loss = criterion(p_pk, batch.y)
                if torch.isnan(loss):
                    continue
                vtotal += loss.item()
                vnb += 1

        avg_val = vtotal / max(vnb, 1)
        avg_train = total / max(nb, 1)
        if scheduler is not None:
            scheduler.step()
        epochs_run = epoch + 1

        if avg_val < best_val and not np.isnan(avg_val):
            best_val, best_epoch = avg_val, epoch
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1

        if epoch % 5 == 0:
            print(f"    Epoch {epoch}: Train Loss={avg_train:.4f}, "
                  f"Val Loss={avg_val:.4f}  "
                  f"({(time.time()-_t0)/max(epochs_run,1):.1f}s/ep)")

        if epoch >= GRACE_EPOCHS and patience_counter >= PATIENCE:
            print(f"    Early stopping at epoch {epoch}. "
                  f"Best epoch={best_epoch}, Best Val Loss={best_val:.4f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"    Loaded best model from epoch {best_epoch} "
              f"(Val Loss={best_val:.4f})")

    torch.save({
        'model_state_dict': model.state_dict(),
        'model_name': model_name,
        'combination': combination,
        'seed': seed,
        # read from the model, never hard-coded
        'input_dim': model.input_proj.in_features,
        'hidden_dim': model.input_proj.out_features,
        'num_layers': len(model.mpnn_layers),
        'trainable_parameters': sum(p.numel() for p in model.parameters()
                                    if p.requires_grad),
        'best_val_loss': float(best_val),
        'best_epoch': best_epoch,
        'max_epochs_configured': EPOCHS,
        'epochs_run': epochs_run,
        'early_stopping': True,
        'patience': PATIENCE,
        'grace_epochs': GRACE_EPOCHS,
        'optimizer': opt_desc,
        'scheduler': sched_desc,
        'batch_size': BATCH_SIZE,
        'training_graphs': 'real + synthetic' if USE_SYNTHETIC_TRAIN else 'real only',
        'validation_graphs': 'real + synthetic' if MERGE_SYNTHETIC_VAL else 'real only',
        'node_features': 'create_enhanced_features, 17 dims, identical to ImmuDeCaps',
        'normalisation': 'fast_normalize, unbiased=False, clamp +/- 3',
        'standardise_y': STANDARDISE_Y, 'y_mu': Y_MU, 'y_sd': Y_SD,
    }, ckpt_path)
    print(f"    Checkpoint: {ckpt_path}")

    return model, ckpt_path, best_val, best_epoch, epochs_run


def evaluate(model, loader, device):
    """Returns per-complex predictions as well as the aggregate metrics."""
    model.eval()
    preds, targets, ids = [], [], []
    with torch.no_grad():
        for batch in loader:
            batch_ids = batch.pdb_id
            batch = batch.to(device)
            p = model(batch.x, batch.edge_index, batch.batch).squeeze()
            if p.dim() == 0:
                p = p.unsqueeze(0)
            if STANDARDISE_Y:
                p = p * Y_SD + Y_MU
            y = batch.y
            if y.dim() == 0:
                y = y.unsqueeze(0)
            preds.extend(p.cpu().numpy().tolist())
            targets.extend(y.cpu().numpy().tolist())
            ids.extend(batch_ids if isinstance(batch_ids, list) else [batch_ids])

    preds = np.asarray(preds, dtype=float)
    targets = np.asarray(targets, dtype=float)

    if len(preds) > 1 and preds.std() > 1e-8 and targets.std() > 1e-8:
        rp = float(pearsonr(preds, targets)[0])
    else:
        rp = float('nan')

    rmse = float(np.sqrt(np.mean((preds - targets) ** 2)))
    mae = float(np.mean(np.abs(preds - targets)))

    # Consistency check the paper needs: RMSE can never be below MAE.
    if not np.isnan(rmse) and rmse + 1e-9 < mae:
        print(f"    WARNING: RMSE {rmse:.4f} below MAE {mae:.4f}. Impossible; "
              f"check the aggregation.")

    per_complex = pd.DataFrame({'pdb_id': ids[:len(preds)],
                                'target_pK': targets,
                                'predicted_pK': preds})
    return per_complex, rp, rmse, mae


# ==================================================================
# MAIN
# ==================================================================

def main():
    global USE_SYNTHETIC_TRAIN, EPOCHS, SEEDS, LR, PATIENCE
    global OPTIMIZER, USE_SCHEDULER, RUN_TAG, NUM_WORKERS, BATCH_SIZE
    global COMBINATIONS
    global STANDARDISE_Y, Y_MU, Y_SD

    ap = argparse.ArgumentParser()
    ap.add_argument('--synthetic', action='store_true',
                    help='train on real + synthetic (SynImmuGraph). '
                         'Omit for real only (ImmuGraph).')
    ap.add_argument('--limit', type=int, default=0,
                    help='PREFLIGHT ONLY. Use at most N complexes per split. '
                         'Results from a limited run are meaningless; it '
                         'exists to prove the paths, the feature width and '
                         'the parameter count in about two minutes.')
    ap.add_argument('--epochs', type=int, default=0,
                    help='PREFLIGHT ONLY. Override the 150-epoch budget.')
    ap.add_argument('--seeds', type=str, default='',
                    help='Comma-separated seed list, e.g. 42 for Gate 1. '
                         'Default is 42,123,2024.')
    ap.add_argument('--lr', type=float, default=0.0,
                    help='learning rate override, e.g. 0.01')
    ap.add_argument('--optimizer', type=str, default='',
                    choices=['', 'adam', 'adamw'],
                    help='adam (no weight decay) or adamw')
    ap.add_argument('--patience', type=int, default=0,
                    help='early-stopping patience override, e.g. 20')
    ap.add_argument('--no-scheduler', action='store_true',
                    help='disable cosine warm restarts')
    ap.add_argument('--tag', type=str, default='',
                    help='namespace for the output files, e.g. cfgB. Keeps '
                         'concurrent configurations from overwriting each '
                         'other.')
    ap.add_argument('--standardise-y', action='store_true')
    ap.add_argument('--combinations', type=str, default='PLI',
                    help='comma separated graph configurations to run, from '
                         'P,L,I,PL,PI,LI,PLI. Each is trained separately and '
                         'written to its own cache key and checkpoint.')
    ap.add_argument('--workers', type=int, default=NUM_WORKERS,
                    help='DataLoader workers. 0 reproduces the old '
                         'single-process collation.')
    ap.add_argument('--batch', type=int, default=BATCH_SIZE)
    ap.add_argument('--cache', type=str, default='',
                    help='Directory for the prepared-graph cache, e.g. '
                         '/workspace/pdb_project/graph_cache. Strongly '
                         'recommended: graph preparation parses tens of '
                         'thousands of JSON files and is otherwise repeated '
                         'for every script and every restart.')
    args, _ = ap.parse_known_args()
    if args.synthetic:
        USE_SYNTHETIC_TRAIN = True

    NUM_WORKERS = args.workers
    STANDARDISE_Y = args.standardise_y
    BATCH_SIZE = args.batch
    if args.epochs:
        EPOCHS = args.epochs
    if args.lr:
        LR = args.lr
    if args.patience:
        PATIENCE = args.patience
    if args.optimizer:
        OPTIMIZER = args.optimizer
    if args.no_scheduler:
        USE_SCHEDULER = False
    valid = {'P', 'L', 'I', 'PL', 'PI', 'LI', 'PLI'}
    COMBINATIONS = [c.strip().upper()
                    for c in args.combinations.split(',') if c.strip()]
    bad = [c for c in COMBINATIONS if c not in valid]
    if bad:
        raise SystemExit(f"unknown configuration(s) {bad}; "
                         f"choose from {sorted(valid)}")

    if args.tag:
        RUN_TAG = args.tag
    if args.seeds:
        SEEDS = [int(s) for s in args.seeds.split(',') if s.strip()]

    if args.limit or args.epochs:
        print("*" * 72)
        print("PREFLIGHT MODE. Numbers from this run are NOT results.")
        print(f"  limit={args.limit or 'none'}  epochs={EPOCHS}  seeds={SEEDS}")
        print("*" * 72)
        print()

    model_name = 'SynImmuGraph' if USE_SYNTHETIC_TRAIN else 'ImmuGraph'
    out_prefix = model_name.lower() + (f'_{RUN_TAG}' if RUN_TAG else '')

    print("=" * 72)
    print(f"MATCHED MPNN BASELINE: {model_name}")
    print("=" * 72)
    print(f"  training graphs   : "
          f"{'real + synthetic' if USE_SYNTHETIC_TRAIN else 'real only'}")
    print(f"  validation graphs : "
          f"{'real + synthetic' if MERGE_SYNTHETIC_VAL else 'REAL ONLY'}")
    print(f"  node features     : 17, identical to ImmuDeCaps")
    print(f"  optimiser         : {OPTIMIZER} lr={LR}"
          f"{' wd=' + str(WEIGHT_DECAY) if OPTIMIZER == 'adamw' else ''}, "
          f"scheduler={'cosine warm restarts' if USE_SCHEDULER else 'none'}")
    if RUN_TAG:
        print(f"  run tag           : {RUN_TAG}")
    print(f"  epochs            : {EPOCHS} budget, patience {PATIENCE}, "
          f"grace {GRACE_EPOCHS}")
    print(f"  seeds             : {SEEDS}")
    print(f"  batch {BATCH_SIZE}, dataloader workers {NUM_WORKERS}")
    print()

    aff = os.path.join(ROOT, "pdb_ids_Affinity")
    paths = {
        'train_csv': os.path.join(aff, "training_set_with_affinity.csv"),
        'val_csv': os.path.join(aff, "validation_set_with_affinity.csv"),
        'core_csv': os.path.join(aff, "core_set_with_affinity.csv"),
        'holdout_csv': os.path.join(aff, "hold_out_set_with_affinity.csv"),
        'real_data_path': os.path.join(ROOT, "dataset"),
    }
    if USE_SYNTHETIC_TRAIN or MERGE_SYNTHETIC_VAL:
        paths['synthetic_train_dir'] = os.path.join(SYNTH, "training_synthetic")
        paths['synthetic_val_dir'] = os.path.join(SYNTH, "validation_synthetic")

    for name, path in paths.items():
        if not os.path.exists(path):
            raise FileNotFoundError(f"{name} not found: {path}")
        print(f"{name} found: {path}")
    print()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    all_rows, all_runs = [], []

    for combination in COMBINATIONS:
        print(f"\n{'=' * 20} {model_name} {combination} {'=' * 20}")

        train_df = load_csv(paths['train_csv'])
        val_df = load_csv(paths['val_csv'])
        core_df = load_csv(paths['core_csv'])
        holdout_df = load_csv(paths['holdout_csv'])
        print(f"CSV rows  Train: {len(train_df)}, Val: {len(val_df)}, "
              f"Core: {len(core_df)}, Holdout: {len(holdout_df)}")

        if args.limit:
            train_df = train_df.head(args.limit)
            val_df = val_df.head(max(8, args.limit // 10))
            core_df = core_df.head(max(8, args.limit // 10))
            holdout_df = holdout_df.head(max(8, args.limit // 10))
            print(f"PREFLIGHT limit applied: Train {len(train_df)}, "
                  f"Val {len(val_df)}, Core {len(core_df)}, "
                  f"Holdout {len(holdout_df)}")

        tag = f"_limit{args.limit}" if args.limit else ""

        train_data = cached_split(
            args.cache, f"{combination}_train_real{tag}",
            lambda: prepare_real_dataset(train_df, paths['real_data_path'],
                                         combination, 'train'))
        if USE_SYNTHETIC_TRAIN:
            train_data = list(train_data)
            train_data.extend(cached_split(
                args.cache, f"{combination}_train_synthetic{tag}",
                lambda: prepare_synthetic_dataset(
                    paths['synthetic_train_dir'], combination, 'train')))

        val_data = cached_split(
            args.cache, f"{combination}_val_real{tag}",
            lambda: prepare_real_dataset(val_df, paths['real_data_path'],
                                         combination, 'val'))
        if MERGE_SYNTHETIC_VAL:
            val_data = list(val_data)
            val_data.extend(cached_split(
                args.cache, f"{combination}_val_synthetic{tag}",
                lambda: prepare_synthetic_dataset(
                    paths['synthetic_val_dir'], combination, 'val')))

        core_data = cached_split(
            args.cache, f"{combination}_core_real{tag}",
            lambda: prepare_real_dataset(core_df, paths['real_data_path'],
                                         combination, 'core'))
        holdout_data = cached_split(
            args.cache, f"{combination}_holdout_real{tag}",
            lambda: prepare_real_dataset(holdout_df, paths['real_data_path'],
                                         combination, 'holdout'))

        print(f"  Train: {len(train_data)} total")
        print(f"  Val:   {len(val_data)} total "
              f"({'real + synthetic' if MERGE_SYNTHETIC_VAL else 'REAL ONLY'})")
        print(f"  Core:  {len(core_data)}   Holdout: {len(holdout_data)}")

        if not train_data or not val_data:
            print("  insufficient data, skipping")
            continue

        input_dim = train_data[0].x.size(1)
        print(f"  input_dim: {input_dim}")

        if STANDARDISE_Y:
            _y = torch.cat([d.y.view(-1) for d in train_data]).float()
            Y_MU, Y_SD = float(_y.mean()), float(_y.std())
            if Y_SD < 1e-6:
                Y_SD = 1.0
            print(f"  target standardisation ON, TRAINING data only: "
                  f"mu={Y_MU:.4f} sd={Y_SD:.4f}; metrics stay in pK units")

        for seed in SEEDS:
            print(f"\n--- {model_name} | {combination} | seed={seed} ---")
            set_seed(seed)
            if device.type == 'cuda':
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats(device)

            dl = dict(num_workers=NUM_WORKERS,
                      persistent_workers=NUM_WORKERS > 0,
                      pin_memory=True)
            train_loader = DataLoader(train_data, batch_size=BATCH_SIZE,
                                      shuffle=True, **dl)
            val_loader = DataLoader(val_data, batch_size=BATCH_SIZE, **dl)
            core_loader = DataLoader(core_data, batch_size=BATCH_SIZE, **dl)
            holdout_loader = DataLoader(holdout_data, batch_size=BATCH_SIZE,
                                        **dl)

            model = MatchedBaseline(input_dim=input_dim,
                                    hidden_dim=HIDDEN_DIM,
                                    num_layers=NUM_LAYERS)
            n_params = sum(p.numel() for p in model.parameters()
                           if p.requires_grad)
            print(f"    trainable parameters: {n_params:,}")

            model, ckpt, best_val, best_epoch, epochs_run = train(
                model, train_loader, val_loader, device, seed, model_name,
                combination, save_dir=f"saved_models/{model_name}")

            core_pc, core_rp, core_rmse, core_mae = evaluate(
                model, core_loader, device)
            hold_pc, hold_rp, hold_rmse, hold_mae = evaluate(
                model, holdout_loader, device)

            print(f"    Core    Rp={core_rp:.3f} RMSE={core_rmse:.3f} "
                  f"MAE={core_mae:.3f}  (n={len(core_pc)})")
            print(f"    Holdout Rp={hold_rp:.3f} RMSE={hold_rmse:.3f} "
                  f"MAE={hold_mae:.3f}  (n={len(hold_pc)})")

            core_pc.to_csv(
                f"{out_prefix}_{combination}_seed{seed}_core_predictions.csv",
                index=False)
            hold_pc.to_csv(
                f"{out_prefix}_{combination}_seed{seed}_holdout_predictions.csv",
                index=False)

            peak = (torch.cuda.max_memory_allocated(device) / (1024 ** 2)
                    if device.type == 'cuda' else 0.0)

            all_rows.append({
                'model': model_name,
                'combination': combination,
                'seed': seed,
                'core_rp': core_rp, 'core_rmse': core_rmse, 'core_mae': core_mae,
                'core_n': len(core_pc),
                'holdout_rp': hold_rp, 'holdout_rmse': hold_rmse,
                'holdout_mae': hold_mae, 'holdout_n': len(hold_pc),
                'trainable_parameters': n_params,
                'input_dim': input_dim,
                'train_graphs': len(train_data),
                'val_graphs': len(val_data),
                'best_val_loss': float(best_val),
                'best_epoch': best_epoch,
                'epochs_run': epochs_run,
                'max_epochs_configured': EPOCHS,
                'patience': PATIENCE,
                'training_graphs': ('real + synthetic' if USE_SYNTHETIC_TRAIN
                                    else 'real only'),
                'validation_graphs': ('real + synthetic' if MERGE_SYNTHETIC_VAL
                                      else 'real only'),
                'peak_gpu_memory_mb': peak,
                'best_model_path': ckpt,
            })
            all_runs.append(ckpt)

            del model
            if device.type == 'cuda':
                torch.cuda.empty_cache()

    if not all_rows:
        print("\nNo runs completed.")
        return

    df = pd.DataFrame(all_rows)
    df.to_csv(f"{out_prefix}_matched_results.csv", index=False)

    summary = df.groupby(['model', 'combination']).agg(
        core_rp_mean=('core_rp', 'mean'), core_rp_sd=('core_rp', 'std'),
        core_rmse_mean=('core_rmse', 'mean'), core_rmse_sd=('core_rmse', 'std'),
        core_mae_mean=('core_mae', 'mean'),
        holdout_rp_mean=('holdout_rp', 'mean'), holdout_rp_sd=('holdout_rp', 'std'),
        holdout_rmse_mean=('holdout_rmse', 'mean'),
        holdout_rmse_sd=('holdout_rmse', 'std'),
        holdout_mae_mean=('holdout_mae', 'mean'),
        epochs_run_mean=('epochs_run', 'mean'),
        trainable_parameters=('trainable_parameters', 'mean'),
    ).reset_index()
    summary.to_csv(f"{out_prefix}_matched_summary.csv", index=False)

    print(f"\nSaved: {out_prefix}_matched_results.csv")
    print(f"Saved: {out_prefix}_matched_summary.csv")
    print(summary.to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
