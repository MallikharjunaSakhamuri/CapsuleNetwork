# -*- coding: utf-8 -*-
"""
ImmuDeCaps / ImmuDeCaps-CR, with capacity and training length as the levers.

WHY THIS EXISTS
---------------
The reported capsule model carries 23,937 trainable parameters. The literature
comparators in Table 4 (GIGN, EHIGN, PLA-MGRA) run to 10^5 and 10^6. The real
three-seed runs sit at Core RMSE 1.521, against PLA-MGRA at 1.121. Capacity and
training length are the clearest fixable reasons for that gap, and neither has
ever been swept.

WHAT IS FIXED RELATIVE TO THE JUNE SCRIPTS
------------------------------------------
1. Capsule routing is vectorised. The original looped over the batch in Python
   for every routing iteration, which made large batches and long runs
   impractical. The scatter form is mathematically identical and much faster,
   so a capacity sweep is affordable.
2. Curvature is augmented Forman-Ricci, kappa = 4 - d_i - d_j + 3 t_ij,
   precomputed once per graph and cached, with a bounded cosine margin loss.
   The June term was mean((d^2 - s)^2) with s ~ 0, an embedding-collapse
   penalty, and it allocated a dense batch-sized adjacency.
3. Gamma is interpretable. A [scale check] line reports what fraction of the
   objective the regulariser carries. The June grid of 0.001 to 0.05 carried
   0.005% to 0.25% and could not steer training.
4. Validation is real graphs only.
5. Per-complex predictions written for Core and Holdout.
6. Everything that defines a run is stored in the checkpoint.

RUNS WITHOUT SYNTHETIC DATA by default, so capacity can be tested immediately.

Usage
-----
    python immudecaps_capacity_v2.py --hidden 256 --layers 4 --capsule-dim 128 \
        --seeds 42 --tag h256 --cache /workspace/pdb_project/graph_cache_caps

    add --synthetic   to include synthetic training graphs
    add --gamma 2.0   to enable curvature (ImmuDeCaps-CR)
    add --limit 200 --epochs 3   for a two-minute preflight
"""

import os
import gc
import json
import time
import pickle
import random
import argparse
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.stats import pearsonr
from scipy.sparse import coo_matrix
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, GINEConv, global_mean_pool, global_max_pool
from torch_geometric.utils import add_self_loops, to_undirected

warnings.filterwarnings('ignore')

ROOT = "/workspace/pdb_project/ImmuDeCaps"
SYNTH = "/workspace/pdb_project/complete_graphs_20260613_105813"

COMBINATION = 'PLI'
SEEDS = [42, 123, 2024]

EPOCHS = 300
PATIENCE = 25
GRACE_EPOCHS = 10
BATCH_SIZE = 32
LR = 1e-3
WEIGHT_DECAY = 1e-4
HIDDEN_DIM = 64
NUM_LAYERS = 2
CAPSULE_DIM = 32
DROPOUT = 0.1
GAMMA = 0.0
MARGIN_POS = 0.3
MARGIN_NEG = 0.7
CURVE_EDGES = 4000
USE_SYNTHETIC = False
RUN_TAG = ''
NUM_WORKERS = 8
STANDARDISE_Y = False      # train on z-scored targets
Y_MU, Y_SD = 0.0, 1.0      # set from TRAINING data only
CONV_TYPE = 'gcn'          # 'gcn' or 'gine' (gine uses edge_attr)
READOUT = 'caps'           # 'caps' or 'caps_pool'
# Auxiliary node-feature reconstruction, the third loss term. Values match
# the submitted implementation (immudecaps_CR_Revision.py), where
# LAMBDA_RECON was selected on validation only.
LAMBDA_RECON = 0.1
RECON_HIDDEN = 64
OPTIMIZER = 'adamw'        # 'adamw' or 'adam'
USE_SCHEDULER = True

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
# DATA, identical feature definition to the June capsule runs
# ==================================================================

def fast_normalize(x):
    if x.size(0) <= 1:
        return torch.zeros_like(x)
    mean = x.mean(dim=0, keepdim=True)
    std = torch.clamp(x.std(dim=0, keepdim=True, unbiased=False), min=1e-6)
    return torch.clamp((x - mean) / std, min=-3, max=3)


def create_enhanced_features(node, apd, graph_type='P'):
    at = node['attype']
    p = apd.get(at, {'atomic_num': 6, 'mass': 12.011,
                     'electronegativity': 2.55, 'vdw_radius': 1.70})
    if 'pl' in node:
        is_p, is_l = node['pl'] == 'P', node['pl'] == 'L'
    else:
        is_p, is_l = graph_type == 'P', graph_type == 'L'
    is_i = graph_type == 'I'
    a, m, e, v = (p['atomic_num'], p['mass'],
                  p['electronegativity'], p['vdw_radius'])
    return [a / 30.0, m / 100.0, e / 4.0, v / 2.0,
            a ** 0.5 / 5.5, m / a, 1.0 / e, v ** 2,
            1.0 if a == 6 else 0.0, 1.0 if a == 7 else 0.0,
            1.0 if a == 8 else 0.0, 1.0 if a == 16 else 0.0,
            1.0 if a > 10 else 0.0, 1.0 if e > 3.0 else 0.0,
            1.0 if is_p else 0.0, 1.0 if is_l else 0.0,
            1.0 if is_i else 0.0]


def augmented_forman_curvature(edge_index, num_nodes):
    """kappa(i,j) = 4 - d_i - d_j + 3 * t_ij, triangles via a sparse product."""
    if edge_index.numel() == 0:
        return torch.zeros(0, dtype=torch.float)
    ei = edge_index.cpu().numpy()
    n = int(num_nodes)
    i_idx, j_idx = ei[0], ei[1]
    src = np.concatenate([i_idx, j_idx])
    dst = np.concatenate([j_idx, i_idx])
    keep = src != dst
    src, dst = src[keep], dst[keep]
    if len(src) == 0:
        return torch.zeros(edge_index.size(1), dtype=torch.float)
    A = coo_matrix((np.ones(len(src), np.float32), (src, dst)),
                   shape=(n, n)).tocsr()
    A.data[:] = 1.0
    A.setdiag(0)
    A.eliminate_zeros()
    deg = np.asarray(A.sum(axis=1)).ravel()
    t = np.asarray((A @ A).tocsr()[i_idx, j_idx]).ravel()
    k = 4.0 - deg[i_idx] - deg[j_idx] + 3.0 * t
    k[i_idx == j_idx] = 0.0
    return torch.tensor(k, dtype=torch.float)


def load_single_graph(pdb_id, base_path, gt):
    suffix = {'P': 'protein', 'L': 'ligand', 'I': 'interaction'}[gt]
    path = os.path.join(base_path, pdb_id, f'{pdb_id}_{suffix}_graph.json')
    try:
        with open(path) as fh:
            g = json.load(fh)
    except Exception:
        return None
    if not g.get('nodes'):
        return None

    nf, nt = [], []
    for nd in g['nodes']:
        nf.append(create_enhanced_features(nd, atom_property_dict, gt))
        nt.append(nd.get('pl', gt))
    nf = torch.tensor(nf, dtype=torch.float)
    if torch.isnan(nf).any() or torch.isinf(nf).any():
        return None

    ei, ef, et = [], [], []
    for ed in g.get('edges', []):
        if ed.get('id1') is None or ed.get('id2') is None:
            continue
        # The graph JSON writes the interatomic distance under 'distance';
        # an older generation of files used 'length'. Reading only 'length'
        # silently collapsed every edge to L = 1.0 for the 97 per cent of
        # complexes written with the newer key, which made all three edge
        # features constant and, after per-graph normalisation, zero.
        # Both keys are accepted, and 0.0 is distinguished from absent so a
        # genuine zero distance is not mistaken for a missing field.
        L = ed.get('length')
        if L is None:
            L = ed.get('distance')
        L = max(float(L) if L is not None else 1.0, 0.1)
        ei.append([ed['id1'], ed['id2']])
        ef.append([L / 10.0, 1.0 / L, float(np.exp(-L / 2.0))])
        t1 = nt[ed['id1']] if ed['id1'] < len(nt) else gt
        t2 = nt[ed['id2']] if ed['id2'] < len(nt) else gt
        et.append(0 if (t1 == 'P' and t2 == 'P')
                  else 1 if (t1 == 'L' and t2 == 'L') else 2)

    if not ei:
        n = nf.size(0)
        ei = torch.arange(n).unsqueeze(0).repeat(2, 1)
        ef = torch.ones(n, 3) * 0.5
        et = torch.zeros(n, dtype=torch.long)
    else:
        ei = torch.tensor(ei, dtype=torch.long).t().contiguous()
        ef = torch.tensor(ef, dtype=torch.float)
        et = torch.tensor(et, dtype=torch.long)
        # symmetrise explicitly, carrying attributes, so counts never diverge
        ei = torch.cat([ei, ei.flip(0)], dim=1)
        ef = torch.cat([ef, ef], dim=0)
        et = torch.cat([et, et], dim=0)

    return {'x': nf, 'edge_index': ei, 'edge_attr': ef,
            'edge_types': et, 'n': nf.size(0), 'types': nt}


def build_graph(pdb_id, base_path, combination):
    parts = [load_single_graph(pdb_id, base_path, gt)
             for gt in ('P', 'L', 'I') if gt in combination]
    xs, eis, efs, ets, types, off = [], [], [], [], [], 0
    for p in parts:
        if p is None:
            continue
        xs.append(p['x'])
        eis.append(p['edge_index'] + off)
        efs.append(p['edge_attr'])
        ets.append(p['edge_types'])
        types.extend(p['types'])
        off += p['n']
    if not xs:
        return None

    x = fast_normalize(torch.cat(xs, 0))
    ei = torch.cat(eis, 1) if eis else torch.empty((2, 0), dtype=torch.long)
    ef = torch.cat(efs, 0) if efs else torch.empty((0, 3))
    et = torch.cat(ets, 0) if ets else torch.empty((0,), dtype=torch.long)

    ei, ef = add_self_loops(ei, ef, num_nodes=x.size(0))
    sl = torch.tensor([0 if t == 'P' else 1 if t == 'L' else 2 for t in types],
                      dtype=torch.long)
    et = torch.cat([et, sl], 0)
    if ef.size(0):
        ef = fast_normalize(ef)

    d = Data(x=x, edge_index=ei, edge_attr=ef)
    d.edge_types = et
    d.edge_type_counts = torch.bincount(et, minlength=3)
    d.edge_curvature = augmented_forman_curvature(ei, x.size(0))
    return d


def prepare_real(df, base_path, combination, label):
    out, failed = [], 0
    for _, row in df.iterrows():
        pid, aff = str(row['PDB_ID']), row['Affinity_pK']
        if np.isnan(aff) or np.isinf(aff):
            failed += 1
            continue
        d = build_graph(pid, base_path, combination)
        if d is None:
            failed += 1
            continue
        d.y = torch.tensor([aff], dtype=torch.float)
        d.pdb_id = pid
        d.is_synth = torch.tensor([0.0])
        out.append(d)
    print(f"  {label}: {len(out)} real graphs, {failed} failed")
    report_edge_feature_health(out, label)
    return out


def report_edge_feature_health(data, label, sample=200):
    """Fail loudly when edge features carry no information.

    A graph whose edge_attr has two or fewer distinct rows has constant real
    edge features plus the self-loop fill, which is what a missing distance
    field produces. This went unnoticed across the whole project because the
    collapse is invisible in aggregate metrics.
    """
    if not data:
        return
    s = data[:sample]
    deg = sum(1 for g in s
              if getattr(g, 'edge_attr', None) is None
              or g.edge_attr.numel() == 0
              or torch.unique(g.edge_attr, dim=0).shape[0] <= 2)
    pct = 100.0 * deg / len(s)
    print(f"    edge-feature check: {deg}/{len(s)} sampled graphs have "
          f"<=2 distinct edge rows ({pct:.1f}%)")
    if pct > 20.0:
        print(f"    *** WARNING: edge features are degenerate in {pct:.0f}% "
              f"of {label} graphs. Check the distance field name in the "
              f"graph JSON. Edge-conditioned convolutions will learn "
              f"nothing from them. ***")


def prepare_synth(sdir, combination, label):
    out, failed = [], 0
    if not os.path.isdir(sdir):
        print(f"  synthetic dir not found: {sdir}")
        return []
    for sd in sorted(os.listdir(sdir)):
        p = os.path.join(sdir, sd)
        if not os.path.isdir(p):
            continue
        gf = os.path.join(p, f'{sd}_{combination}.pkl')
        af = os.path.join(p, f'{sd}_affinity.pkl')
        if not (os.path.exists(gf) and os.path.exists(af)):
            failed += 1
            continue
        try:
            with open(gf, 'rb') as fh:
                gd = pickle.load(fh)
            with open(af, 'rb') as fh:
                ad = pickle.load(fh)
            aff = ad.get('affinity')
            nt = gd.get('node_types')
            if aff is None or not nt or np.isnan(aff):
                failed += 1
                continue
            x = torch.as_tensor(np.asarray(gd['node_features']),
                                dtype=torch.float)
            ei = torch.as_tensor(np.asarray(gd['edge_index']), dtype=torch.long)
            ef = torch.as_tensor(np.asarray(gd['edge_features']),
                                 dtype=torch.float)
            if ei.size(0) != 2:
                ei = ei.t()
            if len(nt) != x.size(0):
                failed += 1
                continue
            et = torch.tensor(
                [0 if (nt[ei[0, i]] == 'P' and nt[ei[1, i]] == 'P')
                 else 1 if (nt[ei[0, i]] == 'L' and nt[ei[1, i]] == 'L') else 2
                 for i in range(ei.size(1))], dtype=torch.long)
            x = fast_normalize(x)
            ei, ef = add_self_loops(ei, ef, num_nodes=x.size(0))
            sl = torch.tensor([0 if t == 'P' else 1 if t == 'L' else 2
                               for t in nt], dtype=torch.long)
            et = torch.cat([et, sl], 0)
            if ef.size(0):
                ef = fast_normalize(ef)
            d = Data(x=x, edge_index=ei, edge_attr=ef)
            d.edge_types = et
            d.edge_type_counts = torch.bincount(et, minlength=3)
            d.edge_curvature = augmented_forman_curvature(ei, x.size(0))
            d.y = torch.tensor([float(aff)], dtype=torch.float)
            d.pdb_id = f"SYN_{sd}"
            d.is_synth = torch.tensor([1.0])
            out.append(d)
        except Exception:
            failed += 1
    print(f"  {label}: {len(out)} synthetic graphs, {failed} failed")
    return out


def cached(cache_dir, key, builder):
    if not cache_dir:
        return builder()
    os.makedirs(cache_dir, exist_ok=True)
    path = os.path.join(cache_dir, f"{key}.pt")
    if os.path.exists(path):
        try:
            try:
                d = torch.load(path, weights_only=False)
            except TypeError:
                d = torch.load(path)
            print(f"  cache hit: {key}, {len(d)} graphs")
            return d
        except Exception as exc:
            print(f"  cache unreadable for {key} ({exc}), rebuilding")
    d = builder()
    try:
        torch.save(d, path)
        print(f"  cached: {key}")
    except Exception as exc:
        print(f"  could not cache {key}: {exc}")
    return d


# ==================================================================
# MODEL, with the routing vectorised
# ==================================================================

class EdgeTypeAwareCapsuleLayer(nn.Module):
    """
    Three edge-type capsules with agreement routing.

    Mathematically identical to the June implementation. The per-graph Python
    loop is replaced by index_add_, which makes large hidden sizes and long
    runs affordable.
    """

    def __init__(self, input_dim, capsule_dim=32, num_iterations=2):
        super().__init__()
        self.capsule_dim = capsule_dim
        self.num_iterations = num_iterations
        self.W_intra_protein = nn.Linear(input_dim, capsule_dim, bias=False)
        self.W_intra_ligand = nn.Linear(input_dim, capsule_dim, bias=False)
        self.W_inter_connection = nn.Linear(input_dim, capsule_dim, bias=False)
        self.routing_coefficients = None

    @staticmethod
    def squash(s):
        n2 = (s ** 2).sum(dim=-1, keepdim=True)
        return (n2 / (1.0 + n2)) * s / torch.sqrt(n2 + 1e-8)

    def forward(self, x, batch, edge_type_counts=None):
        B = int(batch.max().item()) + 1
        u = torch.stack([self.W_intra_protein(x),
                         self.W_intra_ligand(x),
                         self.W_inter_connection(x)], dim=1)   # [N,3,D]

        b = torch.zeros(x.size(0), 3, device=x.device)
        if edge_type_counts is not None:
            c3 = edge_type_counts.view(-1, 3) if edge_type_counts.dim() == 1 \
                else edge_type_counts
            cnt = c3[batch] if c3.size(0) == B else c3.expand(x.size(0), 3)
            has_inter = (cnt[:, 2] > 0).float()
            b[:, 2] += 4.0 * has_inter
            b[:, 0] += 2.0 * has_inter * (cnt[:, 0] > 0).float()
            b[:, 1] += 2.0 * has_inter * (cnt[:, 1] > 0).float()
            b[:, 0] += 2.5 * (1 - has_inter) * (cnt[:, 0] > 5).float()
            b[:, 1] += 2.5 * (1 - has_inter) * (cnt[:, 1] > 5).float()

        c = None
        for it in range(self.num_iterations):
            c = F.softmax(b, dim=-1)                            # [N,3]
            s = torch.zeros(B, 3, self.capsule_dim, device=x.device,
                            dtype=u.dtype)
            s.index_add_(0, batch, c.unsqueeze(-1) * u)         # segment sum
            s = self.squash(s)
            if it < self.num_iterations - 1:
                b = b + (u * s[batch]).sum(dim=-1)

        self.routing_coefficients = c.detach()
        return s, self.routing_coefficients


class EdgeAwareCapsuleGNN(nn.Module):
    def __init__(self, input_dim=17, hidden_dim=64, num_layers=2,
                 capsule_dim=32, dropout=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.capsule_dim = capsule_dim
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.conv_type = CONV_TYPE
        if CONV_TYPE == 'gine':
            # GINEConv consumes edge_attr. GCNConv does not, so in every run
            # before this one the three distance features were computed,
            # normalised, batched and then discarded.
            self.convs = nn.ModuleList([
                GINEConv(nn.Sequential(nn.Linear(hidden_dim, hidden_dim),
                                       nn.ReLU(),
                                       nn.Linear(hidden_dim, hidden_dim)),
                         edge_dim=3)
                for _ in range(num_layers)])
        else:
            self.convs = nn.ModuleList(
                [GCNConv(hidden_dim, hidden_dim) for _ in range(num_layers)])
        self.norms = nn.ModuleList(
            [nn.LayerNorm(hidden_dim) for _ in range(num_layers)])
        self.capsule_layer = EdgeTypeAwareCapsuleLayer(hidden_dim, capsule_dim)
        self.readout = READOUT
        readout_dim = 3 * capsule_dim + (2 * hidden_dim
                                         if READOUT == 'caps_pool' else 0)
        self.predictor = nn.Sequential(
            nn.Linear(readout_dim, hidden_dim), nn.ReLU(),
            nn.Dropout(dropout * 2),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, 1))
        # Auxiliary node-feature reconstruction decoder, as in the submitted
        # implementation and as drawn in Figure 3. A shared node-wise MLP
        # takes each node's encoder embedding concatenated with the
        # broadcast graph-level capsule embedding and reconstructs that
        # node's input feature vector. Applying it per node rather than
        # emitting a fixed |V| x d matrix is what makes it work for variable
        # graph sizes. Only node attributes are reconstructed; adjacency is
        # not a reconstruction target.
        self.decoder = nn.Sequential(
            nn.Linear(hidden_dim + 3 * capsule_dim, RECON_HIDDEN), nn.ReLU(),
            nn.Linear(RECON_HIDDEN, input_dim))
        self.dropout = nn.Dropout(dropout)
        self.apply(self._init)
        self.last_embeddings = None
        self.last_graph_embeddings = None
        self.last_routing_coefficients = None
        self._node_h = None      # gradient-carrying, for the decoder
        self._caps_h = None      # gradient-carrying, for the decoder

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.kaiming_normal_(m.weight, mode='fan_out',
                                    nonlinearity='relu')
            if m.bias is not None:
                nn.init.constant_(m.bias, 0)

    def forward(self, x, edge_index, edge_attr, batch, edge_type_counts=None):
        x = F.relu(self.input_proj(x))
        for i, (conv, norm) in enumerate(zip(self.convs, self.norms)):
            res = x
            if self.conv_type == 'gine':
                h = conv(x, edge_index, edge_attr)
            else:
                h = conv(x, edge_index)
            x = self.dropout(F.relu(norm(h)))
            if i > 0:
                x = x + res
        self.last_embeddings = x

        caps, routing = self.capsule_layer(x, batch, edge_type_counts)
        self.last_routing_coefficients = routing
        flat = caps.reshape(caps.size(0), -1)
        # kept with gradient so the reconstruction loss reaches the encoder
        # and the capsule layer, which is the point of the auxiliary term
        self._node_h, self._caps_h = x, flat
        if self.readout == 'caps_pool':
            flat = torch.cat([flat,
                              global_mean_pool(x, batch),
                              global_max_pool(x, batch)], dim=1)
        self.last_graph_embeddings = flat.detach()
        return self.predictor(flat)

    def reconstruct(self, batch):
        """Node-wise reconstruction of the input feature matrix."""
        if self._node_h is None or self._caps_h is None:
            raise RuntimeError('reconstruct() called before forward()')
        return self.decoder(
            torch.cat([self._node_h, self._caps_h[batch]], dim=1))

    def routing_analysis(self):
        r = self.last_routing_coefficients
        if r is None:
            return None
        return {'intra_protein_attention': float(r[:, 0].mean()),
                'intra_ligand_attention': float(r[:, 1].mean()),
                'inter_connection_attention': float(r[:, 2].mean())}


def curvature_margin_loss(emb, edge_index, kappa, mpos, mneg, max_edges):
    dev = emb.device
    zero = torch.zeros((), device=dev)
    if edge_index.numel() == 0 or kappa is None:
        return zero
    if kappa.numel() != edge_index.size(1):
        raise RuntimeError(f"edge_curvature {kappa.numel()} vs edges "
                           f"{edge_index.size(1)}")
    src, dst = edge_index[0], edge_index[1]
    k = kappa.to(dev)
    ok = (src != dst) & (k != 0)
    if not bool(ok.any()):
        return zero
    src, dst, k = src[ok], dst[ok], k[ok]
    if src.size(0) > max_edges:
        sel = torch.randperm(src.size(0), device=dev)[:max_edges]
        src, dst, k = src[sel], dst[sel], k[sel]
    z = F.normalize(emb, p=2, dim=1)
    d = 1.0 - (z[src] * z[dst]).sum(1)
    terms = []
    if bool((k > 0).any()):
        terms.append(F.relu(d[k > 0] - mpos) ** 2)
    if bool((k < 0).any()):
        terms.append(F.relu(mneg - d[k < 0]) ** 2)
    return torch.cat(terms).mean() if terms else zero


# ==================================================================
# TRAIN / EVAL
# ==================================================================

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def train(model, tl, vl, device, seed, name, save_dir):
    model = model.to(device)
    if OPTIMIZER == 'adam':
        opt = torch.optim.Adam(model.parameters(), lr=LR)
        opt_desc = f'Adam lr={LR}'
    else:
        opt = torch.optim.AdamW(model.parameters(), lr=LR,
                                weight_decay=WEIGHT_DECAY)
        opt_desc = f'AdamW lr={LR} weight_decay={WEIGHT_DECAY}'
    crit = nn.MSELoss()
    if USE_SCHEDULER:
        sched = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            opt, T_0=10, T_mult=2, eta_min=1e-6)
        sched_desc = 'CosineAnnealingWarmRestarts T_0=10 T_mult=2'
    else:
        sched = None
        sched_desc = 'none'

    os.makedirs(save_dir, exist_ok=True)
    # The tag and the process id are in the stamp because a per-second
    # timestamp collides when concurrent jobs start in the same second, and
    # the losing run's checkpoint is silently overwritten by the winner.
    stamp = (f"{datetime.now().strftime('%Y%m%d_%H%M%S')}"
             f"_{RUN_TAG or 'untagged'}_p{os.getpid()}")
    ck = os.path.join(save_dir,
                      f"best_{name}_{COMBINATION}_seed{seed}_{stamp}.pth")

    best, best_state, best_ep, bad, ran = float('inf'), None, -1, 0, 0
    t0 = time.time()

    for epoch in range(EPOCHS):
        model.train()
        tot, nb, cur_tot = 0.0, 0, 0.0
        for bi, batch in enumerate(tl):
            batch = batch.to(device)
            opt.zero_grad()
            pred = model(batch.x, batch.edge_index, batch.edge_attr,
                         batch.batch,
                         getattr(batch, 'edge_type_counts', None)).squeeze()
            tgt = (batch.y - Y_MU) / Y_SD if STANDARDISE_Y else batch.y
            mse = crit(pred, tgt)
            # third loss term: auxiliary node-feature reconstruction
            rl = (crit(model.reconstruct(batch.batch), batch.x)
                  if LAMBDA_RECON > 0 else torch.zeros((), device=device))
            if GAMMA > 0:
                cl = curvature_margin_loss(
                    model.last_embeddings, batch.edge_index,
                    getattr(batch, 'edge_curvature', None),
                    MARGIN_POS, MARGIN_NEG, CURVE_EDGES)
            else:
                cl = torch.zeros((), device=device)
            loss = mse + LAMBDA_RECON * rl + GAMMA * cl

            if epoch == 0 and bi == 0 and GAMMA > 0:
                m, c = mse.item(), cl.item()
                w = GAMMA * c
                sh = w / max(m + w, 1e-12)
                print(f"    [scale check] gamma={GAMMA}  MSE={m:.4f}  "
                      f"raw_curvature={c:.4f}  share_of_loss={sh:.2%}")
                if sh < 0.01:
                    print("    [scale check] WARNING under 1%, inert. "
                          "Raise gamma.")
                elif sh > 0.40:
                    print("    [scale check] WARNING over 40%. Lower gamma.")

            if torch.isnan(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot += mse.item(); nb += 1
            cur_tot += float(cl.item())

        model.eval()
        vt, vn = 0.0, 0
        with torch.no_grad():
            for batch in vl:
                batch = batch.to(device)
                pred = model(batch.x, batch.edge_index, batch.edge_attr,
                             batch.batch,
                             getattr(batch, 'edge_type_counts', None)).squeeze()
                # always scored in original pK units, so validation loss is
                # comparable across standardised and unstandardised runs
                p_pk = pred * Y_SD + Y_MU if STANDARDISE_Y else pred
                l = crit(p_pk, batch.y)
                if not torch.isnan(l):
                    vt += l.item(); vn += 1

        v = vt / max(vn, 1)
        if sched is not None:
            sched.step()
        ran = epoch + 1

        if v < best:
            best, best_ep = v, epoch
            best_state = {k: t.detach().cpu().clone()
                          for k, t in model.state_dict().items()}
            bad = 0
        else:
            bad += 1

        if epoch % 10 == 0:
            # The epoch-0 scale check runs on a randomly initialised network,
            # where MSE is at its maximum, so it understates the curvature
            # share badly. This reports the share on the converged objective,
            # which is the number the manuscript should quote.
            share = ''
            if GAMMA > 0 and nb:
                m, w = tot / nb, GAMMA * cur_tot / nb
                share = f", curvature share={w / max(m + w, 1e-12):.2%}"
            print(f"    Epoch {epoch}: train MSE={tot/max(nb,1):.4f}, "
                  f"val MSE={v:.4f}{share}  "
                  f"({(time.time()-t0)/max(ran,1):.1f}s/ep)")

        if epoch >= GRACE_EPOCHS and bad >= PATIENCE:
            print(f"    Early stopping at epoch {epoch}. best={best_ep}, "
                  f"val={best:.4f}")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
        print(f"    Loaded best from epoch {best_ep} (val {best:.4f})")

    torch.save({
        'model_state_dict': model.state_dict(), 'model_name': name,
        'combination': COMBINATION, 'seed': seed,
        'input_dim': model.input_proj.in_features,
        'hidden_dim': model.hidden_dim, 'num_layers': len(model.convs),
        'capsule_dim': model.capsule_dim,
        'trainable_parameters': sum(p.numel() for p in model.parameters()
                                    if p.requires_grad),
        'gamma': GAMMA, 'margin_pos': MARGIN_POS, 'margin_neg': MARGIN_NEG,
        'curvature_definition': 'kappa = 4 - d_i - d_j + 3 t_ij',
        'curvature_loss': 'cosine margin, attract kappa>0, repel kappa<0',
        'curve_edges_per_batch': CURVE_EDGES,
        'best_val_loss': float(best), 'best_epoch': best_ep,
        'max_epochs_configured': EPOCHS, 'epochs_run': ran,
        'early_stopping': True, 'patience': PATIENCE,
        'optimizer': opt_desc, 'scheduler': sched_desc,
        'conv_type': CONV_TYPE, 'readout': READOUT,
        'edge_attr_used': CONV_TYPE == 'gine',
        'batch_size': BATCH_SIZE,
        'training_graphs': 'real + synthetic' if USE_SYNTHETIC else 'real only',
        'validation_graphs': 'real only',
        'routing_vectorised': True,
        'standardise_y': STANDARDISE_Y, 'y_mu': Y_MU, 'y_sd': Y_SD,
    }, ck)
    print(f"    Checkpoint: {ck}")
    return model, ck, best, best_ep, ran


def evaluate(model, loader, device):
    model.eval()
    P, T, I, R = [], [], [], []
    with torch.no_grad():
        for batch in loader:
            ids = batch.pdb_id
            batch = batch.to(device)
            p = model(batch.x, batch.edge_index, batch.edge_attr, batch.batch,
                      getattr(batch, 'edge_type_counts', None)).squeeze()
            if p.dim() == 0:
                p = p.unsqueeze(0)
            if STANDARDISE_Y:
                p = p * Y_SD + Y_MU
            y = batch.y
            if y.dim() == 0:
                y = y.unsqueeze(0)
            P.extend(p.cpu().numpy().tolist())
            T.extend(y.cpu().numpy().tolist())
            I.extend(ids if isinstance(ids, list) else [ids])
            ra = model.routing_analysis()
            if ra:
                R.append(ra)
    P, T = np.asarray(P, float), np.asarray(T, float)
    rp = float(pearsonr(P, T)[0]) if (len(P) > 1 and P.std() > 1e-8
                                      and T.std() > 1e-8) else float('nan')
    rmse = float(np.sqrt(np.mean((P - T) ** 2)))
    mae = float(np.mean(np.abs(P - T)))
    if rmse + 1e-9 < mae:
        print(f"    WARNING RMSE {rmse:.4f} below MAE {mae:.4f}, impossible")
    # Aggregation order, stated in Appendix C: coefficients are averaged over
    # nodes within an evaluation batch, then over batches. The across-batch
    # standard deviation supplies the error bars in Figure 28.
    routing = {}
    if R:
        for k in R[0]:
            v = np.asarray([r[k] for r in R], float)
            routing[k] = float(v.mean())
            routing[k + '_sd'] = float(v.std(ddof=1)) if len(v) > 1 else 0.0
        routing['n_eval_batches'] = len(R)
    return (pd.DataFrame({'pdb_id': I[:len(P)], 'target_pK': T,
                          'predicted_pK': P}), rp, rmse, mae, routing)


# ==================================================================

def main():
    global EPOCHS, PATIENCE, BATCH_SIZE, LR, HIDDEN_DIM, NUM_LAYERS
    global CAPSULE_DIM, DROPOUT, GAMMA, SEEDS, USE_SYNTHETIC, RUN_TAG
    global CURVE_EDGES, NUM_WORKERS, CONV_TYPE, READOUT, OPTIMIZER, USE_SCHEDULER
    global STANDARDISE_Y, Y_MU, Y_SD, COMBINATION, LAMBDA_RECON

    ap = argparse.ArgumentParser()
    ap.add_argument('--hidden', type=int, default=HIDDEN_DIM)
    ap.add_argument('--layers', type=int, default=NUM_LAYERS)
    ap.add_argument('--capsule-dim', type=int, default=CAPSULE_DIM)
    ap.add_argument('--dropout', type=float, default=DROPOUT)
    ap.add_argument('--lr', type=float, default=LR)
    ap.add_argument('--batch', type=int, default=BATCH_SIZE)
    ap.add_argument('--epochs', type=int, default=EPOCHS)
    ap.add_argument('--patience', type=int, default=PATIENCE)
    ap.add_argument('--gamma', type=float, default=GAMMA,
                    help='curvature weight. 0 = ImmuDeCaps, >0 = ImmuDeCaps-CR')
    ap.add_argument('--curve-edges', type=int, default=CURVE_EDGES)
    ap.add_argument('--lambda-recon', type=float, default=LAMBDA_RECON,
                    help='weight on the auxiliary node-feature '
                         'reconstruction loss, the third loss term; '
                         '0 disables it')
    ap.add_argument('--combination', type=str, default=COMBINATION,
                    choices=['P', 'L', 'I', 'PL', 'PI', 'LI', 'PLI'],
                    help='graph configuration: which subgraphs are merged. '
                         'P protein, L ligand, I interaction. '
                         'Cache keys and output file names include this value.')
    ap.add_argument('--synthetic', action='store_true')
    ap.add_argument('--seeds', type=str, default='')
    ap.add_argument('--tag', type=str, default='')
    ap.add_argument('--conv', type=str, default=CONV_TYPE,
                    choices=['gcn', 'gine'],
                    help="gine passes edge_attr into every message. "
                         "gcn, the June behaviour, discards it.")
    ap.add_argument('--readout', type=str, default=READOUT,
                    choices=['caps', 'caps_pool'],
                    help='caps_pool appends global mean and max pooling')
    ap.add_argument('--optimizer', type=str, default=OPTIMIZER,
                    choices=['adam', 'adamw'])
    ap.add_argument('--no-scheduler', action='store_true')
    ap.add_argument('--standardise-y', action='store_true',
                    help='train on z-scored targets using TRAINING statistics; metrics are always reported in pK units')
    ap.add_argument('--workers', type=int, default=NUM_WORKERS)
    ap.add_argument('--cache', type=str, default='')
    ap.add_argument('--limit', type=int, default=0)
    a = ap.parse_args()

    HIDDEN_DIM, NUM_LAYERS, CAPSULE_DIM = a.hidden, a.layers, a.capsule_dim
    DROPOUT, LR, BATCH_SIZE = a.dropout, a.lr, a.batch
    EPOCHS, PATIENCE, GAMMA = a.epochs, a.patience, a.gamma
    CURVE_EDGES = a.curve_edges
    COMBINATION = a.combination
    LAMBDA_RECON = a.lambda_recon
    USE_SYNTHETIC = a.synthetic
    RUN_TAG = a.tag
    NUM_WORKERS = a.workers
    STANDARDISE_Y = a.standardise_y
    CONV_TYPE, READOUT, OPTIMIZER = a.conv, a.readout, a.optimizer
    if a.no_scheduler:
        USE_SCHEDULER = False
    if a.seeds:
        SEEDS = [int(s) for s in a.seeds.split(',') if s.strip()]

    name = 'ImmuDeCaps-CR' if GAMMA > 0 else 'ImmuDeCaps'
    prefix = name.lower().replace('-', '_') + (f'_{RUN_TAG}' if RUN_TAG else '')

    print("=" * 72)
    print(f"{name}  |  capacity sweep build")
    print("=" * 72)
    print(f"  hidden {HIDDEN_DIM}, layers {NUM_LAYERS}, capsule_dim {CAPSULE_DIM}, "
          f"dropout {DROPOUT}")
    print(f"  lr {LR}, batch {BATCH_SIZE}, epochs {EPOCHS}, patience {PATIENCE}")
    print(f"  loss = MSE + {LAMBDA_RECON} * reconstruction + {GAMMA} * curvature")
    print(f"  gamma {GAMMA}" + (f", margins ({MARGIN_POS}, {MARGIN_NEG})"
                                if GAMMA > 0 else "  (curvature off)"))
    print(f"  training graphs   : "
          f"{'real + synthetic' if USE_SYNTHETIC else 'REAL ONLY'}")
    print(f"  validation graphs : REAL ONLY")
    print(f"  seeds             : {SEEDS}")
    print(f"  dataloader workers: {NUM_WORKERS}")
    print(f"  conv {CONV_TYPE} (edge_attr {'USED' if CONV_TYPE == 'gine' else 'DISCARDED'}), "
          f"readout {READOUT}, optimiser {OPTIMIZER}, "
          f"scheduler {'cosine' if USE_SCHEDULER else 'none'}")
    if a.limit:
        print(f"  PREFLIGHT limit   : {a.limit}  (numbers are NOT results)")
    print()

    aff = os.path.join(ROOT, 'pdb_ids_Affinity')
    ds = os.path.join(ROOT, 'dataset')
    need = {'train': os.path.join(aff, 'training_set_with_affinity.csv'),
            'val': os.path.join(aff, 'validation_set_with_affinity.csv'),
            'core': os.path.join(aff, 'core_set_with_affinity.csv'),
            'holdout': os.path.join(aff, 'hold_out_set_with_affinity.csv'),
            'dataset': ds}
    if USE_SYNTHETIC:
        need['synth_train'] = os.path.join(SYNTH, 'training_synthetic')
    for k, v in need.items():
        if not os.path.exists(v):
            raise FileNotFoundError(f"{k} not found: {v}")
        print(f"{k} found: {v}")
    print()

    dev = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {dev}")

    def rd(p):
        d = pd.read_csv(p, dtype={'PDB_ID': str})
        d = d[d['Affinity_pK'] != 0]
        return d.head(a.limit) if a.limit else d

    tdf, vdf = rd(need['train']), rd(need['val'])
    cdf, hdf = rd(need['core']), rd(need['holdout'])
    if a.limit:
        vdf, cdf, hdf = (vdf.head(max(8, a.limit // 10)),
                         cdf.head(max(8, a.limit // 10)),
                         hdf.head(max(8, a.limit // 10)))
    print(f"CSV rows  Train {len(tdf)}  Val {len(vdf)}  Core {len(cdf)}  "
          f"Holdout {len(hdf)}")

    tag = f"_limit{a.limit}" if a.limit else ""
    C = a.cache
    train_data = cached(C, f"caps_{COMBINATION}_train_real{tag}",
                        lambda: prepare_real(tdf, ds, COMBINATION, 'train'))
    if USE_SYNTHETIC:
        train_data = list(train_data) + cached(
            C, f"caps_{COMBINATION}_train_synth{tag}",
            lambda: prepare_synth(need['synth_train'], COMBINATION, 'train'))
    val_data = cached(C, f"caps_{COMBINATION}_val_real{tag}",
                      lambda: prepare_real(vdf, ds, COMBINATION, 'val'))
    core_data = cached(C, f"caps_{COMBINATION}_core_real{tag}",
                       lambda: prepare_real(cdf, ds, COMBINATION, 'core'))
    hold_data = cached(C, f"caps_{COMBINATION}_holdout_real{tag}",
                       lambda: prepare_real(hdf, ds, COMBINATION, 'holdout'))

    print(f"  Train {len(train_data)}  Val {len(val_data)} (REAL ONLY)  "
          f"Core {len(core_data)}  Holdout {len(hold_data)}")
    if not train_data or not val_data:
        print("insufficient data")
        return
    input_dim = train_data[0].x.size(1)
    print(f"  input_dim: {input_dim}")

    if STANDARDISE_Y:
        _y = torch.cat([d.y.view(-1) for d in train_data]).float()
        Y_MU, Y_SD = float(_y.mean()), float(_y.std())
        if Y_SD < 1e-6:
            Y_SD = 1.0
        print(f"  target standardisation ON, from TRAINING data only: "
              f"mu={Y_MU:.4f} sd={Y_SD:.4f}")
        print(f"  all reported metrics remain in pK units")

    rows = []
    for seed in SEEDS:
        print(f"\n--- {name} | hidden {HIDDEN_DIM} | seed {seed} ---")
        set_seed(seed)
        if dev.type == 'cuda':
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(dev)

        dl = dict(num_workers=NUM_WORKERS,
                  persistent_workers=NUM_WORKERS > 0, pin_memory=True)
        tl = DataLoader(train_data, batch_size=BATCH_SIZE, shuffle=True, **dl)
        vl = DataLoader(val_data, batch_size=BATCH_SIZE, **dl)
        cl_ = DataLoader(core_data, batch_size=BATCH_SIZE, **dl)
        hl = DataLoader(hold_data, batch_size=BATCH_SIZE, **dl)

        model = EdgeAwareCapsuleGNN(input_dim, HIDDEN_DIM, NUM_LAYERS,
                                    CAPSULE_DIM, DROPOUT)
        npar = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"    trainable parameters: {npar:,}")

        model, ck, bv, be, ran = train(model, tl, vl, dev, seed, name,
                                       f"saved_models/{name}")

        cpc, crp, crmse, cmae, crout = evaluate(model, cl_, dev)
        hpc, hrp, hrmse, hmae, hrout = evaluate(model, hl, dev)
        print(f"    Core    Rp={crp:.3f} RMSE={crmse:.3f} MAE={cmae:.3f} "
              f"(n={len(cpc)})")
        print(f"    Holdout Rp={hrp:.3f} RMSE={hrmse:.3f} MAE={hmae:.3f} "
              f"(n={len(hpc)})")

        cpc.to_csv(f"{prefix}_{COMBINATION}_seed{seed}_core_predictions.csv",
                   index=False)
        hpc.to_csv(f"{prefix}_{COMBINATION}_seed{seed}_holdout_predictions.csv",
                   index=False)

        rows.append({
            'model': name, 'tag': RUN_TAG, 'combination': COMBINATION,
            'seed': seed, 'hidden_dim': HIDDEN_DIM, 'num_layers': NUM_LAYERS,
            'capsule_dim': CAPSULE_DIM, 'dropout': DROPOUT, 'lr': LR,
            'batch_size': BATCH_SIZE, 'gamma': GAMMA,
            'trainable_parameters': npar, 'input_dim': input_dim,
            'core_rp': crp, 'core_rmse': crmse, 'core_mae': cmae,
            'core_n': len(cpc),
            'holdout_rp': hrp, 'holdout_rmse': hrmse, 'holdout_mae': hmae,
            'holdout_n': len(hpc),
            'best_val_loss': float(bv), 'best_epoch': be, 'epochs_run': ran,
            'train_graphs': len(train_data), 'val_graphs': len(val_data),
            'training_graphs': ('real + synthetic' if USE_SYNTHETIC
                                else 'real only'),
            'peak_gpu_mb': (torch.cuda.max_memory_allocated(dev) / 1048576
                            if dev.type == 'cuda' else 0.0),
            'best_model_path': ck,
            **{f'core_{k}': v for k, v in crout.items()},
            **{f'holdout_{k}': v for k, v in hrout.items()},
        })
        del model
        gc.collect()
        if dev.type == 'cuda':
            torch.cuda.empty_cache()

    df = pd.DataFrame(rows)
    # COMBINATION is in the name so a seven-configuration sweep that reuses one
    # --tag cannot overwrite its own results.
    df.to_csv(f"{prefix}_{COMBINATION}_results.csv", index=False)
    print(f"\nSaved: {prefix}_{COMBINATION}_results.csv")
    print(df[['model', 'seed', 'hidden_dim', 'trainable_parameters',
              'core_rp', 'core_rmse', 'holdout_rp', 'holdout_rmse',
              'best_val_loss', 'epochs_run']].to_string(index=False))


if __name__ == "__main__":
    try:
        main()
    except Exception:
        import traceback
        traceback.print_exc()
