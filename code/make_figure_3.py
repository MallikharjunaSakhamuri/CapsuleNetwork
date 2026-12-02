#!/usr/bin/env python
"""
Item 2.7: replacement Figure 3.

The published Figure 3 shows prototype capsules g_p and contrastive routing
with an assignment S_{i,k,p}. Neither exists in any capsule implementation in
this project; the words appear only in the GAN source. The figure was drawn
from a design that was not built.

What the implementation actually does, and what this figure shows:

  1. GNN encoder, GCN or GINE layers with residual connections
  2. three per-node vote transformations, one per edge-type channel
  3. routing logits initialised from a fixed edge-type prior, not from zero
  4. agreement-based dynamic routing, two iterations
  5. graph-level capsules, concatenated, to an MLP prediction head
  6. auxiliary node-wise reconstruction of the input features

Everything else in the published figure is correct and is kept, including the
whole reconstruction pathway and the three-channel colour scheme.

Usage
  python make_figure_3.py --outdir figures
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle, Patch

# Colours taken from the published figure so the replacement sits beside the
# unchanged figures without a visible style break.
GREEN = '#7cc47f'      # intra-protein channel
ORANGE = '#f0a04b'     # intra-ligand channel
BLUE = '#5b9bd5'       # inter-connection channel
PANEL_MAIN = '#eaf4ea'   # outer pipeline panel
PANEL_CAPS = '#dce9f7'   # high-level capsule layer panel
PANEL_RECON = '#fdf6e3'  # reconstruction pathway panel
BOX = '#ffffff'
LEARN = '#fffbe6'      # learned transformation, dashed outline
EDGE = '#4a4a4a'
TEXT = '#1a1a1a'
NEW = '#c8102e'        # marks the two boxes that changed


def style():
    plt.rcParams.update({
        'font.family': 'serif',
        'font.serif': ['DejaVu Serif', 'Times New Roman', 'Nimbus Roman'],
        'font.size': 7.2,
        'text.color': TEXT,
        'figure.dpi': 300, 'savefig.dpi': 300, 'savefig.bbox': 'tight',
    })


def panel(ax, x, y, w, h, fc, label=None, lw=0.8, ec='#b9c9b9', z=1):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle='round,pad=0.012,rounding_size=0.02',
                                facecolor=fc, edgecolor=ec, linewidth=lw,
                                zorder=z))
    if label:
        ax.text(x + w / 2, y + h - 0.022, label, ha='center', va='top',
                fontsize=7.6, zorder=z + 1)


def box(ax, x, y, w, h, text, fc=BOX, ec=EDGE, dashed=False, fs=6.6,
        z=3, bold=False, tc=None):
    ax.add_patch(FancyBboxPatch(
        (x, y), w, h, boxstyle='round,pad=0.008,rounding_size=0.012',
        facecolor=fc, edgecolor=ec, linewidth=1.1 if dashed else 0.8,
        linestyle=(0, (3, 2)) if dashed else '-', zorder=z))
    ax.text(x + w / 2, y + h / 2, text, ha='center', va='center',
            fontsize=fs, zorder=z + 1, linespacing=1.35,
            color=tc or TEXT,
            fontweight='bold' if bold else 'normal')


def arrow(ax, p, q, z=5, style='-|>', lw=0.9, color=EDGE, dashed=False):
    ax.add_patch(FancyArrowPatch(
        p, q, arrowstyle=style, mutation_scale=7, linewidth=lw,
        color=color, zorder=z, shrinkA=1, shrinkB=1,
        linestyle=(0, (2.5, 2)) if dashed else '-'))


def capsule_stack(ax, x, y, w, h, gap=0.006):
    """Three stacked channel blocks, the figure's visual motif."""
    for i, c in enumerate((BLUE, ORANGE, GREEN)):
        ax.add_patch(FancyBboxPatch(
            (x, y + i * (h / 3)), w, h / 3 - gap,
            boxstyle='round,pad=0.004,rounding_size=0.006',
            facecolor=c, edgecolor='white', linewidth=0.7, zorder=4))


def molecule(ax, cx, cy, r=0.052):
    rng = np.random.default_rng(3)
    pts = []
    for i in range(9):
        a = 2 * np.pi * i / 9 + rng.normal(0, 0.12)
        rr = r * (0.55 + 0.45 * rng.random())
        pts.append((cx + rr * np.cos(a) * 1.5, cy + rr * np.sin(a)))
    for i in range(len(pts)):
        for j in range(i + 1, len(pts)):
            if rng.random() < 0.32:
                ax.plot(*zip(pts[i], pts[j]), color='#9aa7b1',
                        linewidth=0.5, zorder=2)
    for i, (px, py) in enumerate(pts):
        ax.add_patch(Circle((px, py), 0.0085,
                            facecolor=[GREEN, ORANGE, BLUE][i % 3],
                            edgecolor='white', linewidth=0.5, zorder=3))


def build(outdir, annotate_changes=True):
    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    ax.set_xlim(0, 1); ax.set_ylim(0, 1); ax.axis('off')
    RED = NEW if annotate_changes else EDGE
    RFC = '#fdeaea' if annotate_changes else BOX

    # ============================================================ main row
    panel(ax, 0.010, 0.400, 0.980, 0.580, PANEL_MAIN)

    molecule(ax, 0.058, 0.790)
    ax.text(0.058, 0.690, 'Molecular\ninteraction graph', ha='center',
            va='top', fontsize=6.8)

    box(ax, 0.108, 0.735, 0.110, 0.130,
        'GNN encoder\n(GCN or GINE\nlayers)', fc=LEARN, dashed=True)
    arrow(ax, (0.100, 0.800), (0.108, 0.800))

    box(ax, 0.240, 0.735, 0.110, 0.130,
        'Primary capsules\n$K = 3$ channels', fc=BOX)
    ax.text(0.295, 0.722, r'$U \in \mathbb{R}^{N \times 3 \times r}$',
            ha='center', va='top', fontsize=6.3)
    arrow(ax, (0.218, 0.800), (0.240, 0.800))

    # ------------------------------------- high-level capsule layer panel
    panel(ax, 0.372, 0.432, 0.400, 0.520, PANEL_CAPS,
          label='High-level capsule layer\n(agreement routing)', ec='#a9c3e0')
    arrow(ax, (0.350, 0.800), (0.384, 0.800))

    bx, bw = 0.384, 0.196
    box(ax, bx, 0.740, bw, 0.090,
        'Vote transformation\n'
        r'$\hat{u}_k = W_k z_i,\; k \in \{P,L,I\}$',
        fc=LEARN, dashed=True, fs=6.3)

    box(ax, bx, 0.615, bw, 0.100,
        'Edge-type prior on initial\n'
        r'routing logits  $b^{(0)}=(2,2,4)$' '\n'
        'when interaction edges exist',
        fc=RFC, ec=RED, fs=6.1)
    arrow(ax, (bx + bw / 2, 0.740), (bx + bw / 2, 0.715))

    box(ax, bx, 0.462, bw, 0.128,
        'Agreement routing, 2 iterations\n'
        r'$c=\mathrm{softmax}(b)$' '\n'
        r'$s=\mathrm{squash}(\sum_i c_i \hat{u}_i)$' '\n'
        r'$b \leftarrow b + \hat{u}\cdot s$',
        fc=RFC, ec=RED, fs=6.1)
    arrow(ax, (bx + bw / 2, 0.615), (bx + bw / 2, 0.590))

    capsule_stack(ax, 0.618, 0.585, 0.044, 0.150)
    ax.text(0.640, 0.745, 'Graph-level\ncapsules', ha='center', va='bottom',
            fontsize=6.4)
    ax.text(0.640, 0.568, r'$H \in \mathbb{R}^{3 \times r}$', ha='center',
            va='top', fontsize=6.3)
    arrow(ax, (0.580, 0.526), (0.618, 0.628))

    capsule_stack(ax, 0.712, 0.585, 0.034, 0.150)
    ax.text(0.729, 0.745, 'Concatenated', ha='center', va='bottom',
            fontsize=6.4)
    ax.text(0.729, 0.568, r'$h_G \in \mathbb{R}^{3r}$', ha='center',
            va='top', fontsize=6.3)
    arrow(ax, (0.662, 0.660), (0.712, 0.660))

    box(ax, 0.808, 0.735, 0.108, 0.130, 'Prediction\nhead (MLP)',
        fc=LEARN, dashed=True)
    arrow(ax, (0.746, 0.660), (0.808, 0.770))
    ax.text(0.965, 0.800, r'$\hat{y}$', ha='center', va='center', fontsize=11)
    arrow(ax, (0.916, 0.800), (0.950, 0.800))

    # =================================================== reconstruction row
    panel(ax, 0.010, 0.030, 0.980, 0.330, PANEL_RECON, ec='#e3d9b8')
    ax.text(0.028, 0.338, 'Auxiliary node-feature reconstruction pathway '
                          '(third loss term)', ha='left', va='top',
            fontsize=7.0)

    ry, rh = 0.130, 0.120
    box(ax, 0.030, ry, 0.150, rh,
        'Node representation\n' r'$z_i \in \mathbb{R}^{d_h}$',
        fc=BOX, fs=6.3)
    ax.text(0.196, ry + rh / 2, r'$\oplus$', ha='center', va='center',
            fontsize=11)
    box(ax, 0.212, ry, 0.152, rh,
        'Graph capsule\n(broadcast)\n' r'$h_{G(i)} \in \mathbb{R}^{3r}$',
        fc=BOX, fs=6.3)

    arrow(ax, (0.150, 0.735), (0.110, 0.250), dashed=True)
    arrow(ax, (0.729, 0.585), (0.729, 0.300), dashed=True)
    arrow(ax, (0.729, 0.300), (0.300, 0.250), dashed=True)

    box(ax, 0.410, ry, 0.155, rh,
        'Shared node-wise\n' r'MLP decoder $\psi$' '\n'
        r'$d_h\!+\!3r \rightarrow 64 \rightarrow d$',
        fc=LEARN, dashed=True, fs=6.3)
    arrow(ax, (0.364, ry + rh / 2), (0.410, ry + rh / 2))

    box(ax, 0.600, ry, 0.135, rh,
        'Reconstructed\n' r'$\hat{x}_i \in \mathbb{R}^{d}$', fc=BOX, fs=6.3)
    arrow(ax, (0.565, ry + rh / 2), (0.600, ry + rh / 2))

    box(ax, 0.772, ry, 0.125, rh,
        'Original\n' r'$x_i \in \mathbb{R}^{d}$', fc=BOX, fs=6.3)
    ax.annotate('', xy=(0.772, ry + rh / 2), xytext=(0.735, ry + rh / 2),
                arrowprops=dict(arrowstyle='<|-|>', linestyle=(0, (2, 2)),
                                color=EDGE, linewidth=0.9, mutation_scale=7))
    ax.text(0.753, ry - 0.030, r'$\mathcal{L}_{\mathrm{recon}}$',
            ha='center', va='center', fontsize=7.2)
    ax.text(0.912, ry + rh / 2,
            'Only node attributes\nare reconstructed;\nadjacency is not a\n'
            'reconstruction target.', ha='left', va='center',
            fontsize=6.2, style='italic')

    # ------------------------------------------------------------- legend
    handles = [
        Patch(facecolor=GREEN, edgecolor='white', label='Intra-protein channel'),
        Patch(facecolor=ORANGE, edgecolor='white', label='Intra-ligand channel'),
        Patch(facecolor=BLUE, edgecolor='white', label='Inter-connection channel'),
        Patch(facecolor=LEARN, edgecolor=EDGE, linestyle=(0, (3, 2)),
              label='Learned transformation'),
        Patch(facecolor=BOX, edgecolor=EDGE, label='Representation (tensor)'),
    ]
    if annotate_changes:
        handles.append(Patch(facecolor=RFC, edgecolor=NEW,
                             label='Revised in this version'))
    ax.legend(handles=handles, loc='upper center',
              ncol=3 if annotate_changes else 5, frameon=False,
              bbox_to_anchor=(0.5, 0.030), fontsize=6.3, handlelength=1.3,
              columnspacing=1.2, handletextpad=0.5)

    os.makedirs(outdir, exist_ok=True)
    suffix = '_marked' if annotate_changes else ''
    for ext in ('pdf', 'png'):
        p = os.path.join(outdir, f'figure_03_architecture{suffix}.{ext}')
        fig.savefig(p)
        print(f"  wrote {p}")
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--outdir', default='figures')
    a = ap.parse_args()
    style()
    # two versions: one marking what changed, for the response letter, and a
    # clean one for the manuscript
    build(a.outdir, annotate_changes=True)
    build(a.outdir, annotate_changes=False)


if __name__ == '__main__':
    main()
