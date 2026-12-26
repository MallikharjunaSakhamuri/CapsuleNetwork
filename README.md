# ImmuDeCaps

Capsule graph networks for robust protein-ligand interaction modelling.

This repository accompanies the third revision of the manuscript. It contains
the model implementations, the generator, the graph-construction code, every
evaluation and diagnostic script, the figure-generation scripts, the split
manifests, and one configuration record per reported run.

> **This repository supersedes the earlier code release.** An earlier
> notebook, `Dataset_Induced_Bias_Visuals.ipynb`, circulated with a previous
> revision. It was an exploratory variant, it was never updated to match the
> reported experiments, and several of its figures were produced by code that
> no longer exists. It has been removed and should be disregarded entirely.
> Nothing in it should be used to assess this submission.

---

## 1. Layout

| Directory | What is in it |
|---|---|
| `code/` | the implementations, data pipeline, evaluation and figure scripts that produced the results in the current revision |
| `legacy/` | the implementations that produced the original submission and the first two revisions, kept for provenance, with the two defects found in them documented in `legacy/README.md` |
| `examples/` | one complete complex, 1CSI, as the pipeline consumes it |
| `scripts/` | the shell drivers that run the experiments in order |
| `docs/` | the reviewer guide, the change log, the data description and the figure guide |
| `manifests/`, `configs/`, `results/` | populated by the reproduction steps |
| `tests/` | the perturbation self-test |

`code/` is flat and the module names are unchanged from the machine the
reported results were produced on, so the files there are the files that
produced the numbers. The grouping below is for reading, not a directory
layout.

**Read `legacy/README.md` before comparing the two lineages.** The legacy
implementations read the interatomic distance from an edge field named
`length` where the graph-construction code writes `distance`, so their
edge attributes were constant for almost every complex. One of them also
lacks the reconstruction decoder, giving a two-term objective where the
manuscript describes three. Both defects are disclosed in
`docs/CORRECTIONS.md`.

### Models and data generation

| File | Purpose |
|---|---|
| `immudecaps_capacity_v2.py` | ImmuDeCaps and ImmuDeCaps-CR. Encoder, edge-type-aware capsule layer, agreement routing, reconstruction decoder, curvature regulariser, training and evaluation loop. |
| `immugraph_matched_v2.py` | ImmuGraph and SynImmuGraph, the parameter-matched message-passing baselines. |
| `gan_conditional_wgan_gp.py` | The conditional WGAN-GP used to generate synthetic training complexes, with the auxiliary affinity regression head. |
| `build_graphs_from_pdb.py` | Graph construction from PDB structures and MOL2 ligands, producing the graph JSON files the models consume. |
| `gan_augmentation.ipynb` | Generation of the synthetic training complexes from a trained generator. |
| `pdbbind_cross_split_audit.py` | Cross-split audit of the dataset: duplicate identifiers, affinity coverage, and overlap between partitions. |

### Evaluation and diagnostics

| File | Answers |
|---|---|
| `edge_perturbation_eval.py` | Whether the interaction edges carry the signal. Four conditions, including a degree-matched random control and a fixed-prior condition. |
| `recalibrate_eval.py` | Post-hoc affine recalibration fitted on validation only. Leaves Pearson *r* exactly invariant. |
| `characterise_partitions.py` | How the train, validation, core and holdout partitions were actually constructed, derived from the data rather than from recollection. |
| `build_manifests.py` | The split manifests and the exclusion accounting. |
| `build_bias_annotations.py` | Pfam family assignment via the PDBe SIFTS API, and ligand scaffolds rebuilt from the ligand graph JSON. |
| `groupwise_error_analysis.py` | Subgroup error with uncertainty, and paired within-stratum model contrasts. |
| `export_embeddings.py` | Per-complex capsule vectors, routing coefficients and pooled embeddings. |
| `synthetic_quality_diagnostic.py` | Structural, affinity and conditional-fidelity comparison of generated against real complexes, and the check that no generated complex reproduces a real PDB entry. |

### Figures

| File | Figures |
|---|---|
| `block_diagram/Figure_3_revised.pptx` | Figure 3, the architecture diagram. Editable source; slide 2 is the published version. `make_figure_3.py` is an earlier rendering kept for reference. |
| `make_figures_5_6.py` | Figures 5 and 6, performance across the seven graph configurations. |
| `make_figures_7_10.py` | Figures 7 to 10, routing distribution against performance. |
| `make_figures_11_12.py` | Figures 11 and 12, error by ligand-similarity quintile. |
| `make_figures_28_29.py` | Figures 28 and 29, routing coefficients and the edge-perturbation result. |
| `cluster_separation_metrics.py` | Figure 14, separation of the learned representation by bias category, computed in the embedding space with a permutation null. |

Every figure script also writes the CSV of values behind the figure, named
`figures_<n>_<m>_values.csv`, so no plotted number exists only inside a PDF.

---

## 2. Environment

| Component | Version |
|---|---|
| Python | 3.12 |
| PyTorch | 2.8.0+cu129 |
| PyTorch Geometric | 2.8.1 |
| NumPy | 2.5.4 |
| pandas | 3.1.1 |
| SciPy | 1.18.1 |
| RDKit | 2026.9.3 |
| matplotlib | 3.10.8 |
| GPU | NVIDIA A40, 48 GB |
| DataLoader workers | 3 |

```bash
conda env create -f environment.yml
conda activate immudecaps-r3
```

The DataLoader worker count is part of the environment specification, not an
implementation detail. Data-loading order depends on it, so a run is
reproducible only at a fixed worker count for a given seed. Every reported
run used three workers.

---

## 3. Data

The repository contains code, manifests and configurations. It does not
contain the PDBbind structures, which are redistributed under their own
licence, or the generated synthetic complexes, which are large.

Expected layout:

```
<data root>/
  dataset/                       per-complex graph JSON
  pdb_ids_Affinity/
    training_set_with_affinity.csv
    validation_set_with_affinity.csv
    core_set_with_affinity.csv
    hold_out_set_with_affinity.csv
  synthetic/                     generated complexes, if used
```

`manifests/` lists every complex in every partition by PDB identifier,
together with the reason for each exclusion. Graph coverage of the retained
complexes is complete; all exclusions are missing affinity values.
`docs/DATA.md` describes the graph construction in full, including the
distance cut-offs, the treatment of hydrogens, and the fact that the
interaction subgraph carries its own copy of the protein and ligand atoms.

---

## 4. Reproducing the reported results

Order matters, because the graph cache is built once per training
composition and reused.

```bash
# 1. Manifests, partition characterisation, annotations. CPU only.
python code/build_manifests.py
python code/characterise_partitions.py
python code/build_bias_annotations.py          # needs network, for SIFTS

# 2. The seven-configuration grid, all four models, seed 42.
bash scripts/run_configuration_grid.sh

# 3. Perturbation, recalibration and the gamma sweep at seed 42.
bash scripts/run_all_evaluations.sh

# 4. Seed replicates at PLI, seeds 123 and 2024.
bash scripts/run_consistency.sh

# 5. The intermediate gamma settings at seeds 123 and 2024.
bash scripts/run_gamma_replication.sh

# 6. Figures. Each writes the CSV of its plotted values alongside it.
python code/make_figures_5_6.py   --results "*sweep*_results.csv" --style dual
python code/make_figures_7_10.py  --results "*sweep*_results.csv"
python code/make_figures_11_12.py --annotations bias_annotations.csv
python code/groupwise_error_analysis.py --annotations bias_annotations.csv
python code/cluster_separation_metrics.py --embeddings embeddings \
    --annotations bias_annotations.csv --split core
python code/make_figures_28_29.py --sweep "immudecaps_sweep_*_results.csv" \
    --model ImmuDeCaps --perturbation perturbation_final.csv
```

`scripts/run_seed_replicates.sh` is superseded by `run_consistency.sh` and
is kept only because it produced runs referred to in the response letter.
It trained the capsule models on real plus synthetic graphs where the grid
trains on real only; `run_consistency.sh` repairs that and rebuilds
everything downstream. See `docs/CORRECTIONS.md`.

Each shell driver writes a done-marker per step and skips completed steps
on restart, checks free disk before each step, and prints the runs it
selected. **Do not launch a driver twice.** They share one cache
directory, and concurrent copies will train the same configurations
against it. Check with `pgrep -af run_` rather than relaunching.

Run the self-test before relying on the perturbation result:

```bash
python tests/test_edge_perturbation.py
```

It builds graphs with known edge composition and asserts that each
perturbation condition removes exactly the edges it claims to, that
self-loops survive, and that the degree-matched control preserves the
degree sequence.

### Which runs enter which figure

Figures 11 to 13 select runs by parsing the model, tag, configuration and
seed out of each prediction filename. The defaults are the grid plus the
repaired replicates, which is the set reported in the manuscript. Each
script prints the run grid it used before computing anything and warns if
a model has more than one run at a seed. Read that grid: it is the only
check that a figure rests on the intended runs.

## 5. Configuration records

`configs/` holds one JSON per reported run. The fields are read from the
model and the training state at save time rather than written as constants,
so a configuration record cannot disagree with the run that produced it. Each
records input and hidden dimensionality, layer and capsule dimensions,
trainable parameter count, convolution type, readout, optimiser, learning
rate and schedule, batch size, configured epoch budget, epochs actually run,
early-stopping patience, best epoch, best validation loss, gamma,
lambda_recon, whether training graphs were real or real plus synthetic, and
whether validation was real only.

Checkpoint filenames carry the run tag and the process identifier as well as
the timestamp. An earlier version of the training script did not, and three
runs started in the same second overwrote one another's checkpoints. That
defect is fixed here and the affected runs were repeated.

---

## 6. Notes on correctness

Two defects were found while preparing this revision and are recorded here.

**Edge features.** The graph loader read an edge length from a key named
`length`, while the graph-construction code writes it as `distance`. Edge
attributes were therefore constant for almost every complex, and the
GINEConv edge pathway received no information. The loader now reads either
key and `report_edge_feature_health` raises a warning if more than a fifth of
graphs in any split have two or fewer distinct edge-attribute rows. All
results in this revision were produced after the fix.

**Reconstruction term.** An intermediate refactor of the training script
dropped the auxiliary reconstruction decoder, reducing the objective from
three terms to two. The decoder is restored and the trainable parameter count
is back to 52,626 from the reduced 41,217. The per-epoch log now prints each
loss term separately together with the curvature term's share of the total
objective, so the contribution of each term is auditable rather than assumed.

---

## 7. Mapping to the review

`docs/RESULTS_AND_CODE_MAP.md` maps each reviewer comment to the script, the
output file and the manuscript item that answers it.

## 8. Citation

See `CITATION.cff`.
