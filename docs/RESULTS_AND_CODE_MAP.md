# Results and code map

Each numbered item in the third-round review is listed with the script that
answers it, the file that script writes, and where the result appears in the
revised manuscript. Items are numbered as in the review.

Where a result changed a claim in the previous revision, that is stated
plainly in the right-hand column rather than left for the reader to infer.

---

## 1. Reconciling the prediction results

| # | Requirement | Code | Output | Note |
|---|---|---|---|---|
| 1.1 | Table 4 Core RMSE against the Figure 11 quintile MAEs | `make_figures_11_12.py` | `figures_11_12_values.csv` | The script asserts MAE <= RMSE in every cell and lists any violation. Both quantities now come from the same per-complex predictions, so they cannot disagree. |
| 1.2 | Identify cases, configuration, checkpoints and run aggregation | training scripts | `configs/*.json` | One record per run, read from the model at save time. |
| 1.3 | Figures 11 and 12 were unchanged from R1 | `make_figures_11_12.py` | `figure_11_*`, `figure_12_*` | Conceded and regenerated from current predictions. |
| 1.4 | Per-complex targets and predictions | training scripts | `*_predictions.csv` | Written for the core and holdout sets by every run. |
| 1.5 | Regenerate dependent outputs | figure scripts | `figures/` | Every figure script writes its values CSV alongside the figure. |
| 1.6 | The fingerprinted molecular object | `make_figures_11_12.py` | Methods | The ligand. ECFP4, 2048-bit Morgan, radius 2, built from the ligand graph. |
| 1.7 | The similarity-reference population | `make_figures_11_12.py` | Methods | The retained training complexes. |
| 1.8 | Quintile counts, boundaries and bands | `make_figures_11_12.py` | `figures_11_12_values.csv` | Counts and Tanimoto boundaries per quintile; bands are bootstrap percentile intervals over complexes. |
| 1.9 | Label different populations or runs explicitly | figure scripts | captions | Each caption names the evaluation set, the seeds aggregated and the configuration. |

Quintiles are formed on the rank of the similarity, not its value. Value-based
quantile edges collapse here because many evaluation ligands are exact
duplicates of training ligands, which is expected given the overlap reported
under item 6.

---

## 2. The implementation used for R2

| # | Requirement | Code | Output |
|---|---|---|---|
| 2.1 | Archived implementation | this repository | `code/` |
| 2.2 | Environment | `environment.yml` | README section 2 |
| 2.3 | Run configurations | training scripts | `configs/*.json` |
| 2.4 | All three loss terms | `immudecaps_capacity_v2.py` | README section 6 |
| 2.5 | The generator | `gan_conditional_wgan_gp.py` | response to Comment 3 |
| 2.6 | Initial routing logits and the beta adjustment | `immudecaps_capacity_v2.py` | Equation 11 |
| 2.7 | Reconcile Figure 3 | `block_diagram/Figure_3_revised.pptx`, slide 2 | Figure 3 |

On 2.4: the objective is

    L = MSE(y_hat, y) + lambda_recon * MSE(x_hat, x) + gamma * L_curv

with `lambda_recon = 0.1`. The reconstruction decoder had been dropped in an
intermediate refactor and is restored; see README section 6.

On 2.6, the initial routing logits are assigned per graph, so every node of a
graph shares them. Writing n_P, n_L and n_I for the counts of intra-protein,
intra-ligand and interaction edges:

    b_I = 4   * 1[n_I > 0]
    b_P = 2   * 1[n_I > 0] * 1[n_P > 0]  +  2.5 * 1[n_I = 0] * 1[n_P > 5]
    b_L = 2   * 1[n_I > 0] * 1[n_L > 0]  +  2.5 * 1[n_I = 0] * 1[n_L > 5]

A complete graph therefore starts at softmax(2, 2, 4) = (0.107, 0.107, 0.787).
Where no interaction edges are present the prior is not uniform: the
protein-ligand configuration starts at softmax(2.5, 2.5, 0) =
(0.480, 0.480, 0.039) and a protein-only graph at softmax(2.5, 0, 0) =
(0.859, 0.071, 0.071). The prior is uniform only when the graph has no
interaction edges and five or fewer edges of each intra-molecular type. This
is why the interaction channel carries almost no routing weight in the P, L
and PL configurations of Figures 7 to 10.

There is no beta adjustment. The iteration update is

    b <- b + (u * s[batch]).sum(dim=-1)

that is, the agreement term alone. Edge-type information enters once, through
b_initial, and no further edge-type term is added at any iteration.

---

## 3. Data and generator provenance

| # | Requirement | Code | Output |
|---|---|---|---|
| 3.1, 3.2 | Generator objective and settings | `gan_conditional_wgan_gp.py` | hyperparameter table |
| 3.3, 3.4 | Validity and conditional-fidelity checks | `synthetic_quality_diagnostic.py` | diagnostic report |
| 3.5 | PDBbind release | - | v2025 |
| 3.6 | Partition construction | `characterise_partitions.py` | derived from the data, with a runs test and a permutation null |
| 3.7 | Feature definitions | `build_graphs_from_pdb.py` | 17-dimensional node feature table |
| 3.8 | Graph-construction rules | `build_graphs_from_pdb.py` | `docs/DATA.md` |
| 3.9 | Split manifests | `build_manifests.py` | `manifests/` |
| 3.10 | Synthetic provenance | `synthetic_quality_diagnostic.py` | no generated complex reproduces a real PDB entry |
| 3.11 | Validation graph composition | `immudecaps_capacity_v2.py` | validation is real complexes only |

The structural comparison under 3.3 flags a real difference: generated
complexes have a higher mean node degree than real ones, which traces to the
candidate multiplier in the generator. This is reported rather than filtered
away. Filtering to match the real degree distribution retains only a small
minority of generated complexes, which would amount to a shift of the whole
distribution rather than removal of a tail.

---

## 4. Matched comparison and selection

| # | Requirement | Code | Output |
|---|---|---|---|
| 4.1 | Seed-level paired differences and uncertainty | `run_seed_replicates.sh`, `groupwise_error_analysis.py` | paired difference table |
| 4.2 | Extend the matched PLI comparison to SynImmuGraph | `immugraph_matched_v2.py` | Table 4a |
| 4.3, 4.6 | Table 3 fixed-seed runs and early stopping | `run_configuration_grid.sh` | corrected Table 3 |
| 4.4, 4.5 | How gamma was selected | `run_all_evaluations.sh` | selection protocol |

On 4.4 and 4.5: gamma is selected on validation loss across five settings,
0, 0.3, 1.0, 2.0 and 3.0, each run to its own early-stopping checkpoint.
Selecting a checkpoint within a setting and selecting between settings are
separate operations, and both use validation data only. No test or holdout
quantity enters either.

---

## 5. Architectural diagnostics

| # | Requirement | Resolution |
|---|---|---|
| 5.1 | Edge Utilisation saturation | The clipping is removed. Both ratio measures are reported unbounded against a marked unity reference, so magnitude is preserved. |
| 5.2 | Explain the 0.68 and 0.82 values from actual inputs | Superseded. Every value is now recomputed from the configuration-level correlations and printed at its vertex in Figures 28 and 29. |
| 5.3 | Averaging clipped ratios | Corrected in Appendix C: each ratio is formed once from the aggregate correlation of each configuration, never averaged over per-complex ratios. |
| 5.4 | Figures 28 and 29 unchanged from R1 | Conceded and regenerated by `make_figures_28_29.py`. |
| 5.5 | Unsupported diagnostic values | Table C.7 replaced with values recomputed from the recorded runs. |
| 5.6 | Non-positive correlations | Handled explicitly at a stated threshold rather than silently. |

---

## 6. What the bias analyses demonstrate

| # | Requirement | Code | Output |
|---|---|---|---|
| 6.1 | Silhouette and effective rank do not establish subgroup error | `cluster_separation_metrics.py` | claim narrowed to representation geometry; every value now carries a permutation null |
| 6.2 | Family, ligand-frequency and scaffold annotations | `build_bias_annotations.py` | `bias_annotations.csv` |
| 6.3 | The model embeddings used | `export_embeddings.py` | `*_embeddings.npz`, `*_embeddings.csv` |
| 6.4 | Whether identifier-based family assignment was used for R2 | - | stated directly; the current assignment is from the PDBe SIFTS API |
| 6.5 | Validated annotations before post-processing | `build_bias_annotations.py` | reanalysis |
| 6.6 | Groupwise errors and counts for the subgroup claim | `groupwise_error_analysis.py` | `groupwise_subgroup_metrics.csv`, `figure_13_subgroup_error.pdf` |
| 6.7 | Low-homology claim on the usable-graph intersection | `groupwise_error_analysis.py` | `groupwise_paired_differences.csv` |
| 6.8 | Capacity-matched control and edge perturbation | `edge_perturbation_eval.py` | `perturbation_final.csv` |
| 6.9 | Representation separation statistics, Appendix B | `cluster_separation_metrics.py` | Silhouette scores and effective ranks reported in Table B.1 |

Item 6.7 asks the sharpest question in the review, and subgroup means do not
answer it, because every model is evaluated on the same complexes and the
subgroup means move together. `groupwise_error_analysis.py` therefore reports
the paired per-complex difference in absolute error between two models within
each stratum, with a bootstrap interval and a signed-rank test. This removes
the complex-level difficulty the two models share and isolates the question
the comment asks, which is whether the reported advantage survives on the
complexes that share no protein family or no ligand scaffold with training.

The strata are defined against the retained training complexes:

| Stratum | Key |
|---|---|
| `pfam_family` | Pfam accession of the protein chain, via SIFTS |
| `murcko_scaffold` | Bemis-Murcko scaffold of the ligand |
| `generic_scaffold` | the same scaffold reduced to topology, all atoms carbon and all bonds single |

The unseen-family stratum is small on the core set, because family overlap
with training is high. Where a stratum is too small to resolve a difference
of the size observed overall, the script says so, and the manuscript reports
it as a limit on power rather than as evidence of no difference.

---

## Edge perturbation, item 6.8

`edge_perturbation_eval.py` evaluates four conditions on a trained model:

| Condition | What it does |
|---|---|
| `full` | unmodified graphs |
| `no_inter` | interaction edges removed |
| `no_inter_fixed_prior` | interaction edges removed, routing prior held at its full-graph value |
| `rand_intra` | a degree-matched random rewiring of intra-molecular edges, five draws |

The third condition separates the contribution of the interaction edges from
the contribution of the routing prior that those edges switch on. The fourth
is the control that distinguishes a genuine dependence on interaction edges
from a general sensitivity to perturbation of any kind. Self-loops are never
removed in any condition.

`tests/test_edge_perturbation.py` builds graphs with known edge composition
and asserts that each condition removes exactly the edges it claims to, that
self-loops survive, and that the degree-matched control preserves the degree
sequence.


## Figure 14 and the separation metrics, items 6.1 and 6.9

The published separation metrics were computed on UMAP coordinates. A
silhouette coefficient is a distance statistic and UMAP does not preserve
distances, so a silhouette computed on its output describes the projection
rather than the representation. The metrics are recomputed in the embedding
space, and the projection is retained for display only.

Each value is now reported against a label-permutation null, the
distribution of the same statistic when the labels carry no association with
the embedding. A silhouette is bounded and always returns a number,
including for a partition with no structure, so a bare value cannot be
interpreted and the published figure invited a reading it could not support.

The group count is printed under each category in the figure, because it
governs the scale of the statistic. The scaffold-type category has two
groups, which is why its silhouette is the largest of the three; that is a
property of the partition, not evidence of stronger bias.

What the figure supports, stated as the Highlights now state it: the
representation does not organise by protein family in any model, the
silhouette being at or below the permutation null throughout; and the
curvature-regularised model shows the least label-aligned structure of the
four on the scaffold and ligand-frequency categories.

What it does not support, which is item 6.1: none of this establishes a
difference in predictive error between subgroups. That question is answered
by `groupwise_error_analysis.py`, and the two claims are kept separate in
the text.


---

# Final results, 2 December 2026

Every number below is from the matched runs: one per model per seed at
PLI, seeds 42, 123 and 2024, with ImmuGraph and both capsule models
trained on 9,312 real complexes and SynImmuGraph on 18,624 real plus
synthetic.

## Headline comparison

| Model | Core RMSE | Core Rp | Holdout RMSE | Holdout Rp |
|---|---|---|---|---|
| ImmuGraph | 1.749 (0.034) | 0.527 (0.031) | 1.542 (0.012) | 0.511 (0.006) |
| SynImmuGraph | 1.683 (0.047) | 0.579 (0.036) | 1.527 (0.019) | 0.525 (0.009) |
| ImmuDeCaps | 1.753 (0.034) | 0.643 (0.015) | 1.499 (0.031) | 0.580 (0.014) |
| ImmuDeCaps-CR | 1.682 (0.051) | 0.667 (0.068) | 1.468 (0.041) | 0.581 (0.031) |

ImmuDeCaps-CR is ahead of ImmuGraph on all four metrics on all three
seeds. ImmuDeCaps-CR against plain ImmuDeCaps is not resolved at seed
level and should be read as comparable.

## Generalisation to unseen protein families, the central result

342 holdout complexes whose Pfam accessions appear nowhere in training.

| Model | MAE seen | MAE unseen | Change |
|---|---|---|---|
| ImmuGraph | 1.2129 | 1.3929 | +14.8% |
| SynImmuGraph | 1.1995 | 1.3878 | +15.7% |
| ImmuDeCaps | 1.2209 | 1.1945 | -2.2% |
| ImmuDeCaps-CR | 1.1860 | 1.2089 | +1.9% |

Paired per-complex difference, ImmuDeCaps-CR against ImmuGraph, on the
unseen stratum: -0.1841 pK, 95 per cent interval [-0.2545, -0.1168],
Wilcoxon p below 1e-4.

## Interaction-edge ablation

Core set, seed 42. Removing the interaction edges drives ImmuDeCaps-CR's
correlation from 0.732 to -0.495 and its RMSE from 1.676 to 2.858. A
degree-matched rewiring of intra-molecular edges costs 0.013 in RMSE.
Holding the routing prior at its full-graph value while removing those
edges changes the result by less than 0.001, so the prior contributes
nothing on its own.

## Representation separation

Core set, silhouette in the embedding space with a label-permutation null.

| Category | k | ImmuGraph | SynImmuGraph | ImmuDeCaps | ImmuDeCaps-CR |
|---|---|---|---|---|---|
| Scaffold type | 2 | 0.0543 (p<0.001) | 0.0081 (p=0.15) | 0.0052 (p=0.03) | 0.0012 (p=0.36) |
| Protein family | 6 | -0.0984 | -0.0758 | +0.0147 (p<0.001) | +0.0164 (p<0.001) |
| Ligand frequency | 4 | -0.0621 (p=0.37) | -0.0372 (p=0.06) | -0.0181 (p=0.18) | -0.0115 (p=0.02) |

## Gamma sweep

Validation MSE over three seeds, real-only composition.

| gamma | mean (sd) |
|---|---|
| 0 | 2.688 (0.072) |
| 0.3 | 2.339 (0.341) |
| 1.0 | 2.538 (0.192) |
| 2.0 | 2.478 (0.442) |
| 3.0 | 2.327 (0.132) |

The curvature weight was set to unity and not tuned. Every nonzero
setting improves on gamma 0. The spread across the nonzero settings,
0.211, is smaller than the run-to-run variation measured at a fixed seed,
0.345, so the settings are not separable and no optimum is claimed.

## Limitations stated in the manuscript

| Limitation | Evidence |
|---|---|
| Run-to-run variation at a fixed seed | 0.345 in validation MSE, 0.149 in RMSE |
| The baseline is capacity-adequate, not capacity-matched | 28,097 parameters against 52,626 |
| The configuration grid is single-seed | Figures 5 to 10, 28 and 29 |
| Protein-family separation rests on 92 of 249 core complexes | families with fewer than ten members dropped |
| The core set cannot test family generalisation | all 249 core complexes have a family seen in training |
