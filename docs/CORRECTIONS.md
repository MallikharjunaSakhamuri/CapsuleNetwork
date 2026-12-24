# Corrections and known defects

A complete list of what changed, including the changes that weakened or
withdrew a previous claim. Nothing here is corrected silently.

## Defects found in the code

**Edge features were empty.** The loader read an edge length from a key named
`length`; the graph-construction code writes `distance`. Edge attributes were
constant for almost every complex and the GINEConv edge pathway carried no
information. Fixed, with a health check that warns when a split contains
degenerate edge attributes. Every result reported in this revision was
produced after the fix.

**The reconstruction term was missing.** An intermediate refactor dropped the
auxiliary reconstruction decoder, reducing the three-term objective to two
terms. Restored; the trainable parameter count returns to 52,626 from the
reduced 41,217. Each loss term is now logged separately per epoch, with the
curvature term's share of the total objective.

**Checkpoint filenames collided.** Runs started within the same second wrote
to the same checkpoint path, so three configurations shared one file. The
filename now carries the run tag and the process identifier as well as the
timestamp. The affected runs were repeated.

## Claims withdrawn or weakened

**The Edge Utilisation diagnostic is redefined, not withdrawn.** Under the
previous clipped definition it reached its upper bound for three of the four
models on each evaluation set and could not distinguish the size of an
improvement. The clipping is removed from both ratio-based measures, which are
now reported as unbounded ratios against a marked unity reference, and each
ratio is formed once from the aggregate correlation of each configuration
rather than averaged over per-complex ratios. Unclipped, Edge Utilisation on
the 2016 Core Set is 1.201 for ImmuGraph, 1.228 for SynImmuGraph, 1.004 for
ImmuDeCaps-CR and 0.819 for ImmuDeCaps. It is reported as a measure of how far
a model's correlation depends on the presence of explicit interaction edges,
rather than as a quantity whose higher values are uniformly favourable. The
previously published values of 0.68 and 0.82 are superseded by this
computation.

**The claim that synthetic data harms the baseline is not supported.** Across
three matched seeds at PLI, SynImmuGraph is ahead of ImmuGraph in direction
on all four metrics, winning three of three seeds on three of them, but no
contrast is resolvable: every paired p exceeds 0.25. The honest description
is a small consistent improvement that this experiment cannot distinguish
from zero, and which does not close the gap to the capsule models. The
separation analysis points the same way: synthetic augmentation lowers the
baseline's scaffold-aligned representation structure from 0.0543 to 0.0081,
which is consistent with mild regularisation rather than induced bias.

**The overlap figures are corrected.** A 50-complex probe reported in an
earlier draft gave materially different numbers from the full run. The full
run gives, for the 249 core complexes, ligand-scaffold overlap with training
of 56.6 per cent, topology-scaffold overlap of 72.7 per cent and
protein-family overlap of 94.0 per cent; for the 3,232 holdout complexes,
30.0, 54.1 and 81.4 per cent. Complexes without a family annotation, 15 on
the core set and 259 on the holdout set, are counted as unannotated rather
than as either overlapping or not.
An earlier statement that the contamination is entirely protein-side is
withdrawn: it is substantial on both sides.

**Two cells of Table 4 were arithmetically impossible.** For a given Pearson
correlation, RMSE cannot fall below the standard deviation of the targets
times the square root of one minus the squared correlation. The core-set
cells for ImmuDeCaps and ImmuDeCaps-CR violated this; the implied target
standard deviations were 3.738 and 4.631, against 1.745 to 2.223 for every
other cell in the table. Those two cells are replaced with values recomputed
from the recorded per-complex predictions. The remaining thirty-eight cells,
including both holdout capsule cells, are internally consistent and are
unchanged.

## Figures regenerated

Figures 11, 12, 28 and 29 had been carried over unchanged from the first
revision despite the response letter stating they had been updated. That is
conceded. All four are regenerated from the current predictions, as are
Figures 5 to 10. Every figure script now writes the CSV of plotted values
alongside the figure, so no number exists only inside a PDF.

Figure 3 is redrawn. The prototype-capsule and contrastive-routing blocks
depicted an earlier design that was never built; they are replaced by the
edge-type prior on the initial routing logits and the agreement-routing
update. Its notation is aligned with the Methods in the same pass: the encoder
names GINEConv, which every reported run uses; the capsule channel count is M,
as in Section 4.2; the vote transformation is written u_{i,p} = W_p z_i; and
the initial logits (2, 2, 4) are labelled as the complete-graph case, since the
values depend on which edge types the graph contains. Every other element of
the figure was already correct and is unchanged.

## Analyses added

**Edge perturbation with controls.** Four conditions, including a
degree-matched random rewiring and a condition that holds the routing prior
fixed while removing interaction edges. The fixed-prior condition separates
the contribution of the interaction edges from that of the prior those edges
switch on; the two differ by less than 0.001 in RMSE, which establishes that
the prior
contributes nothing on its own.

**Post-hoc affine recalibration.** Fitted on validation data only. It leaves
Pearson correlation exactly invariant, which is the point: it addresses a
calibration defect without touching the ranking the correlation measures.

**Partition characterisation.** The construction of the splits is derived
from the data with a runs test and a permutation null, rather than described
from recollection.

**Subgroup error with paired contrasts.** Subgroup means alone cannot answer
whether the reported advantage is an artefact of training overlap, because
all models are evaluated on the same complexes. The analysis reports paired
per-complex differences within each overlap stratum, with bootstrap intervals
and a signed-rank test, and states explicitly where a stratum is too small to
resolve a difference of the size observed overall.

**Per-complex embeddings exported.** Capsule vectors, routing coefficients
and pooled embeddings for every evaluation complex, so that any claim about
what the capsules encode can be checked independently.

## Repository

The earlier release, `Dataset_Induced_Bias_Visuals.ipynb`, is superseded and
removed. It was an exploratory variant, was never updated to match the
reported experiments, and several of its figures were produced by code that
no longer exists. It should be disregarded in full.


## Added after the first draft of this document

**A training-composition confound was found and repaired.** The
seven-configuration grid trains the capsule models on real complexes only,
while the seed-replicate script passed `--synthetic`, so seeds 123 and 2024
of ImmuDeCaps and ImmuDeCaps-CR had trained on 18,624 graphs against 9,312
for seed 42. The three seeds were two configurations and no mean over them
was meaningful. The four replicates were rerun at the grid composition and
every artefact that consumed them was rebuilt. The baselines were never
affected: ImmuGraph is real only and SynImmuGraph real plus synthetic by
design.

**Run-to-run variation is reported as a limitation.** Two runs of the same
configuration at the same seed gave validation MSE of 2.147 and 2.492 and
stopped at epochs 92 and 41, a difference of 0.345. In RMSE the
corresponding spread reaches 0.15. Every headline number is therefore
reported with its three-seed standard deviation, and differences below that
spread are not interpreted.

**The baseline is capacity-adequate, not capacity-matched.** The
message-passing baselines carry 28,097 trainable parameters against 52,626
for the capsule models after the reconstruction decoder was restored. The
text no longer describes the comparison as parameter-matched, and
capacity-free attribution rests on the edge-perturbation analysis instead.
