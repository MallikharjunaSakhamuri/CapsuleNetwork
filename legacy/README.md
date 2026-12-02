# Legacy implementations

The code in this directory produced the results in the original
submission and the first two revisions. It is kept for provenance. **It is
not the code that produced the results in the current revision**, which is
in `code/`.

Two defects were found in this lineage while preparing the third revision.
Both are disclosed in the response to the reviewers and in
`docs/CORRECTIONS.md`, and both are visible in these files, which is why
they are published rather than removed.

**The edge-length key.** Every file here reads the interatomic distance
from an edge attribute named `length`:

```python
ed['length']
```

The graph-construction code writes that field as `distance`. Edge
attributes were therefore constant for almost every complex, and the
GINEConv edge pathway carried no information. The current implementation
accepts either key and warns when a split contains degenerate edge
attributes.

**The reconstruction decoder.** `immudecaps_cr_rerun_v01.py` contains the
curvature regulariser but no reconstruction decoder, so its objective has
two terms where the manuscript describes three. The decoder is present in
`immudecaps_as_submitted.py` and `immudecaps_cr_revision.py` and is
restored in the current implementation, where the trainable parameter
count returns to 52,626 from the reduced 41,217.

## Contents

| File | What it is |
|---|---|
| `immudecaps_as_submitted.py` | ImmuDeCaps as originally submitted. Reconstruction decoder present, no curvature term. |
| `immudecaps_cr_revision.py` | ImmuDeCaps-CR. Adds the curvature regulariser; `GAMMA = 0.0` recovers plain ImmuDeCaps. |
| `immudecaps_cr_rerun_v01.py` | A later rerun variant. Curvature present, reconstruction decoder absent. See above. |
| `immugraph_as_submitted.py` | ImmuGraph, the message-passing baseline (`SimpleMPNN`). |
| `gine_baseline.py` | A stronger GINE baseline (`StrongGINEBaseline`) used during development. |
| `SynImmuGraph.ipynb` | ImmuGraph trained with the generated complexes added. |
| `generator_versions/gan_wgan_gp_v1..v5.py` | Successive versions of the conditional WGAN-GP. v5 is the one described in the Methods and copied to `code/gan_conditional_wgan_gp.py`. |

## Which file corresponds to which reported result

The current revision's results come from `code/immudecaps_capacity_v2.py`
and `code/immugraph_matched_v2.py`, not from this directory. Results in
the original submission and in revisions 1 and 2 come from the files here.
Where the two disagree, the response to the reviewers states which is
reported and why.
