# block_diagram

Editable source for Figure 3, the ImmuDeCaps architecture diagram.

`Figure_3_revised.pptx` contains two slides.

| Slide | Status |
|---|---|
| 1 | Superseded. Retained as a record of the earlier notation. |
| 2 | **The figure as published.** This is the version reproduced in the manuscript. |

Slide 2 aligns the diagram's notation with the Methods: the encoder names
GINEConv, which every reported run uses; the capsule channel count is $M$,
as in Subsection 4.2; the vote transformation is written $u_{i,p} = W_p z_i$;
the high-level capsules are indexed by $p$; and the initial routing logits
$(2, 2, 4)$ are labelled as the complete-graph case, since the values depend
on which edge types a graph contains.

`code/make_figure_3.py` is an earlier rendering of the same diagram in
matplotlib, kept for reference. It is not the source of the published figure.
