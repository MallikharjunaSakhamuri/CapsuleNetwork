# Data and graph construction

Everything below is read from `code/build_graphs_from_pdb.py`, the script
that produced the `*_protein_graph.json`, `*_ligand_graph.json` and
`*_interaction_graph.json` files consumed by the models. It is a description
of what the code does, not of what it was intended to do.

## Source

PDBbind v2025. The repository does not redistribute the structures.

## Construction rules

| Item | Value |
|---|---|
| Protein atom source | `{pdb}_pocket.pdb` where present, otherwise `{pdb}_protein.pdb` |
| Records parsed | `ATOM` and `HETATM` |
| Hydrogens | retained exactly as present in the source file, no filtering |
| Element assignment | PDB columns 77 to 78, falling back to the alphabetic characters of the atom name |
| Intra-protein edges | every pair of protein atoms at Euclidean distance <= 4.5 A |
| Ligand atom source | `{pdb}_ligand.mol2`, `@<TRIPOS>ATOM` |
| Ligand element | SYBYL atom type truncated at the first period, for example `C.ar` to `C` |
| Intra-ligand edges | the covalent bonds in `@<TRIPOS>BOND`, not a distance rule |
| Interaction edges | every protein-ligand atom pair at distance <= 5.0 A |
| Exclusion | a complex is discarded if it yields no protein atoms or no ligand atoms |

Ligand connectivity is chemical rather than geometric. The interatomic
distance is retained as an edge feature in all three subgraphs.

## Node duplication across subgraphs

The interaction subgraph is built as a fresh node list containing all protein
atoms followed by all ligand atoms. The three subgraphs are merged by
concatenating node features and offsetting edge indices by the running node
count, so node identities stay disjoint.

An atom therefore appears as two distinct nodes in the merged graph: once in
its own molecular subgraph and once in the interaction subgraph. This is
deliberate. It is what keeps the three aggregation channels of the capsule
layer structurally separate. It is stated here because it is a property of
the representation that a reader must know in order to interpret node counts,
degree statistics and the routing coefficients correctly.

The interaction subgraph contains only inter-molecular edges. No
intra-protein or intra-ligand edges are created within it.

## Symmetrisation and self-loops

Edge lists are symmetrised explicitly, with edge features and edge-type
labels duplicated alongside each reversed edge, so the counts of edges, edge
features and edge-type labels cannot diverge. Self-loops are then added to
every node and typed according to the subgraph the node belongs to.

Self-loops are never removed by any perturbation condition in
`edge_perturbation_eval.py`. Removing them would change the message-passing
update itself and would confound the quantity being measured.

## Edge features

Edge features are three-dimensional. One component is the interatomic
distance, read from the `distance` key of the graph JSON.

An earlier version of the loader read this from a key named `length`, which
the construction code does not write. Edge attributes were consequently
constant for almost every complex and the GINEConv edge pathway received no
information. The loader now accepts either key, and
`report_edge_feature_health` warns when more than a fifth of graphs in a
split have two or fewer distinct edge-attribute rows. Every result in this
revision was produced after the fix, and the health check reports no
degenerate graphs.

## Partitions

Partition membership is listed per complex in `manifests/`. The partitions
were characterised from the data rather than from recollection, by
`code/characterise_partitions.py`, which applies a runs test and a
permutation null to the identifier ordering to establish how the splits were
in fact produced.

All exclusions are complexes with a missing affinity value. Graph coverage of
the retained complexes is complete.

## Annotations

`code/build_bias_annotations.py` writes `bias_annotations.csv`, with, for
each complex, the partition, the Pfam accession of the protein chain obtained
from the PDBe SIFTS API, the ligand SMILES, the Bemis-Murcko scaffold and the
generic topology-only scaffold.

Ligand structures are reconstructed from `*_ligand_graph.json` because the
MOL2 files are not available alongside the graph JSON in the evaluation
environment. Bond orders are mapped from the recorded bond types. Where a
Bemis-Murcko scaffold cannot be derived, the generic scaffold is used and the
fallback is recorded in the output.

API responses are cached, so the script is re-runnable without repeating
network calls.
