# Example complex

One complete complex, 1CSI, as the pipeline consumes it. Enough to run
`code/build_graphs_from_pdb.py` and inspect its output without the full
PDBbind download.

| File | What it is |
|---|---|
| `1csi_protein.mol2` | protein structure |
| `1csi_ligand.mol2` | ligand structure |
| `1csi_interaction_graph.json` | the interaction subgraph the construction code produces |

The JSON shows the field names the loader expects, including `distance`
for the interatomic distance on each edge. The legacy implementations read
that field as `length`, which is the defect described in `legacy/README.md`.
