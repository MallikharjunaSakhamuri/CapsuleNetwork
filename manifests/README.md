# manifests

The definitive record of partition membership for every complex, written by
`code/build_manifests.py`.

| File | Rows | Contents |
|---|---|---|
| `split_manifest_train.csv` | 9,662 | One row per listed identifier in the training partition |
| `split_manifest_validation.csv` | 903 | The validation partition |
| `split_manifest_core.csv` | 257 | The 2016 Core evaluation set |
| `split_manifest_holdout.csv` | 3,393 | The 2019 Holdout evaluation set |
| `split_manifest_summary.csv` | 4 | Listed, retained and excluded counts per partition |

Each row gives the PDB identifier, the partition, the measured affinity in pK
units, the node and edge counts of the constructed PLI graph, whether the
complex was retained for affinity prediction, and the reason for any
exclusion.

These files are the evidence behind Table 2 of the manuscript. The retained
counts are 9,312 of 9,662 for training, 871 of 903 for validation, 249 of 257
for the 2016 Core Set and 3,232 of 3,393 for the 2019 Holdout Set. Every one
of the 551 exclusions carries the reason `affinity missing`; no complex was
excluded for a graph-construction failure. The four partitions share no
identifier, which can be verified directly from the `PDB_ID` columns.

## synthetic_provenance.csv

One row per generated graph, 9,312 in total, written by the same script when a
synthetic graph directory is supplied with `--synth-root`. Each row gives the
synthetic identifier, whether that identifier corresponds to a real PDB entry,
the source file and whether it was readable, the node and edge counts, the
node-feature width, the mean degree, the graph combination and the
conditioning affinity in pK units.

Every row loaded successfully and carries 17-dimensional node features. No
identifier corresponds to a real PDB entry, so the set is generated rather
than augmented. Each identifier takes the form `<pdb_id>_synthetic`, and the
9,312 source identifiers are exactly the 9,312 retained training complexes,
one generated graph per source, which is the 1:1 ratio reported in Section 3.2.
The conditioning affinity on every row equals the measured affinity of its
source complex in `split_manifest_train.csv`.
