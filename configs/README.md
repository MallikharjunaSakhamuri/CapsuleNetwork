# configs

Run configuration is recorded in two places, both written by the training
driver rather than restated as constants, so a record cannot disagree with the
run that produced it.

**Per-run summary rows.** `code/immudecaps_capacity_v2.py` writes
`<prefix>_<configuration>_results.csv` with one row per run. Each row carries
the model, seed, graph configuration, trainable parameter count, convolution
type, whether edge attributes were used, batch size, optimiser and scheduler
descriptions, curvature weight and margins, curvature edges per batch,
reconstruction weight, training-graph composition, maximum epoch budget,
epochs actually run, early-stopping patience, best validation loss and best
epoch. These files belong in `results/`.

**Checkpoints.** The same record is embedded in each saved checkpoint
alongside the model state. Checkpoints are excluded from the repository by
`.gitignore` because of their size.

The invocation for every reported run is in `scripts/`, which carries the
convolution type, epoch budget, patience, seeds and graph configurations on
the command line.
