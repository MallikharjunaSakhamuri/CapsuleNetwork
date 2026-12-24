# results

Values behind the reported figures and tables. Per-complex predictions
(`*_predictions.csv`) and per-run summaries (`*_results.csv`) are written here
by the reproduction steps in the top-level README.

## Figure values

| File | Figures |
|---|---|
| `figures_5_6_values.csv` | Figures 5 and 6. RMSE and Pearson correlation for each model at each of the seven graph configurations, on both evaluation sets. |
| `figures_7_10_values.csv` | Figures 7 to 10. Routing coefficients per capsule channel with the corresponding RMSE and correlation. |
| `figures_11_12_values.csv` | Figures 11 and 12. Mean absolute error by ligand-similarity quintile with bootstrap intervals, quintile Tanimoto boundaries and complex counts. |

Figures 28 and 29 are ratios of the aggregate correlations in
`figures_5_6_values.csv`, so each vertex can be reproduced from that file by a
single division.

## Run records

| File | Contents |
|---|---|
| `immudecaps_seedsreal_PLI_results.csv` | ImmuDeCaps, seed 2024, PLI |
| `immudecaps_cr_seedsrealcr_PLI_results.csv` | ImmuDeCaps-CR, seed 2024, PLI |

One row per run, written by the training driver from the model and training
state rather than from constants. Each row carries the architecture and
optimiser settings, the trainable parameter count, the curvature weight, the
training-graph composition, the evaluation metrics on both sets, the selected
checkpoint and the epoch it came from, and the mean routing coefficient per
capsule channel with its standard deviation. The records for seeds 42 and 123
were overwritten during the original runs, as noted in Table A.2 of the
manuscript.

## Supplementary analysis files

These are the files cited in Appendix E of the manuscript. They carry the
bootstrap intervals, RMSE and Pearson correlation for every entry of
Table E.1, and the paired comparisons behind Tables 6 and 7.

| File | Contents |
|---|---|
| `groupwise_subgroup_metrics.csv` | MAE, RMSE, Pearson correlation and bootstrap MAE intervals for each model at each coverage level of the three overlap criteria, on both evaluation sets. The `Rp` column of Table 6 is the `unseen in training` level of the `Pfam family` stratum. |
| `groupwise_paired_differences.csv` | Per-complex paired differences in absolute error between model pairs within each subgroup, with bootstrap intervals, the fraction of complexes favouring the first model, and Wilcoxon signed-rank p-values. |
| `groupwise_family_breakdown.csv` | The same metrics resolved to individual Pfam accessions rather than pooled coverage levels. |

Levels are mutually exclusive within a criterion, while one complex may fall
at different levels under different criteria. The `seeds` column records how
many training runs contributed to each row.
