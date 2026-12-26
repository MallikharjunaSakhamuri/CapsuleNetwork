# Figure code, for local regeneration and restyling

Every replacement figure in the third revision, with the script that draws
it and the exact inputs that script needs. All of them are plain
matplotlib with no project imports except where noted, so they run locally
once the input files are beside them.

Every script also writes a values CSV holding the numbers it plotted. That
file is the one to keep: it allows the figure to be redrawn in any tool
without rerunning anything, and it is what goes in the supplementary
material so no plotted number exists only inside a PDF.

---

## What to copy off the pod

These are the only inputs the figure scripts need. All are small except
the prediction files.

| File | Size | Needed by |
|---|---|---|
| `*sweep*_results.csv` | tiny | Figures 5 to 10 |
| `*_PLI_seed*_core_predictions.csv` | ~10 KB each | Figures 11 to 13 |
| `*_PLI_seed*_holdout_predictions.csv` | ~120 KB each | Figures 11 to 13 |
| `bias_annotations.csv` | ~2 MB | Figures 11 to 14 |
| `perturbation_final.csv` | tiny | Figure 29 |
| `embeddings/*_embeddings.npz` | ~1 to 20 MB | Figure 14 |

From `/workspace/pdb_project`:

```bash
mkdir -p figure_inputs/embeddings
cp *sweep*_results.csv bias_annotations.csv perturbation_final.csv figure_inputs/
cp *_PLI_seed*_predictions.csv figure_inputs/
cp embeddings/*_embeddings.npz figure_inputs/embeddings/
tar czf figure_inputs.tar.gz figure_inputs
```

---

## The figures

| Figure | Script | Command |
|---|---|---|
| 3, architecture | `block_diagram/Figure_3_revised.pptx`, slide 2 | the published figure; `make_figure_3.py` is an earlier rendering kept for reference |
| 5, 6: performance across the seven graph configurations | `make_figures_5_6.py` | `python make_figures_5_6.py --results "*sweep*_results.csv" --style dual --outdir figures` |
| 7 to 10: routing distribution against performance | `make_figures_7_10.py` | `python make_figures_7_10.py --results "*sweep*_results.csv" --outdir figures` |
| 11, 12: error by ligand-similarity quintile | `make_figures_11_12.py` | `python make_figures_11_12.py --annotations bias_annotations.csv --outdir figures` |
| 13, 14, 15: dataset-composition charts for protein family, ligand frequency and scaffold type | no script in this release | Produced from the superseded notebook named above. The underlying composition is tabulated by `build_bias_annotations.py`. |
| 16 to 27: UMAP projections of the learned representations | `export_embeddings.py` | `python export_embeddings.py --split core --outdir embeddings` writes the embeddings the projections are drawn from. |
| 28, 29: architectural bias profiles | `make_figures_28_29.py` | `python make_figures_28_29.py --sweep "immudecaps_sweep_*_results.csv" --model ImmuDeCaps --outdir figures`. Each vertex is a ratio of the aggregate correlations in `results/figures_5_6_values.csv`. |

`groupwise_error_analysis.py` produces Tables 6, 7 and E.1 rather than a
figure, together with the three supplementary analysis files in `results/`:
`python groupwise_error_analysis.py --annotations bias_annotations.csv --outdir results`

`cluster_separation_metrics.py` computes the Silhouette and effective-rank
statistics reported in Appendix B. It also draws a representation-separation
figure that is not used in the manuscript.

Figures 11 to 13 select runs by filename. The defaults take the PLI sweep
and the repaired seed replicates. To change which runs enter a figure,
pass `--tag-prefixes` and `--exclude-tags`. Each script prints the run grid
it used before computing anything, and warns if a model has more than one
run at a seed.

---

## Dependencies

```
python >= 3.10
numpy pandas matplotlib scipy
rdkit          # Figures 11, 12 only, for the ligand fingerprints
scikit-learn   # Figure 14 only, for the silhouette
```

`groupwise_error_analysis.py` and `cluster_separation_metrics.py` are the
only two that also compute statistics; the rest only read and draw.

---

## One figure per file

Every script writes one plot per file. Figure 13 produces six:
`figure_13_<core|holdout>_<pfam_family|bemis_murcko_scaffold|generic_scaffold>`.
An earlier version drew them as panels of one figure; they are separate
because each is read on its own, because a shared y-axis across panels
hides that the two evaluation sets sit at different error levels, and
because six panels at journal column width leave the bars too narrow for
the hatching to read.

## Restyling

Each script has a `style()` function at the top holding the whole visual
specification: serif family, font sizes, axis and tick colours, grid
weight, DPI. Changing the look means editing that one function. The model
colours and hatches are in a `MODELS` list immediately below it, in the
order the models are drawn.

Three things in these figures are deliberate rather than stylistic, and
changing them changes what the figure claims:

**The padded secondary axis** in Figures 5 to 10. Matplotlib fits a second
axis to its data range exactly, which turns a spread of a few hundredths
into a dramatic zigzag. Both scripts pad it by 45 per cent of the data
range. Removing that padding will make small differences look large, and
the differences in question are smaller than the run-to-run variation.

**Rank-based quintiles** in Figures 11 and 12. Value-based quantile edges
collapse because 50 core complexes have a maximum Tanimoto of exactly
1.000, their ligand being an exact duplicate of a training ligand. The
binning is on the rank for that reason.

**The permutation null** drawn as a dashed reference line in Figure 14. A
silhouette is bounded and returns a value for any partition, including one
with no structure, so the null is what makes the bar interpretable. The
group count printed under each category matters for the same reason: the
scaffold category has two groups, which is why its silhouette is largest.

---

## A note on reading these figures

Run-to-run variation at a fixed seed was measured at 0.149 in RMSE and
0.345 in validation MSE. Figures 5 to 10 and 28 and 29 are single-seed.
Differences below that spread should not be read as real, whatever the
axis makes them look like. Figures 11 to 13 average three seeds and carry
bootstrap intervals; Figure 14 carries a subsampled interval and a
permutation null.
