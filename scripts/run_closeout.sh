#!/usr/bin/env bash
# The final run. Everything remaining, in the order that builds the PLI
# cache exactly once.
#
#   nohup bash run_closeout_v2.sh > logs/closeout.log 2>&1 &
#   tail -f logs/closeout.log
#
# Why this exists. The early-stopping criterion in the trainer is the
# validation MSE, not the three-term objective, so it is common to every
# gamma and the gamma settings are directly comparable on it. On that
# criterion the selected setting is gamma 3.0 (validation MSE 2.1062),
# not the gamma 1.0 the manuscript reports (2.4608). ImmuDeCaps-CR must
# therefore be reported at gamma 3.0, and it needs three seeds there, of
# which only seed 42 exists.
#
# The corrected runs are tagged "crfinal". The gamma 1.0 runs stay on disk
# and are reported as part of the gamma sweep, but are excluded from the
# matched comparison by tag so the seed grid stays one run per model per
# seed.
#
#  Step 1  CR at gamma 3.0, seed 42, alone, builds the cache    ~2 h
#  Step 2  CR at gamma 3.0, seeds 123 and 2024, in parallel     ~80 min
#  Step 3  gamma selection on validation MSE                    ~5 min
#  Step 4  recalibration across the matched twelve checkpoints  ~10 min
#  Step 5  per-complex embeddings export                        ~10 min
#  Step 6  Figure 14, representation separation                 ~2 min
#  Step 7  Figures 11 to 13 and the subgroup analysis, rebuilt  ~3 min
#
# Restartable: a done-marker per step, so a restart repeats nothing.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$REPO/code:${PYTHONPATH:-}"
PATH_CODE="$REPO/code"
cd "${IMMUDECAPS_WORKDIR:-$REPO}" || exit 1
mkdir -p logs .done figures embeddings cache_closeout

MIN_FREE_MB=6144
stamp () { date +%H:%M:%S; }
free_mb () { df -Pm / | awk 'NR==2 {print $4}'; }

guard () {
  local d; d=$(free_mb)
  if [ "$d" -lt "$MIN_FREE_MB" ]; then
    echo "$(stamp) ABORT: ${d} MB free, need ${MIN_FREE_MB}. Finished steps are kept."
    exit 1
  fi
}

run () {
  local m="$1"; shift
  if [ -f ".done/$m" ]; then echo "$(stamp)   skip $m"; return 0; fi
  guard
  echo "$(stamp)   start $m  (disk $(free_mb) MB)"
  if "$@" > "logs/$m.log" 2>&1; then
    touch ".done/$m"; echo "$(stamp)   done  $m"
  else
    echo "$(stamp)   FAILED $m"; tail -n 15 "logs/$m.log"
  fi
}

CR=(python "$PATH_CODE/immudecaps_capacity_v2.py" --combination PLI --synthetic
    --conv gine --readout caps_pool --hidden 64 --layers 2
    --capsule-dim 32 --workers 3 --epochs 150 --patience 25
    --gamma 3.0 --cache cache_closeout)

echo "$(stamp) final run starting (disk $(free_mb) MB)"
guard

# ------------------------------------------------------------------ step 1
echo "$(stamp) step 1: ImmuDeCaps-CR gamma 3.0 seed 42, builds the PLI cache"
run "crfinal_s42" "${CR[@]}" --seeds 42 --tag crfinal

# ------------------------------------------------------------------ step 2
echo "$(stamp) step 2: seeds 123 and 2024 in parallel, cache hits"
run "crfinal_s123"  "${CR[@]}" --seeds 123  --tag crfinal &
run "crfinal_s2024" "${CR[@]}" --seeds 2024 --tag crfinal &
wait
grep -H "Core \|Holdout " logs/crfinal_s*.log 2>/dev/null | tail -12

# ------------------------------------------------------------------ step 3
echo "$(stamp) step 3: gamma selection on validation MSE"
run "gamma_sel" python "$PATH_CODE/gamma_selection_eval.py" \
    --checkpoint-glob 'saved_models/ImmuDeCaps*/best_*_PLI_*.pth' \
    --cache cache_closeout --out gamma_selection.csv
grep -A30 "Minimum validation MSE per gamma" logs/gamma_sel.log 2>/dev/null

# ------------------------------------------------------------------ step 4
# The matched twelve: one run per model per seed, with ImmuDeCaps-CR taken
# at its selected gamma.
echo "$(stamp) step 4: recalibration across the matched twelve"
RECAL=()
for g in 'saved_models/ImmuDeCaps/best_ImmuDeCaps_PLI_seed*_*_sweep_*.pth' \
         'saved_models/ImmuDeCaps/best_ImmuDeCaps_PLI_seed*_*_seeds_*.pth' \
         'saved_models/ImmuDeCaps-CR/best_ImmuDeCaps-CR_PLI_seed*_*_crfinal_*.pth' \
         'saved_models/ImmuGraph/best_ImmuGraph_PLI_seed*_*_sweepPLI_*.pth' \
         'saved_models/ImmuGraph/best_ImmuGraph_PLI_seed*_*_seedsbase_*.pth' \
         'saved_models/SynImmuGraph/best_SynImmuGraph_PLI_seed*_*_sweepsynPLI_*.pth' \
         'saved_models/SynImmuGraph/best_SynImmuGraph_PLI_seed*_*_seedssyn_*.pth'; do
  for f in $g; do [ -e "$f" ] && RECAL+=(--checkpoint "$f"); done
done
echo "    ${#RECAL[@]} arguments, expect 24, that is 12 checkpoints"
if [ ${#RECAL[@]} -gt 0 ]; then
  run "recal_seeds" python "$PATH_CODE/recalibrate_eval.py" "${RECAL[@]}" \
      --cache cache_closeout --batch 32 --workers 0 \
      --out recalibration_all_seeds.csv
fi

# ------------------------------------------------------------------ step 5
pick () { ls -t saved_models/"$1"/best_"$1"_PLI_seed42_*"$2"*.pth 2>/dev/null | head -1; }
CAPS_CK=$(pick ImmuDeCaps _sweep_)
CR_CK=$(pick ImmuDeCaps-CR _crfinal_)
BASE_CK=$(pick ImmuGraph _sweepPLI_)
SYN_CK=$(pick SynImmuGraph _sweepsynPLI_)
echo "$(stamp) step 5: checkpoints for the embedding export"
for v in "$CAPS_CK" "$CR_CK" "$BASE_CK" "$SYN_CK"; do echo "    ${v:-NOT FOUND}"; done
EMB=()
for c in "$CAPS_CK" "$CR_CK" "$BASE_CK" "$SYN_CK"; do
  [ -n "$c" ] && EMB+=(--checkpoint "$c")
done
if [ ${#EMB[@]} -gt 0 ]; then
  run "embeddings" python "$PATH_CODE/export_embeddings.py" "${EMB[@]}" \
      --cache cache_closeout --combination PLI --splits core,holdout \
      --batch 32 --workers 0 --out embeddings
fi

# ------------------------------------------------------------------ step 6
echo "$(stamp) step 6: Figure 14"
run "figure_14" python "$PATH_CODE/cluster_separation_metrics.py" \
    --embeddings embeddings --annotations bias_annotations.csv \
    --split core --outdir figures

# ------------------------------------------------------------------ step 7
# Rebuilt on the corrected model. The superseded gamma 1.0 CR runs are
# dropped by tag so the seed grid stays one run per model per seed; each
# script prints the grid it used.
echo "$(stamp) step 7: figures and subgroup analysis on the corrected model"
SEL=(--tag-prefixes sweep,seeds,crfinal --exclude-tags sweep_cr,seeds_cr)
run "fig_11_12_final" python "$PATH_CODE/make_figures_11_12.py" \
    --annotations bias_annotations.csv "${SEL[@]}" --outdir figures
run "groupwise_final" python "$PATH_CODE/groupwise_error_analysis.py" \
    --annotations bias_annotations.csv "${SEL[@]}" --outdir figures

rm -rf cache_closeout
echo "$(stamp) complete (disk $(free_mb) MB)"
echo "--- key outputs ---"
ls -1 gamma_selection.csv recalibration_all_seeds.csv 2>/dev/null
ls -1 embeddings/ 2>/dev/null | head
ls -1 figures/figure_14* 2>/dev/null
