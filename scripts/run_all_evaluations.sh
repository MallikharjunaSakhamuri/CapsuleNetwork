#!/usr/bin/env bash
# Everything remaining, in the order that builds the PLI graphs exactly once.
#
#   nohup bash run_final_v1.sh > logs/final.log 2>&1 &
#   tail -f logs/final.log
#
# Why this order. The gamma sweep, the perturbation evaluation and the
# recalibration all need the PLI graphs, and that cache was deleted when the
# grid finished with PLI. Three cache directories would need ~36 GB against
# 25 GB free, and three jobs sharing one directory would race on the same
# file. So the first gamma run builds the cache alone, everything after it
# is a cache hit, and the cache is removed at the end.
#
# Step 1  gamma 0.3 on PLI, alone, builds the cache          ~60 min
# Step 2  gamma 2.0 and 3.0 on PLI, parallel, cache hits     ~40 min
# Step 3  perturbation and recalibration, inference only     ~15 min
# Step 4  all figures                                        ~2 min
#
# Restartable: a done-marker per step, so a restart repeats nothing.

set -u
# Resolve the repository root from this script's own location, so the
# driver runs from a clone without editing. Outputs are written to the
# working directory, which defaults to the repository root; set
# IMMUDECAPS_WORKDIR to put them elsewhere. The data root is read by the
# Python modules; see README section 3.
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$REPO/code:${PYTHONPATH:-}"
PATH_CODE="$REPO/code"
cd "${IMMUDECAPS_WORKDIR:-$REPO}" || exit 1
mkdir -p logs .done figures cache_final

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

run () {                                   # run <marker> <command...>
  local m="$1"; shift
  if [ -f ".done/$m" ]; then echo "$(stamp)   skip $m"; return 0; fi
  guard
  echo "$(stamp)   start $m  (disk $(free_mb) MB)"
  if "$@" > "logs/$m.log" 2>&1; then
    touch ".done/$m"; echo "$(stamp)   done  $m"
  else
    echo "$(stamp)   FAILED $m"; tail -n 6 "logs/$m.log"
  fi
}

CAPS=(python "$PATH_CODE/immudecaps_capacity_v2.py" --combination PLI --synthetic
      --conv gine --readout caps_pool --hidden 64 --layers 2
      --capsule-dim 32 --seeds 42 --workers 3 --epochs 150 --patience 25
      --cache cache_final)

echo "$(stamp) final run starting (disk $(free_mb) MB)"
guard

# ------------------------------------------------------------------ step 1
# Gamma selection needs validation losses at several settings, because
# Comment 4.5 is explicit that choosing a checkpoint within a setting does
# not establish choice between settings. gamma 0 and 1.0 already exist from
# the grid; these add three more points.
echo "$(stamp) step 1: gamma 0.3, builds the PLI cache"
run "gsel_g0.3" "${CAPS[@]}" --gamma 0.3 --tag gsel_g0.3

# ------------------------------------------------------------------ step 2
echo "$(stamp) step 2: gamma 2.0 and 3.0 in parallel"
run "gsel_g2.0" "${CAPS[@]}" --gamma 2.0 --tag gsel_g2.0 &
run "gsel_g3.0" "${CAPS[@]}" --gamma 3.0 --tag gsel_g3.0 &
wait

echo "$(stamp) gamma selection, validation loss decides:"
grep -H "Loaded best" logs/gsel_g*.log logs/sweep_caps_PLI.log logs/sweep_cr_PLI.log 2>/dev/null
grep -ho "curvature share=[0-9.]*%" logs/gsel_g*.log | tail -3

# ------------------------------------------------------------------ step 3
# Checkpoints are found by tag, which is now in every filename, so the
# collisions that made three runs share one file in November cannot recur.
pick () { ls -t saved_models/"$1"/best_"$1"_PLI_seed42_*"$2"*.pth 2>/dev/null | head -1; }
CAPS_CK=$(pick ImmuDeCaps _sweep_)
CR_CK=$(pick ImmuDeCaps-CR _sweep_cr_)
BASE_CK=$(pick ImmuGraph _sweepPLI_)
SYN_CK=$(pick SynImmuGraph _sweepsynPLI_)
echo "$(stamp) step 3: checkpoints"
for v in "$CAPS_CK" "$CR_CK" "$BASE_CK" "$SYN_CK"; do echo "    ${v:-NOT FOUND}"; done

PERT=()
[ -n "$CAPS_CK" ] && PERT+=(--checkpoint "$CAPS_CK")
[ -n "$CR_CK" ]   && PERT+=(--checkpoint "$CR_CK")
if [ ${#PERT[@]} -gt 0 ]; then
  run "perturbation" python "$PATH_CODE/edge_perturbation_eval.py" "${PERT[@]}" \
      --cache cache_final --batch 32 --workers 0 --random-reps 5 \
      --out perturbation_final.csv
fi

RECAL=()
for c in "$CAPS_CK" "$CR_CK" "$BASE_CK" "$SYN_CK"; do
  [ -n "$c" ] && RECAL+=(--checkpoint "$c")
done
if [ ${#RECAL[@]} -gt 0 ]; then
  run "recalibration" python "$PATH_CODE/recalibrate_eval.py" "${RECAL[@]}" \
      --cache cache_final --batch 32 --workers 0 --out recalibration_final.csv
fi

# ------------------------------------------------------------------ step 4
echo "$(stamp) step 4: figures"
# The glob must not be "immu*": SynImmuGraph results begin with "syn" and
# were silently dropped from Figures 5 and 6 by that pattern. "*sweep*"
# selects the grid runs and excludes the gamma-selection runs, which are
# tagged gsel_ and are not part of these figures.
run "fig_5_6"   python "$PATH_CODE/make_figures_5_6.py" \
    --results "*sweep*_results.csv" --style dual --outdir figures
run "fig_7_10"  python "$PATH_CODE/make_figures_7_10.py" \
    --results "*sweep*_results.csv" --outdir figures
run "fig_11_12" python "$PATH_CODE/make_figures_11_12.py" \
    --annotations bias_annotations.csv --outdir figures
run "groupwise" python "$PATH_CODE/groupwise_error_analysis.py" \
    --annotations bias_annotations.csv --outdir figures
run "fig_28_29" python "$PATH_CODE/make_figures_28_29.py" --sweep "immudecaps_sweep_*_results.csv" \
    --model ImmuDeCaps --perturbation perturbation_final.csv --outdir figures

rm -rf cache_final
echo "$(stamp) complete (disk $(free_mb) MB)"
ls -1 figures/ 2>/dev/null
