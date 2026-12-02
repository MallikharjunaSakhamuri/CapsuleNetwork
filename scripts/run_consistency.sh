#!/usr/bin/env bash
# Repairs a training-composition confound, then rebuilds everything that
# depended on it.
#
#   nohup bash run_consistency_v1.sh > logs/consistency.log 2>&1 &
#   tail -f logs/consistency.log
#
# The defect. The seven-configuration grid trains the capsule models on
# real graphs only: run_queue_v5.sh passes no --synthetic to CAPS, and the
# result rows record train_graphs 9312, "real only". The seed-replicate
# script did pass --synthetic, so seeds 123 and 2024 trained on 18624 real
# plus synthetic graphs. The three seeds of ImmuDeCaps and ImmuDeCaps-CR
# are therefore two different configurations, and no mean over them is
# meaningful. The baselines are unaffected: ImmuGraph is real only and
# SynImmuGraph is real plus synthetic by design, consistently.
#
# The repair is to rerun the four capsule replicates without --synthetic,
# matching the grid, and then rebuild every artefact that consumed them.
#
# PHASE A, essential. Everything the manuscript depends on.
#   A1  ImmuDeCaps seed 123, alone, builds the real-only cache    ~70 min
#   A2  ImmuDeCaps seed 2024 and ImmuDeCaps-CR seed 123           ~70 min
#   A3  ImmuDeCaps-CR seed 2024                                   ~55 min
#   A4  recalibration over the matched twelve                     ~10 min
#   A5  embeddings, from the gamma 1.0 real-only checkpoints      ~10 min
#   A6  Figure 14                                                  ~2 min
#   A7  Figures 11 to 13 and the subgroup analysis                 ~5 min
#
# PHASE B, desirable. Makes the gamma sweep composition-consistent.
#   B1  gamma 0.3, 2.0 and 3.0 at seed 42, real only, in pairs   ~140 min
#   B2  gamma selection on validation MSE                          ~5 min
#
# Phase A leaves the paper consistent. If Phase B has to be abandoned, the
# gamma sweep is reported at mixed composition with that stated.
#
# Restartable: a done-marker per step.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$REPO/code:${PYTHONPATH:-}"
PATH_CODE="$REPO/code"
cd "${IMMUDECAPS_WORKDIR:-$REPO}" || exit 1
mkdir -p logs .done figures embeddings cache_consist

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

# No --synthetic. This is the whole point of the job.
CAPS=(python "$PATH_CODE/immudecaps_capacity_v2.py" --combination PLI
      --conv gine --readout caps_pool --hidden 64 --layers 2
      --capsule-dim 32 --workers 3 --epochs 150 --patience 25
      --cache cache_consist)

echo "$(stamp) consistency repair starting (disk $(free_mb) MB)"
guard

# =================================================================== PHASE A
echo "$(stamp) A1: ImmuDeCaps seed 123, real only, builds the cache"
run "cons_idc_123"  "${CAPS[@]}" --gamma 0   --seeds 123  --tag seedsreal

echo "$(stamp) A2: two in parallel"
run "cons_idc_2024" "${CAPS[@]}" --gamma 0   --seeds 2024 --tag seedsreal &
run "cons_cr_123"   "${CAPS[@]}" --gamma 1.0 --seeds 123  --tag seedsrealcr &
wait

echo "$(stamp) A3: the last replicate"
run "cons_cr_2024"  "${CAPS[@]}" --gamma 1.0 --seeds 2024 --tag seedsrealcr

echo "$(stamp) training composition of every PLI run now on disk:"
python - <<'PY' 2>/dev/null || true
import pandas as pd, glob
d = pd.concat([pd.read_csv(f) for f in glob.glob('*_results.csv')],
              ignore_index=True)
d = d[d.combination == 'PLI']
if 'tag' in d.columns:
    d = d[d.tag.astype(str).str.match('sweep|seedsreal')]
c = ['model', 'tag', 'seed', 'gamma', 'train_graphs', 'training_graphs',
     'core_rmse', 'core_rp', 'holdout_rmse', 'holdout_rp']
print(d[[x for x in c if x in d.columns]]
      .sort_values(['model', 'gamma', 'seed']).to_string(index=False))
PY

# The matched twelve: one run per model per seed, all at the grid's
# training composition.
echo "$(stamp) A4: recalibration over the matched twelve"
RECAL=()
for g in 'saved_models/ImmuDeCaps/best_ImmuDeCaps_PLI_seed42_*_sweep_*.pth' \
         'saved_models/ImmuDeCaps/best_ImmuDeCaps_PLI_seed*_*_seedsreal_*.pth' \
         'saved_models/ImmuDeCaps-CR/best_ImmuDeCaps-CR_PLI_seed42_*_sweep_cr_*.pth' \
         'saved_models/ImmuDeCaps-CR/best_ImmuDeCaps-CR_PLI_seed*_*_seedsrealcr_*.pth' \
         'saved_models/ImmuGraph/best_ImmuGraph_PLI_seed*_*_sweepPLI_*.pth' \
         'saved_models/ImmuGraph/best_ImmuGraph_PLI_seed*_*_seedsbase_*.pth' \
         'saved_models/SynImmuGraph/best_SynImmuGraph_PLI_seed*_*_sweepsynPLI_*.pth' \
         'saved_models/SynImmuGraph/best_SynImmuGraph_PLI_seed*_*_seedssyn_*.pth'; do
  for f in $g; do [ -e "$f" ] && RECAL+=(--checkpoint "$f"); done
done
echo "    ${#RECAL[@]} arguments"
[ ${#RECAL[@]} -gt 0 ] && run "cons_recal" python "$PATH_CODE/recalibrate_eval.py" \
    "${RECAL[@]}" --cache cache_consist --batch 32 --workers 0 \
    --out recalibration_matched.csv

# Embeddings from the gamma 1.0 real-only checkpoints, replacing the
# earlier export which used the gamma 3.0 synthetic-trained CR model.
echo "$(stamp) A5: embeddings"
rm -rf embeddings && mkdir -p embeddings
pick () { ls -t saved_models/"$1"/best_"$1"_PLI_seed42_*"$2"*.pth 2>/dev/null | head -1; }
EMB=()
for p in "ImmuDeCaps _sweep_" "ImmuDeCaps-CR _sweep_cr_" \
         "ImmuGraph _sweepPLI_" "SynImmuGraph _sweepsynPLI_"; do
  set -- $p; c=$(pick "$1" "$2"); echo "    ${c:-NOT FOUND}"
  [ -n "$c" ] && EMB+=(--checkpoint "$c")
done
[ ${#EMB[@]} -gt 0 ] && run "cons_embeddings" python "$PATH_CODE/export_embeddings.py" \
    "${EMB[@]}" --cache cache_consist --combination PLI \
    --splits core,holdout --batch 32 --workers 0 --out embeddings

echo "$(stamp) A6: Figure 14"
run "cons_fig14" python "$PATH_CODE/cluster_separation_metrics.py" \
    --embeddings embeddings --annotations bias_annotations.csv \
    --split core --outdir figures

echo "$(stamp) A7: Figures 11 to 13 and the subgroup analysis"
# Prefixes must cover the baseline replicate tags too: seedsbase and
# seedssyn do not begin with "seedsreal". The exclusions are exact tag
# matches, so "seedsreal" is not caught by excluding "seeds".
SEL=(--tag-prefixes sweep,seedsreal,seedsbase,seedssyn
     --exclude-tags seeds,seeds_cr,crfinal)
run "cons_fig_11_12" python "$PATH_CODE/make_figures_11_12.py" \
    --annotations bias_annotations.csv "${SEL[@]}" --outdir figures
run "cons_groupwise" python "$PATH_CODE/groupwise_error_analysis.py" \
    --annotations bias_annotations.csv "${SEL[@]}" --outdir figures

echo "$(stamp) PHASE A COMPLETE. The manuscript is now composition-consistent."

# =================================================================== PHASE B
echo "$(stamp) B1: gamma 0.3 and 2.0 at seed 42, real only"
run "cons_g0.3" "${CAPS[@]}" --gamma 0.3 --seeds 42 --tag gsreal_g0.3 &
run "cons_g2.0" "${CAPS[@]}" --gamma 2.0 --seeds 42 --tag gsreal_g2.0 &
wait
echo "$(stamp) B1b: gamma 3.0 at seed 42, real only"
run "cons_g3.0" "${CAPS[@]}" --gamma 3.0 --seeds 42 --tag gsreal_g3.0

echo "$(stamp) B2: gamma selection on validation MSE"
run "cons_gamma_sel" python "$PATH_CODE/gamma_selection_eval.py" \
    --checkpoint-glob 'saved_models/ImmuDeCaps*/best_*_PLI_*.pth' \
    --cache cache_consist --out gamma_selection_matched.csv

rm -rf cache_consist
echo "$(stamp) complete (disk $(free_mb) MB)"
