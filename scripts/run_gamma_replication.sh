#!/usr/bin/env bash
# Replicates the three intermediate gamma settings, closing items 4.4, 4.5.
#
#   nohup bash run_gamma_seeds_v1.sh > logs/gammaseeds.log 2>&1 &
#
# Why. The gamma sweep at the reported training composition currently has
# three seeds at gamma 0 and 1.0 but only seed 42 at 0.3, 2.0 and 3.0. The
# single-seed values are 1.9888, 2.0502 and 2.2234 against 2.5166 for
# gamma 1.0 at the same seed, so on one draw every intermediate setting
# looks better than the reported one. That range, 0.638, is less than
# twice the run-to-run spread measured at a fixed seed, 0.345, so the
# single-seed ordering is not interpretable. But the numbers will appear
# in the response, and a reviewer will ask why gamma 0.3 was not chosen.
# Replication is the only answer that settles it.
#
# Six runs, two per setting, seeds 123 and 2024, at the grid composition.
#
#   Step 1  gamma 0.3 seed 123, alone, builds the cache   ~45 min
#   Step 2  gamma 0.3 seed 2024 and gamma 2.0 seed 123    ~40 min
#   Step 3  gamma 2.0 seed 2024 and gamma 3.0 seed 123    ~40 min
#   Step 4  gamma 3.0 seed 2024                           ~25 min
#   Step 5  gamma selection over every real-only run       ~5 min
#
# Restartable: a done-marker per step.

set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/.." && pwd)"
export PYTHONPATH="$REPO/code:${PYTHONPATH:-}"
PATH_CODE="$REPO/code"
cd "${IMMUDECAPS_WORKDIR:-$REPO}" || exit 1
mkdir -p logs .done cache_gs

MIN_FREE_MB=6144
stamp () { date +%H:%M:%S; }
free_mb () { df -Pm / | awk 'NR==2 {print $4}'; }

guard () {
  local d; d=$(free_mb)
  if [ "$d" -lt "$MIN_FREE_MB" ]; then
    echo "$(stamp) ABORT: ${d} MB free, need ${MIN_FREE_MB}."; exit 1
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

# No --synthetic: the grid composition, as everything reported now uses.
CAPS=(python "$PATH_CODE/immudecaps_capacity_v2.py" --combination PLI
      --conv gine --readout caps_pool --hidden 64 --layers 2
      --capsule-dim 32 --workers 3 --epochs 150 --patience 25
      --cache cache_gs)

echo "$(stamp) gamma replication starting (disk $(free_mb) MB)"
guard

echo "$(stamp) step 1: gamma 0.3 seed 123, builds the cache"
run "gs_g0.3_123"  "${CAPS[@]}" --gamma 0.3 --seeds 123  --tag gsreal03

echo "$(stamp) step 2"
run "gs_g0.3_2024" "${CAPS[@]}" --gamma 0.3 --seeds 2024 --tag gsreal03 &
run "gs_g2.0_123"  "${CAPS[@]}" --gamma 2.0 --seeds 123  --tag gsreal20 &
wait

echo "$(stamp) step 3"
run "gs_g2.0_2024" "${CAPS[@]}" --gamma 2.0 --seeds 2024 --tag gsreal20 &
run "gs_g3.0_123"  "${CAPS[@]}" --gamma 3.0 --seeds 123  --tag gsreal30 &
wait

echo "$(stamp) step 4"
run "gs_g3.0_2024" "${CAPS[@]}" --gamma 3.0 --seeds 2024 --tag gsreal30

echo "$(stamp) step 5: gamma selection over every checkpoint"
run "gs_select" python "$PATH_CODE/gamma_selection_eval.py" \
    --checkpoint-glob 'saved_models/ImmuDeCaps*/best_*_PLI_*.pth' \
    --cache cache_gs --out gamma_selection_replicated.csv

rm -rf cache_gs
echo "$(stamp) complete (disk $(free_mb) MB)"
echo "--- validation MSE, real-only runs only ---"
python - <<'PY' 2>/dev/null || true
import pandas as pd
d = pd.read_csv('gamma_selection_replicated.csv')
# real-only runs are the ones whose checkpoint tag is a grid or repaired tag
keep = d.checkpoint.str.contains(
    'sweep_|sweep_cr_|seedsreal_|seedsrealcr_|gsreal')
d = d[keep]
print(d[['gamma', 'seed', 'best_epoch', 'val_mse', 'val_rp']]
      .sort_values(['gamma', 'seed']).round(4).to_string(index=False))
print()
print(d.groupby('gamma').val_mse.agg(['mean', 'std', 'count']).round(4)
      .to_string())
PY
