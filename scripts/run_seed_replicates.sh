#!/usr/bin/env bash
# Seeds 123 and 2024 at PLI for all four models.
#
#   nohup bash run_seeds_v1.sh > logs/seeds.log 2>&1 &
#
# Start it now. It waits for run_final_v1.sh to clear before touching the
# GPU, so the machine is never idle overnight.
#
# Why this is not optional. Comment 4.1 asks for "seed-level paired
# differences and uncertainty". Every cell in the grid is a single seed, so
# there is no uncertainty to report and 4.1 cannot be answered as things
# stand. Three seeds at PLI give paired differences with a spread, which is
# what the comment asks for and what Table 4a needs.
#
# --seeds takes a comma-separated list and loops inside one process, so this
# is four invocations covering eight runs, and each pair shares one cache.
#
# Step 1  ImmuDeCaps and ImmuGraph, separate cache namespaces, build
# Step 2  ImmuDeCaps-CR and SynImmuGraph, both cache hits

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
mkdir -p logs .done cache_seeds_caps cache_seeds_base

SEEDS="123,2024"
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
    echo "$(stamp)   FAILED $m"; tail -n 6 "logs/$m.log"
  fi
}

CAPS=(python "$PATH_CODE/immudecaps_capacity_v2.py" --combination PLI --synthetic
      --conv gine --readout caps_pool --hidden 64 --layers 2
      --capsule-dim 32 --workers 3 --epochs 150 --patience 25
      --seeds "$SEEDS" --cache cache_seeds_caps)
BASE=(python "$PATH_CODE/immugraph_matched_v2.py" --combinations PLI --workers 3
      --patience 25 --seeds "$SEEDS" --cache cache_seeds_base)

echo "$(stamp) seed wave starting, seeds $SEEDS"
echo "$(stamp) waiting for the final run to clear the GPU"
while pgrep -f 'run_final_v1\.sh|immudecaps_capacity_v2\.py|immugraph_matched_v2\.py' \
      > /dev/null; do sleep 60; done
echo "$(stamp) clear (disk $(free_mb) MB)"

echo "$(stamp) step 1: the two cache builders"
run "seeds_caps"  "${CAPS[@]}" --gamma 0   --tag seeds &
run "seeds_base"  "${BASE[@]}" --tag seedsbase &
wait

echo "$(stamp) step 2: the two cache consumers"
run "seeds_cr"    "${CAPS[@]}" --gamma 1.0 --tag seeds_cr &
run "seeds_syn"   "${BASE[@]}" --synthetic --tag seedssyn &
wait

rm -rf cache_seeds_caps cache_seeds_base
echo "$(stamp) seed wave complete (disk $(free_mb) MB)"
grep -H "Core  \|Holdout " logs/seeds_*.log 2>/dev/null | tail -40
