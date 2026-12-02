#!/usr/bin/env bash
# The grid, built around the real bottleneck: graph construction, not training.
#
#   nohup bash run_queue_v5.sh 1.0 > logs/queue5.log 2>&1 &
#   tail -f logs/queue5.log
#
# Cache-free cost 28 builds of ~9300 graphs each and would not finish before
# Friday. Caching everything needs about 40 GB against 26 GB free. So each
# configuration's graphs are built once, consumed by all four models, and
# deleted before the next configuration starts. Seven builds, not 28, with
# at most two configurations on disk at a time.
#
# Per configuration, two waves:
#   wave 1  ImmuDeCaps + ImmuGraph      build the capsule and baseline caches
#                                       (separate key namespaces, no race)
#   wave 2  ImmuDeCaps-CR + SynImmuGraph  both are cache hits
# then that configuration's caches are removed.
#
# Restartable: a done-marker per run, so a kill or a crash repeats nothing.

set -u
GAMMA="${1:-}"
LANES="${2:-2}"          # configurations in flight; 2 fits inside 26 GB
if [ -z "$GAMMA" ]; then
  echo "usage: bash run_queue_v5.sh <gamma> [lanes]"; exit 1
fi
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
mkdir -p logs .done cache_caps cache_base

MIN_FREE_MB=4096
stamp () { date +%H:%M:%S; }
free_mb () { df -Pm / | awk 'NR==2 {print $4}'; }

guard () {
  local d; d=$(free_mb)
  if [ "$d" -lt "$MIN_FREE_MB" ]; then
    echo "$(stamp) ABORT: ${d} MB free, need ${MIN_FREE_MB}. Finished runs are kept."
    exit 1
  fi
}

CAPS=(python "$PATH_CODE/immudecaps_capacity_v2.py" --conv gine --readout caps_pool
      --hidden 64 --layers 2 --capsule-dim 32 --seeds 42 --workers 3
      --epochs 150 --patience 25 --cache cache_caps)
BASE=(python "$PATH_CODE/immugraph_matched_v2.py" --seeds 42 --workers 3
      --patience 25 --cache cache_base)

run () {                                   # run <marker> <command...>
  local m="$1"; shift
  if [ -f ".done/$m" ]; then echo "$(stamp)   skip $m"; return 0; fi
  echo "$(stamp)   start $m"
  if "$@" > "logs/$m.log" 2>&1; then
    touch ".done/$m"; echo "$(stamp)   done  $m"
  else
    echo "$(stamp)   FAILED $m"; tail -n 4 "logs/$m.log"
  fi
}

do_config () {
  local C="$1"
  echo "$(stamp) === $C begins (disk $(free_mb) MB)"
  guard

  # wave 1: the two builders, one per cache namespace
  run "sweep_caps_$C" "${CAPS[@]}" --combination "$C" --tag sweep &
  run "sweep_base_$C" "${BASE[@]}" --combinations "$C" --tag "sweep$C" &
  wait

  # wave 2: both read what wave 1 wrote
  run "sweep_cr_$C"  "${CAPS[@]}" --combination "$C" --gamma "$GAMMA" \
      --tag sweep_cr &
  run "sweep_syn_$C" "${BASE[@]}" --synthetic --combinations "$C" \
      --tag "sweepsyn$C" &
  wait

  rm -f cache_caps/caps_"$C"_*.pt cache_base/"$C"_*.pt
  echo "$(stamp) === $C complete, cache cleared (disk $(free_mb) MB)"
}

echo "$(stamp) queue 5 starting, gamma=$GAMMA, $LANES lanes"
guard
while pgrep -f 'immudecaps_capacity_v2\.py|immugraph_matched_v2\.py' \
      > /dev/null; do sleep 30; done

# PLI first: it is the configuration Table 4a, Figure 29 and the
# recalibration all depend on, so if the night goes wrong it is the one
# result we cannot do without. P, L and I follow because they are the
# cheapest to build, then the pairs.
for C in PLI P L I PL PI LI; do
  while [ "$(jobs -rp | wc -l)" -ge "$LANES" ]; do wait -n 2>/dev/null || sleep 20; done
  do_config "$C" &
done
wait

echo "$(stamp) queue 5 complete (disk $(free_mb) MB)"
grep -HE "curvature share|Core  " logs/sweep_*.log 2>/dev/null | tail -60
