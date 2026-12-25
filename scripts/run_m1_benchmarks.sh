#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/plots

REAL_OOM_FLAG=""
if [[ "${1:-}" == "--real-oom" ]]; then
  REAL_OOM_FLAG="--real-oom"
  echo "[WARNING] Running with --real-oom (neighbor has oom_score_adj=1000)."
fi

echo "=== [1/4] Building benchmarks ==="
cmake -B build -G Ninja
cmake --build build

echo "=== [2/4] Running pinning_bench (Bandwidth + Sweep + THP) ==="
./build/pinning_bench

echo "=== [3/4] Running oom_pressure_bench (3 modes, apples-to-apples sizes) ==="
AVAIL_MB=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
POOL_MB=$(( (AVAIL_MB * 58 / 100 / 64) * 64 ))
NEIGHBOR_MB=$(( (AVAIL_MB * 62 / 100 / 128) * 128 ))
echo "Detected MemAvailable=${AVAIL_MB} MiB -> pool=${POOL_MB} MiB, neighbor_target=${NEIGHBOR_MB} MiB"

rm -f results/pressure_timeline.csv
./build/oom_pressure_bench --mode static_pinned --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" ${REAL_OOM_FLAG}
./build/oom_pressure_bench --mode pageable      --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" --append ${REAL_OOM_FLAG}
./build/oom_pressure_bench --mode reclaimable   --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" --append ${REAL_OOM_FLAG}

echo "=== [4/4] Generating plots ==="
python3 scripts/plot_m1.py
echo "Done! Check results/plots/ in VS Code Explorer."
