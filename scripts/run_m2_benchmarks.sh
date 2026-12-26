#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/plots

echo "=== [1/3] Building libelasticpin & benchmarks ==="
cmake -B build -G Ninja
cmake --build build

echo "=== [2/3] Running 4-way memory contention benchmark ==="
AVAIL_MB=$(awk '/MemAvailable:/ {print int($2/1024)}' /proc/meminfo)
POOL_MB=$(( (AVAIL_MB * 58 / 100 / 64) * 64 ))
NEIGHBOR_MB=$(( (AVAIL_MB * 62 / 100 / 128) * 128 ))
echo "Detected MemAvailable=${AVAIL_MB} MiB -> pool=${POOL_MB} MiB, neighbor_target=${NEIGHBOR_MB} MiB"

CSV="results/m2_pressure_timeline.csv"
SUM="results/m2_pressure_summary.csv"
rm -f "${CSV}" "${SUM}"

./build/oom_pressure_bench --mode static_pinned --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" --csv "${CSV}" --summary-csv "${SUM}"
./build/oom_pressure_bench --mode pageable      --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" --csv "${CSV}" --summary-csv "${SUM}" --append
./build/oom_pressure_bench --mode reclaimable   --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" --csv "${CSV}" --summary-csv "${SUM}" --append
./build/oom_pressure_bench --mode elastic_pin   --pool-mb "${POOL_MB}" --neighbor-mb "${NEIGHBOR_MB}" --csv "${CSV}" --summary-csv "${SUM}" --append

echo "=== [3/3] Generating Milestone 2 comparison plots ==="
python3 scripts/plot_m2.py
echo "Done! Check results/plots/05_m2_pressure_timeline.png and 06_m2_stall_jitter.png"
