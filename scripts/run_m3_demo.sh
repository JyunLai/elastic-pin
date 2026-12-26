#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/plots

echo "=== [1/3] Building multi_model_demo ==="
cmake -B build -G Ninja
cmake --build build

CSV="results/m3_multi_model.csv"
rm -f "${CSV}"

echo "=== [2/3] Running Milestone 3 Multi-Model Streaming Benchmarks ==="
./build/multi_model_demo --mode pageable      --scenario steady --layers 24 --switches 4 --csv "${CSV}"
./build/multi_model_demo --mode static_pinned --scenario steady --layers 24 --switches 4 --csv "${CSV}" --append
./build/multi_model_demo --mode elastic_pin   --scenario steady --layers 24 --switches 4 --csv "${CSV}" --append
echo ""
./build/multi_model_demo --mode elastic_pin   --scenario cold_switch --layers 24 --lookahead 0 --csv "${CSV}" --append
./build/multi_model_demo --mode elastic_pin   --scenario cold_switch --layers 24 --lookahead 1 --csv "${CSV}" --append

echo "=== [3/3] Plotting Milestone 3 results ==="
python3 scripts/plot_m3.py
echo "Done! Check results/plots/07_m3_multimodel_pipeline.png"
