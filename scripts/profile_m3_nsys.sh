#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
mkdir -p results/nsys

NSYS_BIN=$(command -v nsys || find /usr/local/cuda /opt/nvidia -name nsys 2>/dev/null | head -n 1 || true)
if [[ -z "${NSYS_BIN}" ]]; then
  echo "[ERROR] nsys not found. Install with: sudo apt install -y nsight-systems-cli"
  exit 1
fi
echo "Using nsys: ${NSYS_BIN} ($("${NSYS_BIN}" --version | head -n 1))"

cmake --build build

echo "=== [1/3] Profiling Pageable Baseline (2 switches) ==="
"${NSYS_BIN}" profile \
  -o results/nsys/m3_pageable \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt \
  --sample=none --cpuctxsw=none \
  ./build/multi_model_demo --mode pageable --scenario steady --layers 24 --switches 2

echo "=== [2/3] Profiling libelasticpin Steady 3-Way Overlap (2 switches) ==="
"${NSYS_BIN}" profile \
  -o results/nsys/m3_elastic_pin \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt \
  --sample=none --cpuctxsw=none \
  ./build/multi_model_demo --mode elastic_pin --scenario steady --layers 24 --switches 2

echo "=== [3/3] Profiling libelasticpin Cold Switch + Background Lookahead ==="
"${NSYS_BIN}" profile \
  -o results/nsys/m3_cold_lookahead \
  --force-overwrite=true \
  --trace=cuda,nvtx,osrt \
  --sample=none --cpuctxsw=none \
  ./build/multi_model_demo --mode elastic_pin --scenario cold_switch --layers 24 --lookahead 1

echo ""
echo "================ NSYS CLI SUMMARY: PAGEABLE ================"
"${NSYS_BIN}" stats --force-export=true \
  --report nvtx_sum,cuda_gpu_mem_time_sum,cuda_gpu_kern_sum \
  results/nsys/m3_pageable.nsys-rep

echo ""
echo "================ NSYS CLI SUMMARY: LIBELASTICPIN ================"
"${NSYS_BIN}" stats --force-export=true \
  --report nvtx_sum,cuda_gpu_mem_time_sum,cuda_gpu_kern_sum \
  results/nsys/m3_elastic_pin.nsys-rep

echo ""
echo "Traces saved under results/nsys/*.nsys-rep (right-click in VS Code -> Download to view in Nsight Systems on macOS)."
