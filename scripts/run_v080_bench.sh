#!/usr/bin/env bash
set -euo pipefail

cd ~/projects/elastic-pin
source .venv/bin/activate
export PYTHONUNBUFFERED=1
export PYTHONPATH=python

CHUNK="${1:-1024}"
CSV="results/v080_kv_bench.csv"
LOG="results/v080_kv_bench.log"
mkdir -p results
rm -f "$CSV"

{
  echo "=== v0.8.0 ElasticKVCache Benchmark Start: $(date) | prefill_chunk_size=${CHUNK} ==="

  # 4K / 8K / 16K / 32K: gpu (DynamicCache) vs elastic_pin (ANONYMOUS_PERSISTENT)
  # 加上 4K & 16K cpu_pageable 作為一般非鎖頁 CPU 卸載對照組
  FIRST=1
  for PAIR in \
    "4096 gpu" \
    "4096 cpu_pageable" \
    "4096 elastic_pin" \
    "8192 gpu" \
    "8192 elastic_pin" \
    "16384 gpu" \
    "16384 cpu_pageable" \
    "16384 elastic_pin" \
    "32768 gpu" \
    "32768 elastic_pin"
  do
    read -r CTX MODE <<< "$PAIR"
    echo ""
    echo ">>> Running ctx=${CTX} mode=${MODE} ($(date +%H:%M:%S))"
    APPEND_FLAG=""
    if [ "$FIRST" -eq 0 ]; then
      APPEND_FLAG="--append"
    fi
    python scripts/bench_kv_cache.py \
      --kv-mode "$MODE" \
      --context-len "$CTX" \
      --max-new-tokens 32 \
      --prefill-chunk-size "$CHUNK" \
      --csv "$CSV" \
      $APPEND_FLAG
    FIRST=0
  done

  echo ""
  echo "=== Benchmark Finished: $(date) ==="
  echo "=== ${CSV} ==="
  cat "$CSV"
} 2>&1 | tee "$LOG"
