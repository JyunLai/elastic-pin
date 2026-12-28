#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
MODEL="${1:-Qwen/Qwen2.5-3B-Instruct}"
TOKENS="${2:-64}"
TAG="${3:-$(echo "${MODEL##*/}" | tr '[:upper:]' '[:lower:]' | tr -cd 'a-z0-9._-')}"

CSV="results/m4_llm_${TAG}.csv"
PLOT="results/plots/11_m4_llm_${TAG}.png"
rm -f "${CSV}"

PY_BIN="python3"
if [[ -x ".venv/bin/python" ]]; then
  PY_BIN=".venv/bin/python"
fi

echo "=== [1/2] Benchmarking ${MODEL} (${TOKENS} tokens, 2-tok warmup) -> ${CSV} ==="
"${PY_BIN}" scripts/bench_llm_offload.py --model "${MODEL}" --resident-layers auto --backend pageable    --max-tokens "${TOKENS}" --csv "${CSV}"
"${PY_BIN}" scripts/bench_llm_offload.py --model "${MODEL}" --resident-layers auto --backend elastic_pin --max-tokens "${TOKENS}" --csv "${CSV}" --append
"${PY_BIN}" scripts/bench_llm_offload.py --model "${MODEL}" --resident-layers 0    --backend pageable    --max-tokens "${TOKENS}" --csv "${CSV}" --append
"${PY_BIN}" scripts/bench_llm_offload.py --model "${MODEL}" --resident-layers 0    --backend elastic_pin --max-tokens "${TOKENS}" --csv "${CSV}" --append

echo "=== [2/2] Plotting Milestone 4 LLM Offloading results -> ${PLOT} ==="
if "${PY_BIN}" -c "import matplotlib" 2>/dev/null; then
  "${PY_BIN}" scripts/plot_m4_llm.py --csv "${CSV}" --out "${PLOT}"
else
  /usr/bin/python3 scripts/plot_m4_llm.py --csv "${CSV}" --out "${PLOT}"
fi
echo "Done! Check ${CSV} and ${PLOT}"
