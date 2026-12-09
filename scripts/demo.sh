#!/bin/bash
# Tiny end-to-end demo on the committed 684-row fixture of the real TAPE data, with a small random-init
# ESM so it needs no download: baselines -> 1 vs 2 Gloo ranks throughput -> 2x2 ablation -> report.
# ~1 minute on a laptop CPU. Usage: bash scripts/demo.sh [out_dir]
set -euo pipefail
cd "$(dirname "$0")/.."
OUT=${1:-runs/demo}
FIX=tests/fixtures/stability
TINY='{"hidden_size":64,"num_hidden_layers":2,"num_attention_heads":4,"intermediate_size":128}'
PY=${PY:-.venv/bin/python}
mkdir -p "$OUT/results"

$PY -m protft.cli baselines --data-root $FIX --bootstrap 200 --out "$OUT/results/baselines.json"
$PY -m protft.cli scale --nprocs 1,2 --modes weak --threads 1 --batch 16 --steps 15 --repeats 1 \
  --out "$OUT/results/scale" --pretrained none --tiny "$TINY" --data-root $FIX
$PY -m protft.cli ablate --sizes 100,400 --objectives mse,rank --out "$OUT/results/ablation" \
  --pretrained none --tiny "$TINY" --data-root $FIX --device cpu --batch-size 16 --max-steps 30 \
  --eval-every 10 --warmup 3 --bootstrap 200
$PY -m protft.cli report --results "$OUT/results" > /dev/null
test -s "$OUT/results/tables.md"
grep -q "DDP scaling" "$OUT/results/tables.md"
grep -q "Paired differences" "$OUT/results/tables.md"
echo "demo OK -> $OUT/results/tables.md"
