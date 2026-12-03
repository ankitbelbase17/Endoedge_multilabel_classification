#!/usr/bin/env bash
# Smoke test: wait for video 21 frames, run blur variants A (repo) and B (p10) with gpt-4.1-mini via Batch, then evaluate.
set -u
PY=/c/Users/acer/galar_bench_env/.venv/Scripts/python.exe
cd "$(dirname "$0")/.."
until [ -f /c/Users/acer/galar_data/frames/21/.complete ]; do sleep 60; done
echo "frames complete $(date)"
$PY -m galar_bench.pipeline.run --video 21 --blur repo --backend batch > outputs/smoke_A.out 2>&1 &
PA=$!
$PY -m galar_bench.pipeline.run --video 21 --blur p10 --backend batch > outputs/smoke_B.out 2>&1 &
PB=$!
wait $PA; echo "A exit $?"; wait $PB; echo "B exit $?"
for r in v21_gpt-4.1-mini_galar_blurrepo v21_gpt-4.1-mini_galar_blurp10; do
  $PY -m galar_bench.eval.report_metrics --run $r 2>&1 | tail -2
done
echo "done $(date)"
