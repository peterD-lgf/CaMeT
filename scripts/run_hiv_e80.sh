#!/bin/bash
# 80-epoch budget matched sweep: HIV (5 arms x 2 shifts x 5 seeds)
# Answers: does the arm ordering flip with training budget?
cd /e/causality_transfer
PY=.venv/Scripts/python.exe
for m in gate dir gsat ciga eerm; do
  for sh in concept covariate; do
    out="results/goodbl_${m}_HIV_${sh}_e80.json"
    if [ -s "$out" ]; then echo "skip $out"; continue; fi
    echo "--- $m HIV $sh e80"
    $PY -u scripts/run_good_gate.py --dataset HIV --method $m --epochs 80 \
      --shift $sh --strata graph --supports 128 --seeds 0,1,2,3,4 --out "$out" \
      > "results/goodbl_${m}_HIV_${sh}_e80.log" 2>&1
    echo "exit=$?"
  done
done
echo "HIV_E80_DONE"
