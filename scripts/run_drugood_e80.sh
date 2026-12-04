#!/bin/bash
# 80-epoch budget matched sweep: official DrugOOD split (5 arms x 3 seeds)
cd /e/causality_transfer
PY=.venv/Scripts/python.exe
for m in gate dir gsat ciga eerm; do
  out="results/goodbl_${m}_DRUGOOD_scaffold_e80.json"
  if [ -s "$out" ]; then echo "skip $out"; continue; fi
  echo "--- $m DRUGOOD e80"
  $PY -u scripts/run_good_gate.py --dataset DRUGOOD --method $m --epochs 80 \
    --shift scaffold --strata scaffold --env-mode strata \
    --supports 32,128,512 --seeds 0,1,2 --out "$out" \
    > "results/goodbl_${m}_DRUGOOD_scaffold_e80.log" 2>&1
  echo "exit=$?"
done
echo "DRUGOOD_E80_DONE"
