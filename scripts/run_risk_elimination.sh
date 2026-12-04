#!/bin/bash
# Risk-elimination chain for ICML submission (run serially, one python at a time).
# A: HIV baselines seeds 3,4  (risk 3: 3-seed power -> 5 seeds)
# B: DRUGOOD 5 arms seeds 3,4 (risk 3)
# C: BBBP backbone ablation GCN 5 arms x seeds 0-2 (risk 2: backbone robustness)
# D: competitor quantizer (confidence-ranked transfer) (risk 1: metric novelty)
cd /e/causality_transfer
PY=.venv/Scripts/python.exe

echo "=== A: HIV baselines seeds 3,4 ==="
for m in dir gsat ciga eerm; do
  for sh in concept covariate; do
    out="results/goodbl_${m}_HIV_${sh}_s34.json"
    if [ -s "$out" ]; then echo "skip $out"; continue; fi
    echo "--- $m HIV $sh"
    $PY -u scripts/run_good_gate.py --dataset HIV --method $m --shift $sh \
      --strata graph --supports 128 --seeds 3,4 --out "$out" \
      > "results/goodbl_${m}_HIV_${sh}_s34.log" 2>&1
    echo "exit=$?"
  done
done

echo "=== B: DRUGOOD 5 arms seeds 3,4 ==="
for m in gate dir gsat ciga eerm; do
  out="results/goodbl_${m}_DRUGOOD_scaffold_s34.json"
  if [ -s "$out" ]; then echo "skip $out"; continue; fi
  echo "--- $m DRUGOOD"
  $PY -u scripts/run_good_gate.py --dataset DRUGOOD --method $m \
    --shift scaffold --strata scaffold --env-mode strata \
    --supports 32,128,512 --seeds 3,4 --out "$out" \
    > "results/goodbl_${m}_DRUGOOD_scaffold_s34.log" 2>&1
  echo "exit=$?"
done

echo "=== C: BBBP backbone ablation (GCN) ==="
for m in gate dir gsat ciga eerm; do
  out="results/goodbl_${m}_BBBP_scaffold_gcn.json"
  if [ -s "$out" ]; then echo "skip $out"; continue; fi
  echo "--- $m BBBP GCN"
  $PY -u scripts/run_good_gate.py --dataset BBBP --method $m --backbone gcn \
    --shift scaffold --strata scaffold --supports 128 --seeds 0,1,2 --out "$out" \
    > "results/goodbl_${m}_BBBP_scaffold_gcn.log" 2>&1
  echo "exit=$?"
done

echo "=== D: competitor quantizer probe gate ==="
if [ ! -s "results/probe_gate_comp.json" ]; then
  $PY -u scripts/run_probe_gate.py \
    --configs BBBP:scaffold,BACE:scaffold,HIV:concept \
    --seeds 0,1,2 --out results/probe_gate_comp.json \
    > results/probe_gate_comp.log 2>&1
  echo "exit=$?"
fi

echo "ALL_DONE"
