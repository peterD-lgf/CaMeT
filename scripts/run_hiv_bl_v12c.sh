#!/usr/bin/env bash
# v12 口径（基线按自身前向评分）补齐 HIV 基线，n=128，3 seeds。
# 两条并行流；日志名带 v12c 避免与旧批处理冲突（旧批已终止）。
cd /e/causality_transfer || exit 1
PY=.venv/Scripts/python.exe

run() {  # $1=method $2=shift
  OMP_NUM_THREADS=2 $PY scripts/run_good_gate.py --dataset HIV --seeds 0,1,2 \
      --supports 128 --shift "$2" --method "$1" \
      --out "results/goodbl_${1}_HIV_${2}.json" \
      > "results/goodbl_${1}_hiv_${2}_v12c.log" 2>&1
  echo "[$(date +%H:%M)] $1 $2 done"
}

{ run gsat covariate; run dir covariate; echo STREAM_A_DONE; } &
PA=$!
{ run dir concept; run eerm concept; run eerm covariate; echo STREAM_B_DONE; } &
PB=$!
wait $PA $PB
echo ALL_DONE
