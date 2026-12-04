#!/usr/bin/env bash
# v12 口径（基线按自身前向评分）补齐 HIV 四基线，n=128，3 seeds。
# 用两条并行流把墙钟时间压到 ~1 小时。
cd /e/causality_transfer || exit 1
PY=.venv/Scripts/python

stream_a() {
  for m in gsat eerm dir; do
    $PY scripts/run_good_gate.py --dataset HIV --shift covariate --method "$m" \
        --seeds 0,1,2 --supports 128 \
        --out "results/goodbl_${m}_HIV_covariate.json" \
        > "results/goodbl_${m}_hiv_covariate_v12.log" 2>&1
    echo "done $m covariate"
  done
  echo STREAM_A_DONE
}

stream_b() {
  for m in dir eerm; do
    $PY scripts/run_good_gate.py --dataset HIV --shift concept --method "$m" \
        --seeds 0,1,2 --supports 128 \
        --out "results/goodbl_${m}_HIV_concept.json" \
        > "results/goodbl_${m}_hiv_concept_v12.log" 2>&1
    echo "done $m concept"
  done
  echo STREAM_B_DONE
}

stream_a > results/hiv_bl_v12_a.log 2>&1 &
PA=$!
stream_b > results/hiv_bl_v12_b.log 2>&1 &
PB=$!
wait $PA $PB
echo ALL_DONE
