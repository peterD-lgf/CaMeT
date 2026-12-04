#!/usr/bin/env bash
# DrugOOD official split (lbap_core_ic50_scaffold): our segmented gate vs the
# four faithful baselines, same backbone / same support sets / same seeds.
#
# Split provenance: DrugOOD's own curator (`curate_drugood.py`) on the verified
# chembl_29 dump -> results/drugood/lbap_core_ic50_scaffold.json
# -> graphs via `build_drugood.py`.
set -u
cd "$(dirname "$0")/.."

M=${1:-"gate dir gsat ciga eerm"}
SEEDS=${2:-"0,1,2"}
SUP=${3:-"32,128,512"}
STRATA=${4:-scaffold}

for m in $M; do
  out="results/goodbl_${m}_DRUGOOD_scaffold.json"
  log="results/goodbl_${m}_DRUGOOD_scaffold.log"
  extra=""
  # DIR's invariance term needs >=2 samples per env in a batch; the official
  # domain_id is a molecule cluster (~3 molecules each), so group by stratum.
  if [ "$m" = "dir" ]; then extra="--env-mode strata"; fi
  if [ -s "$out" ]; then echo "skip $m (exists)"; continue; fi
  echo "=== $m ($STRATA) $extra ==="
  .venv/Scripts/python.exe -u scripts/run_good_gate.py \
    --dataset DRUGOOD --method "$m" --shift scaffold --strata "$STRATA" \
    --supports "$SUP" --seeds "$SEEDS" $extra --out "$out" > "$log" 2>&1
  echo "$m exit=$?"
done
echo ALL_DONE
