#!/usr/bin/env bash
# One-shot pipeline: finish the ChEMBL download, verify it, curate a DrugOOD-
# style IC50 benchmark, then run the large-n real-data experiments.
#
# Designed to be fire-and-forget: it is idempotent (every stage re-checks its
# own outputs), it never assembles an incomplete download, and it refuses to
# start curating unless `gzip -t` passed.
#
#   bash scripts/chembl_pipeline.sh > results/chembl_pipeline.log 2>&1
set -uo pipefail
cd "$(dirname "$0")/.."
ROOT=$PWD
PY="$ROOT/.venv/Scripts/python"
LOG="$ROOT/results/chembl_pipeline.log"

say() { echo "[$(date '+%F %T')] $*"; }

# ---------------------------------------------------------------- 1. download
# The three range workers were started separately. Wait for them, but never
# start a second writer on the same part (two appends to one part would
# duplicate bytes and destroy the archive). So the takeover rule is: only when
# the three files have not grown at all for 30 min AND are still short.
part_sz() { stat -c %s "results/drugood/pdl/part_$(printf %02d "$1")" 2>/dev/null || echo 0; }
total_sz() { echo $(( $(part_sz 6) + $(part_sz 22) + $(part_sz 23) )); }
all_done() {
  [ "$(part_sz 6)" -ge 175782426 ] && [ "$(part_sz 22)" -ge 175782426 ] \
    && [ "$(part_sz 23)" -ge 175782419 ]
}

say "stage 1: waiting for range workers"
last=$(total_sz); stall=0
for _ in $(seq 1 180); do        # up to 15 h
  if all_done; then say "all parts complete"; break; fi
  sleep 600
  now=$(total_sz)
  if [ "$now" -eq "$last" ]; then stall=$(( stall + 1 )); else stall=0; fi
  say "  $(printf '%.1f' "$(echo "$now/1048576" | bc -l 2>/dev/null || echo 0)") MB, stall ${stall}x10min"
  last=$now
  if [ "$stall" -ge 3 ]; then say "no progress for 30 min -> taking over"; break; fi
done

# Any part still short -> run the resumable fetcher ourselves (sequential).
short=0
for p in 6 22 23; do
  want=$(( p == 23 ? 175782419 : 175782426 ))
  have=$(stat -c %s "results/drugood/pdl/part_$(printf %02d $p)" 2>/dev/null || echo 0)
  [ "$have" -lt "$want" ] && short=1
done
if [ "$short" -eq 1 ]; then
  say "stage 1b: fetching remaining parts in this process"
  bash scripts/fetch_chembl_resume.sh 6 22 23 || { say "fetch failed"; exit 1; }
fi

# ---------------------------------------------------------------- 2. assemble
DB="$ROOT/results/drugood/chembl_29/chembl_29_sqlite/chembl_29.db"
if [ ! -f "$DB" ]; then
  say "stage 2: assembling archive"
  bash scripts/assemble_chembl.sh || { say "assembly/verification failed"; exit 1; }
else
  say "stage 2: db already extracted at $DB"
fi
[ -f "$DB" ] || { say "db missing after assembly"; exit 1; }

# ---------------------------------------------------------------- 3. curate
if [ ! -f "$ROOT/results/good/CHEMBL_IC50/all.csv" ]; then
  say "stage 3: curating IC50 datasets"
  "$PY" -u scripts/curate_chembl.py --db "$DB" || { say "curate failed"; exit 1; }
else
  say "stage 3: csv already present"
fi

# ---------------------------------------------------------------- 4. split
for pair in "CHEMBL_IC50:all" "CHEMBL_MULTI:multi"; do
  name=${pair%%:*}; csv=${pair##*:}
  out="$ROOT/results/good/$name/scaffold/processed"
  if [ ! -f "$out/scaffold_test.pt" ]; then
    say "stage 4: building $name from $csv.csv"
    "$PY" -u scripts/build_molnet.py \
        --csv "$ROOT/results/good/CHEMBL_IC50/$csv.csv" \
        --smiles-col smiles --label-col y --out "$out" \
      || { say "build failed for $name"; exit 1; }
  else
    say "stage 4: $name already packed"
  fi
done

# ---------------------------------------------------------------- 5. experiments
# (a) phase curve on both ChEMBL arms: does the rho(n) shape hold when the OOD
#     pool is 10x BBBP's 413?
for ds in CHEMBL CHEMBLM; do
  out="$ROOT/results/real_phase_${ds}_scaffold.json"
  [ -f "$out" ] && { say "skip $out (exists)"; continue; }
  say "stage 5a: phase curve $ds"
  OMP_NUM_THREADS=4 "$PY" -u scripts/run_real_phase.py \
      --dataset "$ds" --shift scaffold --seeds 0,1,2 \
      --out "$out" || say "phase failed for $ds"
done

# (b) the 2x3 arm comparison with the chemotype stratum (the coordinate that
#     worked on BBBP) at sizes that BBBP cannot reach
out="$ROOT/results/good_gate_CHEMBL_scaffold.json"
if [ ! -f "$out" ]; then
  say "stage 5b: gate vs off vs full on CHEMBL"
  OMP_NUM_THREADS=4 "$PY" -u scripts/run_good_gate.py \
      --dataset CHEMBL --shift scaffold --strata scaffold \
      --seeds 0,1,2 --supports 128,256,512 --out "$out" || say "gate failed"
fi

say "PIPELINE DONE"
