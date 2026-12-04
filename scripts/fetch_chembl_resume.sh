#!/usr/bin/env bash
# Resumable, retry-forever downloader for the ChEMBL 29 sqlite dump.
#
# Why a custom loop: the EBI link intermittently throttles a single connection
# to 8-70 KB/s, and `curl --retry` gives up on stalled transfers. This script
# appends to fixed-size range chunks (idempotent, verifiable by byte count) and
# keeps cycling until every chunk matches its expected length.
#
#   bash scripts/fetch_chembl_resume.sh            # one worker, all parts
#   bash scripts/fetch_chembl_resume.sh 6 22 23    # only these parts
#
# Run one process per part to get parallel streams, e.g.
#   for p in 6 22 23; do bash scripts/fetch_chembl_resume.sh $p & done; wait
#
# Chunk geometry is fixed by the server's Content-Length (4 218 778 217 B) and
# must not change: parts 00..21 on disk were fetched with CHUNK=175782426.
set -u

URL="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_29/chembl_29_sqlite.tar.gz"
TOTAL=4218778217
CHUNK=175782426
DIR="$(cd "$(dirname "$0")/.." && pwd)/results/drugood/pdl"
NPARTS=$(( (TOTAL + CHUNK - 1) / CHUNK ))

mkdir -p "$DIR"
cd "$DIR" || exit 1

# part indices to work on: explicit list from argv, else all parts
WANT=()
if [ "$#" -eq 0 ]; then
  for (( i=0; i<NPARTS; i++ )); do WANT+=("$i"); done
else
  for a in "$@"; do WANT+=("$((10#$a))"); done
fi

part_len() {   # expected bytes of part $1
  local i=$1 start=$(( $1 * CHUNK )) end=$(( $1 * CHUNK + CHUNK - 1 ))
  [ "$end" -ge "$TOTAL" ] && end=$(( TOTAL - 1 ))
  echo $(( end - start + 1 ))
}

have_len() {   # current bytes of part $1 (0 if missing)
  local f; f=$(printf "part_%02d" "$1")
  [ -f "$f" ] && stat -c %s "$f" || echo 0
}

fetch_part() { # blocking, one attempt
  local i=$1 want have f start
  want=$(part_len "$i"); have=$(have_len "$i"); f=$(printf "part_%02d" "$i")
  start=$(( i * CHUNK ))
  curl -sS -L --connect-timeout 30 --max-time 600 \
       -H "Range: bytes=$(( start + have ))-$(( start + want - 1 ))" \
       "$URL" >> "$f" 2>/dev/null
}

echo "[$(date '+%F %T')] working on parts [${WANT[*]}] of $NPARTS; total=$TOTAL"
round=0
while :; do
  round=$(( round + 1 ))
  pending=0
  for i in "${WANT[@]}"; do
    want=$(part_len "$i"); have=$(have_len "$i")
    if [ "$have" -ge "$want" ]; then continue; fi
    pending=$(( pending + 1 ))
    echo "[$(date '+%F %T')] r$round part_$(printf %02d "$i") $have/$want ($(( (100*have)/want ))%)"
    fetch_part "$i"
    after=$(have_len "$i")
    echo "[$(date '+%F %T')] r$round part_$(printf %02d "$i") -> $after (+$(( after - have ))B)"
    # a stalled transfer gives back nothing; sleep a little before retrying so
    # we do not hammer a throttled endpoint
    if [ "$after" -le "$have" ]; then sleep 20; fi
  done

  if [ "$pending" -eq 0 ]; then
    echo "[$(date '+%F %T')] ALL ASSIGNED PARTS COMPLETE"
    break
  fi
done

# Only the last worker to finish matters; assembly is a separate script so an
# interrupted download never leaves a half-written archive behind.
echo "[$(date '+%F %T')] done"
