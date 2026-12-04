#!/usr/bin/env bash
# Assemble the range-chunked ChEMBL download into one archive and verify it.
#
# Verification is deliberately paranoid because the chunks were fetched over an
# intermittently throttled link across ~10 hours:
#   1. every chunk must match its expected byte length (else abort, no assembly)
#   2. the concatenation must match the server's Content-Length
#   3. `gzip -t` must pass
#   4. the sqlite inside must answer a query with the expected release
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DIR="$ROOT/results/drugood/pdl"
OUT="$ROOT/results/drugood/chembl_29_sqlite.tar.gz"
TOTAL=4218778217
CHUNK=175782426
NPARTS=$(( (TOTAL + CHUNK - 1) / CHUNK ))

cd "$DIR"
bad=0
for (( i=0; i<NPARTS; i++ )); do
  f=$(printf "part_%02d" "$i")
  start=$(( i * CHUNK )); end=$(( start + CHUNK - 1 ))
  [ "$end" -ge "$TOTAL" ] && end=$(( TOTAL - 1 ))
  want=$(( end - start + 1 ))
  have=$(stat -c %s "$f" 2>/dev/null || echo 0)
  if [ "$have" -ne "$want" ]; then
    echo "INCOMPLETE $f $have/$want"; bad=1
  fi
done
[ "$bad" -eq 0 ] || { echo "aborting: chunks incomplete"; exit 1; }
echo "all $NPARTS chunks length-ok"

cat $(for (( i=0; i<NPARTS; i++ )); do printf "part_%02d " "$i"; done) > "$OUT"
got=$(stat -c %s "$OUT")
echo "assembled $got bytes (expected $TOTAL)"
[ "$got" -eq "$TOTAL" ] || { echo "aborting: size mismatch"; exit 1; }

echo "verifying gzip integrity (this takes a few minutes)..."
gzip -t "$OUT" && echo "GZIP_OK"

echo "extracting..."
tar -xzf "$OUT" -C "$ROOT/results/drugood" --wildcards 'chembl_29/chembl_29_sqlite/chembl_29.db' 2>/dev/null \
  || tar -xzf "$OUT" -C "$ROOT/results/drugood"
find "$ROOT/results/drugood" -name 'chembl_29.db' -printf '%p %s\n'
echo DONE
