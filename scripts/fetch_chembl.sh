#!/usr/bin/env bash
# Finish the stalled chembl_29 parts with many small parallel ranged requests.
#
# EBI throttles single connections hard once a transfer is large; per-request
# throughput is ~10-70 KB/s while the aggregate of 12-24 connections is far
# better.  Chunks are fetched to separate files and appended in order, so a
# dead chunk costs 4 MB, not the whole part.
set -u
DIR=results/drugood/pdl
URL="https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/chembl_29/chembl_29_sqlite.tar.gz"
TOTAL=4218778217
N=24
CHUNK=$(( (TOTAL + N - 1) / N ))
STEP=$((4*1024*1024))
WORK=/tmp/dlchunks
mkdir -p "$WORK"

for tag in 06 22 23; do
  idx=$((10#$tag))
  s=$((idx*CHUNK))
  e=$(( (idx+1)*CHUNK - 1 )); [ "$e" -ge "$TOTAL" ] && e=$((TOTAL-1))
  want=$((e-s+1))
  have=$(stat -c %s "$DIR/part_$tag")
  [ "$have" -ge "$want" ] && { echo "part_$tag already complete"; continue; }
  echo "part_$tag $have/$want"

  # build the chunk list for the remaining tail
  rm -f "$WORK"/*"$tag"*
  off=$have; i=0
  while [ "$off" -lt "$want" ]; do
    sz=$STEP; [ $((off+sz)) -gt "$want" ] && sz=$((want-off))
    echo "$off $sz" >> "$WORK/list_$tag"
    off=$((off+sz)); i=$((i+1))
  done
  echo "  $i chunks"

  fetch_one() {
    local tag="$1" off="$2" sz="$3"
    local out="$WORK/c_${tag}_${off}"
    [ -s "$out" ] && [ "$(stat -c %s "$out")" -eq "$sz" ] && return 0
    local t
    for t in 1 2 3 4 5; do
      curl -s --max-time 300 -r $((s+off))-$((s+off+sz-1)) -o "$out.part" "$URL"
      if [ "$(stat -c %s "$out.part" 2>/dev/null || echo 0)" -eq "$sz" ]; then
        mv "$out.part" "$out"; return 0
      fi
      sleep 2
    done
    echo "FAIL $tag $off $sz"
    return 1
  }
  export -f fetch_one
  export WORK URL s

  : > "$WORK/partial_$tag"
  while read -r off sz; do echo "$tag $off $sz"; done < "$WORK/list_$tag" \
    | xargs -P 12 -L 1 bash -c 'fetch_one "$0" "$1" "$2"'

  # assemble in order
  cp "$DIR/part_$tag" "$DIR/part_$tag.base"
  while read -r off sz; do
    out="$WORK/c_${tag}_${off}"
    if [ ! -s "$out" ]; then echo "MISSING $out -> abort $tag"; cp "$DIR/part_$tag.base" "$DIR/part_$tag"; break; fi
    cat "$out" >> "$DIR/part_$tag"
  done < "$WORK/list_$tag"
  rm -f "$DIR/part_$tag.base"
  echo "part_$tag now $(stat -c %s "$DIR/part_$tag")/$want"
done
echo TAIL_DONE
