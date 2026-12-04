"""Merge sharded run_fwer outputs (a/b) into one file and print the summary.

Placeholder for a real merge when the shards were produced by separate
processes: we only need to concatenate the per-record lists and re-run the
same summarisation as run_fwer.summarize.
"""
from __future__ import annotations

import json
import sys

import numpy as np


def summarize(recs, supports):
    keys = [k for k in ("accept", "accept_bh", "accept_bh_split", "accept_seg",
                        "accept_bh_boot", "accept_seg_boot")
            if any(k in r for r in recs)]
    print("\n n | " + " | ".join(f"{k}  FWER/|A|/E6det" for k in keys))
    for n in supports:
        null = [r for r in recs if r["n"] == n and r.get("null")]
        alt = [r for r in recs if r["n"] == n and not r.get("null")]
        cells = []
        for k in keys:
            fw = np.mean([len(r[k]) > 0 for r in null])
            sz = np.mean([len(r[k]) for r in null])
            det = np.mean([[2 in r[k] for r in alt]]) if alt else float("nan")
            cells.append(f"{fw:.2f}/{sz:.2f}/{det:.2f}")
        print(f"{n:3d} | " + " | ".join(cells))


def main():
    out = sys.argv[1] if len(sys.argv) > 1 else "results/fwer_v12.json"
    shards = sys.argv[2:] or ["results/fwer_v12_a.json", "results/fwer_v12_b.json"]
    recs = []
    for p in shards:
        try:
            recs += json.load(open(p))
            print(f"loaded {p}: {len(json.load(open(p)))} records")
        except FileNotFoundError:
            print(f"missing {p}")
    json.dump(recs, open(out, "w"), indent=1)
    sup = sorted({r["n"] for r in recs})
    summarize(recs, sup)
    print("\nWROTE", out)


if __name__ == "__main__":
    main()
