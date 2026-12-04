"""Finish the chembl_29 download by appending small byte ranges.

The 24-way parallel split stalled on three parts; a plain ``curl -C -`` on the
whole 4.2 GB file restarts from zero whenever the connection is throttled, and
``curl -r`` cannot resume.  So the remaining tail of each incomplete part is
fetched as independent 8 MB ranged requests and appended in order -- every
request is idempotent and retry-safe, so a throttle costs at most 8 MB.

Usage: python scripts/fetch_chembl_tail.py [--parts 06,22,23]
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import urllib.request

TOTAL = 4218778217
N = 24
CHUNK = (TOTAL + N - 1) // N
URL = ("https://ftp.ebi.ac.uk/pub/databases/chembl/ChEMBLdb/releases/"
       "chembl_29/chembl_29_sqlite.tar.gz")
DIR = "results/drugood/pdl"
STEP = 8 * 1024 * 1024


def span(idx: int):
    s = idx * CHUNK
    e = min((idx + 1) * CHUNK - 1, TOTAL - 1)
    return s, e


def fetch(url, a, b, tries=4):
    for t in range(tries):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={a}-{b}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) == b - a + 1:
                return data
            print(f"    short read {len(data)}/{b - a + 1}, retry", flush=True)
        except Exception as exc:                       # noqa: BLE001
            print(f"    err {exc}, retry {t + 1}/{tries}", flush=True)
        time.sleep(2 + 3 * t)
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts", default="06,22,23")
    args = ap.parse_args()
    for tag in args.parts.split(","):
        idx = int(tag)
        path = os.path.join(DIR, f"part_{idx:02d}")
        s, e = span(idx)
        want = e - s + 1
        have = os.path.getsize(path) if os.path.exists(path) else 0
        print(f"part_{idx:02d} {have}/{want}", flush=True)
        while have < want:
            b = min(have + STEP - 1, want - 1)
            data = fetch(URL, s + have, s + b)
            if data is None:
                print(f"  ABORT part_{idx:02d} at {have}/{want}", flush=True)
                return 1
            with open(path, "ab") as f:
                f.write(data)
            have += len(data)
            print(f"  part_{idx:02d} {have}/{want} ({100 * have / want:.0f}%)",
                  flush=True)
        print(f"  part_{idx:02d} COMPLETE ({have} bytes)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
