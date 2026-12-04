# -*- coding: utf-8 -*-
"""P2-4 merge: compare paper-specified (official config) DiSCO/TSA against the
unified-budget faithful-core ports and CaMeT on the three representative cells.

DiSCO follows the official protocol's validation-based lr selection: runs at
lr=1e-3 (results/p2_official_shard*.json, best val parsed from the matching
.log) and lr=5e-4 (results/p2_official_lr5e4_shard*.json, disco_val stored in
the record); per (cell, seed) the config with the higher validation AUROC wins.

Reads those plus results/s1_holm_units.json,
writes results/p2_official_config_summary.{json,md}.
"""
import glob
import json
import os
import re
import numpy as np

CELLS = ["BBBP:scaffold", "BACE:scaffold", "OGBCLINTOX:scaffold"]

core = {}
for r in json.load(open("results/s1_holm_units.json")):
    if r["cell"] in CELLS:
        core[(r["cell"], r["seed"])] = r


def parse_vals_from_log(path):
    """Best val AUROC per (cell, seed) from a base-run log file."""
    out = {}
    cur = None
    for ln in open(path, encoding="utf8", errors="ignore"):
        m = re.search(r"\[(\S+:\S+) s(\d+)\] DiSCO-official", ln)
        if m:
            cur = (m.group(1), int(m.group(2)))
            out.setdefault(cur, 0.0)
            continue
        m = re.search(r"disco-off ep\d+ loss \S+ val ([\d.]+)", ln)
        if m and cur:
            out[cur] = max(out[cur], float(m.group(1)))
    return out


# ---- collect DiSCO configs: {(cell, seed): [(lr, val, target_auroc), ...]}
configs = {}
off = {}          # TSA/ERM live in the base (lr=1e-3) shards
for f in glob.glob("results/p2_official_shard*.json"):
    logf = f.replace(".json", ".log")
    vals = parse_vals_from_log(logf) if os.path.exists(logf) else {}
    for r in json.load(open(f)):
        key = (r["cell"], r["seed"])
        off[key] = r
        if "disco_official" in r:
            v = r.get("disco_val", vals.get(key, 0.0))
            configs.setdefault(key, []).append(
                (r.get("disco_lr", 1e-3), v, r["disco_official"]))
for f in glob.glob("results/p2_official_lr5e4_shard*.json"):
    for r in json.load(open(f)):
        key = (r["cell"], r["seed"])
        if "disco_official" in r:
            configs.setdefault(key, []).append(
                (r.get("disco_lr", 5e-4), r.get("disco_val", 0.0),
                 r["disco_official"]))

# ---- validation-based selection (official protocol)
disco_sel, sel_lr = {}, {}
for key, cands in configs.items():
    lr, v, a = max(cands, key=lambda t: t[1])
    disco_sel[key] = a
    sel_lr[key] = lr

ready = [(c, s) for c in CELLS for s in range(5)
         if (c, s) in off and (c, s) in disco_sel]
missing = [(c, s) for c in CELLS for s in range(5) if (c, s) not in off]
print(f"base records: {len(off)}/15, DiSCO configs: {len(configs)}, "
      f"missing: {missing}")
n1e3 = sum(1 for k in ready if sel_lr.get(k) == 1e-3)
print(f"lr selection over ready units: lr=1e-3 wins {n1e3}, "
      f"lr=5e-4 wins {len(ready) - n1e3}")

lines = ["# P2-4 official-config re-run (3 cells x 5 seeds)",
         "",
         "AUROC on target split. `core` = unified-budget faithful-core port",
         "(Table 1); `official` = paper-specified configuration re-run.",
         "DiSCO-official selects lr in {1e-3, 5e-4} per (cell, seed) by",
         "validation AUROC, a subset of the official tuning grid "
         "{1e-3, 5e-4, 1e-4}.",
         "",
         "| cell | ERM | DiSCO-core | DiSCO-official | TSA-core | "
         "TSA-official | CaMeT |",
         "|---|---|---|---|---|---|---|"]

rows = {}
for c in CELLS:
    v = {k: [] for k in ("erm", "disco", "tsa", "fuseFree",
                         "disco_official", "tsa_official")}
    for s in range(5):
        if (c, s) not in off or (c, s) not in disco_sel:
            continue
        for k in ("erm", "disco", "tsa", "fuseFree"):
            v[k].append(core[(c, s)][k])
        v["disco_official"].append(disco_sel[(c, s)])
        v["tsa_official"].append(off[(c, s)]["tsa_official"])
    rows[c] = {k: (float(np.mean(x)), float(np.std(x, ddof=1)))
               for k, x in v.items() if x}
    if "erm" not in rows[c]:
        lines.append("| {} | pending | | | | | |".format(c))
        continue
    m = rows[c]
    lines.append(
        "| {} | {:.4f}±{:.4f} | {:.4f}±{:.4f} | **{:.4f}±{:.4f}** | "
        "{:.4f}±{:.4f} | **{:.4f}±{:.4f}** | {:.4f}±{:.4f} |".format(
            c,
            m["erm"][0], m["erm"][1],
            m["disco"][0], m["disco"][1],
            m["disco_official"][0], m["disco_official"][1],
            m["tsa"][0], m["tsa"][1],
            m["tsa_official"][0], m["tsa_official"][1],
            m["fuseFree"][0], m["fuseFree"][1]))


def paired(get_off, k_core):
    return np.array([(get_off((c, s)) - core[(c, s)][k_core]) * 100
                     for c, s in ready])


dd = paired(lambda k: disco_sel[k], "disco")
dt = paired(lambda k: off[k]["tsa_official"], "tsa")
dc = paired(lambda k: disco_sel[k], "fuseFree")
n = len(ready)
lines += ["",
          f"## Paired deltas (AUROC points, n={n})",
          "",
          "| contrast | mean | std | positive |",
          "|---|---|---|---|",
          f"| DiSCO-official − DiSCO-core | {dd.mean():+.2f} | "
          f"{dd.std(ddof=1):.2f} | {(dd > 0).sum()}/{n} |",
          f"| TSA-official − TSA-core | {dt.mean():+.2f} | "
          f"{dt.std(ddof=1):.2f} | {(dt > 0).sum()}/{n} |",
          f"| DiSCO-official − CaMeT | {dc.mean():+.2f} | "
          f"{dc.std(ddof=1):.2f} | {(dc > 0).sum()}/{n} |",
          f"| TSA-official − CaMeT | {dt.mean():+.2f} | "
          f"{dt.std(ddof=1):.2f} | {(dt > 0).sum()}/{n} |",
          ]

verdict = []
verdict.append(
    f"DiSCO-official {'IMPROVES over' if dd.mean() > 0 else 'does NOT improve over'} "
    f"the core port ({dd.mean():+.2f} pp); "
    f"{'ABOVE' if dc.mean() > 0 else 'BELOW'} CaMeT ({dc.mean():+.2f} pp).")
verdict.append(
    f"TSA-official {'IMPROVES over' if dt.mean() > 0 else 'does NOT improve over'} "
    f"the core port ({dt.mean():+.2f} pp); "
    f"{'ABOVE' if dt.mean() > 0 else 'BELOW'} CaMeT ({dt.mean():+.2f} pp).")
lines += ["", "## Verdict", ""] + ["- " + v for v in verdict]

out = dict(cells=CELLS, n=n, rows=rows, sel_lr={str(k): v for k, v in
                                                sel_lr.items()},
           deltas=dict(disco_off_vs_core=float(dd.mean()),
                       tsa_off_vs_core=float(dt.mean()),
                       disco_off_vs_camet=float(dc.mean()),
                       tsa_off_vs_camet=float(dt.mean())),
           verdict=verdict)
json.dump(out, open("results/p2_official_config_summary.json", "w"),
          indent=1)
open("results/p2_official_config_summary.md", "w").write("\n".join(lines))
print("\n".join(lines[-14:]))
