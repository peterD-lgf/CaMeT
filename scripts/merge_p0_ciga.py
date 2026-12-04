"""Merge the CIGA/GSAT-core runs into the Table-1 family: per-cell means,
pooled means, paired contrasts against ERM with percentile bootstrap CIs and
Holm correction over the new family of two contrasts.

Inputs : results/p0_ciga_gsat.json (per cell/seed), results/s1_holm_units.json
         (the 55 paired units of Table 1, per-seed arm AUROCs)
Outputs: results/p0_ciga_gsat_summary.json, results/p0_ciga_gsat_summary.md
"""
from __future__ import annotations

import json
from itertools import combinations

import numpy as np

CELLS = ["BBBP:scaffold", "BACE:scaffold", "HIV:concept", "HIV:covariate",
         "CHEMBL:scaffold", "CHEMBLM:scaffold", "DRUGOOD:scaffold",
         "OGBBACE:scaffold", "OGBBBBP:scaffold", "OGBCLINTOX:scaffold",
         "OGBHIV:scaffold"]
ARMS = ["ciga", "gsat"]


def main():
    import glob
    new = {}
    for f in sorted(glob.glob("results/p0_ciga_gsat_shard*.json")):
        if "summary" in f:
            continue
        for r in json.load(open(f)):
            new[(r["cell"], r["seed"])] = r
    units = json.load(open("results/s1_holm_units.json"))
    key = new

    cells = [c for c in CELLS if all((c, s) in key for s in range(5))]
    missing = [c for c in CELLS if c not in cells]
    out = {"cells": {}, "pooled": {}, "contrasts": [], "missing": missing}

    # per-cell means and pooled means over the complete cells
    for arm in ARMS:
        vals = [np.mean([key[(c, s)][arm] for s in range(5)]) for c in cells]
        out["pooled"][arm] = round(float(np.mean(vals)) * 100, 2)
    for c in cells:
        out["cells"][c] = {
            arm: round(float(np.mean([key[(c, s)][arm] for s in range(5)]))
                       * 100, 2)
            for arm in ARMS}
        out["cells"][c]["erm"] = round(float(np.mean(
            [u["erm"] for u in units if u["cell"] == c])) * 100, 2)

    # paired units restricted to the complete cells (5 seeds each)
    used = {(c, s) for c in cells for s in range(5)}
    paires = [u for u in units if (u["cell"], u["seed"]) in used]
    out["n_units"] = len(paires)

    def boot_ci(d, n=5000, seed=0):
        rng = np.random.RandomState(seed)
        bs = [rng.choice(d, len(d), replace=True).mean() for _ in range(n)]
        return [round(float(x), 2) for x in np.percentile(bs, [2.5, 97.5])]

    # paired permutation p-values, then Holm over the two contrasts
    rng = np.random.RandomState(7)
    raw = []
    for arm in ARMS:
        d = np.array([(key[(u["cell"], u["seed"])][arm] - u["erm"]) * 100
                      for u in paires])
        obs = d.mean()
        null = np.array([(d * rng.choice([-1, 1], len(d))).mean()
                         for _ in range(20000)])
        p = float((np.abs(null) >= abs(obs)).mean())
        raw.append(dict(contrast="%s - ERM" % arm, delta=round(float(obs), 2),
                        pos=int((d > 0).sum()), n=len(d),
                        ci=boot_ci(d), p_perm=p))
    order = np.argsort([r["p_perm"] for r in raw])
    m = len(raw)
    for rank, idx in enumerate(order):
        raw[idx]["p_holm"] = round(min(1.0, raw[idx]["p_perm"] * (m - rank)), 6)
    out["contrasts"] = raw
    for arm in ARMS:
        d = np.array([(key[(u["cell"], u["seed"])][arm] - u["erm"]) * 100
                      for u in paires])
        per_cell = {}
        erm_of = {(u["cell"], u["seed"]): u["erm"] for u in units}
        for c in cells:
            dc = np.array([(key[(c, s)][arm] - erm_of[(c, s)]) * 100
                           for s in range(5)])
            per_cell[c] = dict(mean=round(float(dc.mean()), 2),
                               ci=boot_ci(dc, 2000, seed=3),
                               pos=int((dc > 0).sum()))
        out["per_cell_" + arm] = per_cell

    json.dump(out, open("results/p0_ciga_gsat_summary.json", "w"), indent=1)
    md = ["# CIGA / GSAT-core at the unified 60-epoch budget", ""]
    md.append("cells: %d, seeds: 5, paired units: %d" % (len(cells),
                                                          out["n_units"]))
    md.append("")
    md.append("| arm | " + " | ".join(c.split(":")[0] for c in cells)
              + " | pooled |")
    md.append("|---" * (len(cells) + 2) + "|")
    for arm in ["erm"] + ARMS:
        row = [out["cells"][c].get(arm, "") for c in cells]
        pooled = (round(float(np.mean([out["cells"][c]["erm"]
                                       for c in cells])), 2)
                  if arm == "erm" else out["pooled"][arm])
        md.append("| %s | %s | %s |" % (arm, " | ".join(str(x) for x in row),
                                        pooled))
    md.append("")
    for r in out["contrasts"]:
        md.append("- %s: %+0.2f pp, CI %s, %d/%d positive, p_perm %.4g, "
                  "p_holm %.4g" % (r["contrast"], r["delta"], r["ci"],
                                   r["pos"], r["n"], r["p_perm"],
                                   r["p_holm"]))
    if missing:
        md.append("")
        md.append("incomplete cells (excluded): " + ", ".join(missing))
    open("results/p0_ciga_gsat_summary.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
