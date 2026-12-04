"""Generate variance-carrying markdown rows for the paper tables.

Format decisions (locked 2026-11-26):
- AUROC cells: percentage scale, one decimal, "80.4±0.9" (mean ± sample std
  across seeds, ddof=1).
- Pooled column: mean ± std across all paired units, one decimal.
- Δ columns: pooled paired difference in AUROC points, two decimals, with the
  95% percentile-bootstrap interval of the mean paired difference in brackets
  (seed=7, 5000 resamples; same convention as make_table2.py).

CIGA/GSAT rows are included in Table 1 only when the full 55 (cell, seed)
records are present across results/p0_ciga_gsat_shard*.json.

Output: results/variance_rows.md
"""
import glob
import json
from collections import defaultdict

import numpy as np

CELLS11 = ["BBBP:scaffold", "BACE:scaffold", "HIV:concept",
           "HIV:covariate", "CHEMBL:scaffold", "CHEMBLM:scaffold",
           "DRUGOOD:scaffold", "OGBBACE:scaffold", "OGBBBBP:scaffold",
           "OGBCLINTOX:scaffold", "OGBHIV:scaffold"]
CELLHDR = ["BBBP", "BACE", "HIV-c", "HIV-v", "CHEMBL", "CHEMBLM",
           "DRUGOOD", "OGBBACE", "OGBBBBP", "OGBCLINTOX", "OGBHIV"]
GOOD7 = CELLS11[:7]
GOODHDR = CELLHDR[:7]

ARMS1 = [("erm", "ERM (60 ep)"), ("disco", "DiSCO-core"),
         ("discoCRT", "DiSCO-core+CRT"), ("tsa", "TSA-core"),
         ("tsaCRT", "TSA-core+CRT"), ("psiFree", "ψFree"),
         ("crtFree", "CRT"), ("ciga", "CIGA-core"), ("gsat", "GSAT-core"),
         ("fuseFree", "CaMeT (fuse)")]

ARMS3 = [("erm", "ERM (60 ep)"), ("irm", "IRM"), ("groupdro", "GroupDRO"),
         ("coral", "CORAL"), ("psiFree", "ψFree"), ("crtFree", "CRT"),
         ("fuseFree", "CaMeT (fuse)")]


def boot_ci(v, n=5000, seed=7):
    v = np.asarray(v, float)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(v), size=(n, len(v)))
    return np.percentile(v[idx].mean(axis=1), [2.5, 97.5])


def ms(v):
    """mean ± sample std, percentage scale, one decimal."""
    v = np.asarray(v, float)
    sd = v.std(ddof=1) if len(v) > 1 else 0.0
    return f"{v.mean() * 100:.1f}±{sd * 100:.1f}"


def delta_ci(d):
    d = np.asarray(d, float) * 100
    lo, hi = boot_ci(d)
    sign = "+" if d.mean() >= 0 else "−"
    return f"{sign}{abs(d.mean()):.2f} [{lo:.2f}, {hi:.2f}]"


def table1(units, ciga_gsat):
    """Table 1 rows. units: s1_holm_units.json; ciga_gsat: {(cell,seed): rec}
    or None."""
    by = defaultdict(lambda: defaultdict(dict))
    for r in units:
        by[r["cell"]][r["seed"]].update(r)
    if ciga_gsat:
        for (c, s), rec in ciga_gsat.items():
            by[c][s].update(rec)
    arms = ARMS1 if ciga_gsat else [a for a in ARMS1
                                    if a[0] not in ("ciga", "gsat")]
    rows = []
    for arm, name in arms:
        cells_vals, pooled, diffs = [], [], []
        for c in CELLS11:
            vals = [by[c][s][arm] for s in sorted(by[c])]
            cells_vals.append(ms(vals))
            pooled.extend(vals)
            diffs.extend(by[c][s][arm] - by[c][s]["erm"]
                         for s in sorted(by[c]))
        rows.append("| " + name + " | " + " | ".join(cells_vals)
                    + f" | **{ms(pooled).split('±')[0]}**±{ms(pooled).split('±')[1]}"
                    + " | " + ("+0.00 [+0.00, +0.00]" if arm == "erm"
                               else delta_ci(diffs)) + " |")
    return rows


def table3():
    inv = json.load(open("results/w2_inv_only.json"))
    base = {(r["cell"], r["seed"]): r
            for r in json.load(open("results/sota_crt.json"))
            + json.load(open("results/sota_crt_s5.json"))}
    acc = defaultdict(lambda: defaultdict(dict))
    for r in inv:
        if r["seed"] > 2:
            continue
        b = base.get((r["cell"], r["seed"]))
        if b is None:
            continue
        merged = dict(b)
        merged.update(r)
        acc[r["cell"]][r["seed"]] = merged
    rows = []
    for arm, name in ARMS3:
        cells_vals, pooled, diffs = [], [], []
        for c in GOOD7:
            vals = [acc[c][s][arm] for s in sorted(acc[c])]
            cells_vals.append(ms(vals))
            pooled.extend(vals)
            diffs.extend(acc[c][s][arm] - acc[c][s]["erm"]
                         for s in sorted(acc[c]))
        p = ms(pooled)
        rows.append("| " + name + " | " + " | ".join(cells_vals)
                    + f" | **{p.split('±')[0]}**±{p.split('±')[1]}"
                    + " | " + ("+0.00 [+0.00, +0.00]" if arm == "erm"
                               else delta_ci(diffs)) + " |")
    return rows


def table2(units):
    by = {(r["cell"], r["seed"]): r for r in units}
    pairs = [("fuseFree", "erm", "CaMeT − ERM"),
             ("fuseFree", "disco", "CaMeT − DiSCO-core"),
             ("fuseFree", "tsa", "CaMeT − TSA-core"),
             ("fuseFree", "crtFree", "CaMeT − CRT"),
             ("fuseFree", "psiFree", "CaMeT − ψFree"),
             ("tsaCRT", "tsa", "TSA-core+CRT − TSA-core"),
             ("discoCRT", "disco", "DiSCO-core+CRT − DiSCO-core")]
    rows = []
    for a, b, name in pairs:
        d = np.array([(r[a] - r[b]) for r in by.values()])
        rows.append((name, d))
    return rows


def table5():
    out = {}
    for f, enc in [("results/w3_contrastive.json", "Contrastive"),
                   ("results/e4_pretrained.json", "GraphMAE")]:
        d = json.load(open(f))
        out[enc] = {
            "CaMeT − fine-tuned": np.array([(r["fuseFree"] - r["ermFT"])
                                            for r in d]),
            "CaMeT − ψFree": np.array([(r["fuseFree"] - r["psiFree"])
                                       for r in d]),
            "CaMeT − CRT": np.array([(r["fuseFree"] - r["crtFree"])
                                     for r in d]),
            "ψFree − fine-tuned": np.array([(r["psiFree"] - r["ermFT"])
                                            for r in d]),
        }
    return out


def table8():
    files = [("IMDB-B", "size", "results/n1_imdbb.json"),
             ("IMDB-B", "density", "results/n1_imdbbd.json"),
             ("PROTEINS", "size", "results/n1v2_PROTB_node.json"),
             ("Cora", "degree", "results/n1v3_CORAE_node.json"),
             ("arXiv", "time", "results/n1v4_ARXIVE_node.json")]
    rows = []
    for setting, split, f in files:
        d = json.load(open(f))
        cells = [ms([r[a] for r in d])
                 for a in ("erm", "psiFree", "crtFree", "fuseFree")]
        rows.append((setting, split, cells))
    return rows


def main():
    units = json.load(open("results/s1_holm_units.json"))
    cg = {}
    for f in glob.glob("results/p0_ciga_gsat_shard*.json"):
        for r in json.load(open(f)):
            if r.get("cell"):
                cg[(r["cell"], r["seed"])] = r
    cg = cg if len(cg) == 55 else None
    print(f"# ciga/gsat records: {'55 (included)' if cg else 'incomplete, excluded'}")

    print("\n## Table 1 rows\n")
    for r in table1(units, cg):
        print(r)

    print("\n## Table 2 contrast deltas (Δ [95% CI])\n")
    for name, d in table2(units):
        print(f"| {name} | {delta_ci(d)} | ... | ... |")

    print("\n## Table 3 rows\n")
    for r in table3():
        print(r)

    print("\n## Table 5 (encoder) contrast deltas\n")
    for enc, dcs in table5().items():
        for name, d in dcs.items():
            print(f"| {enc} | {name} | {delta_ci(d)} | ... | ... |")

    print("\n## Table 8 (non-molecular) arm cells\n")
    for setting, split, cells in table8():
        print(f"| {setting} | {split} | ... | ... | " + " | ".join(cells)
              + " | ... | ... |")


if __name__ == "__main__":
    main()
