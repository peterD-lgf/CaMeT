"""One-command statistical layer: every headline number with a 95% CI and a
paired sign-flip test against the gate-off baseline.

Why this exists: TPAMI reviewers ask for (i) uncertainty on every reported
mean, (ii) a paired test on the same seeds, (iii) a single script that
regenerates the numbers.  ``results/tables/main.md`` is produced from the raw
JSONs, never typed by hand.

Paired test: sign-flip permutation over seeds (exact enumeration when
n_seeds <= 12), which assumes only symmetry of the difference distribution
under H0 -- no normality, no equal variances, correct for n as small as 5.

Usage
  python scripts/make_stats.py                 # everything present
  python scripts/make_stats.py --only bbbp
"""
from __future__ import annotations

import argparse
import glob
import itertools
import json
import math
import os
from collections import defaultdict

import numpy as np

TAB_DIR = "results/tables"


# ---------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------
def boot_ci(v, n_boot=5000, seed=0, alpha=0.05):
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if len(v) == 0:
        return float("nan"), float("nan"), float("nan")
    if len(v) == 1:
        return float(v[0]), float(v[0]), float(v[0])
    rng = np.random.RandomState(seed)
    idx = rng.randint(0, len(v), size=(n_boot, len(v)))
    means = v[idx].mean(1)
    return (float(v.mean()), float(np.percentile(means, 100 * alpha / 2)),
            float(np.percentile(means, 100 * (1 - alpha / 2))))


def signflip_p(diffs, max_enum=12, n_perm=20000, seed=0):
    """Two-sided paired permutation p-value (H0: symmetric about 0)."""
    d = np.asarray(diffs, dtype=float)
    d = d[np.isfinite(d)]
    if len(d) < 2:
        return float("nan")
    obs = abs(d.mean())
    n = len(d)
    if n <= max_enum:
        cnt = 0
        tot = 0
        for signs in itertools.product([-1.0, 1.0], repeat=n):
            tot += 1
            if abs(np.dot(signs, d) / n) >= obs - 1e-12:
                cnt += 1
        return cnt / tot
    rng = np.random.RandomState(seed)
    S = rng.choice([-1.0, 1.0], size=(n_perm, n))
    stats = np.abs((S * d).mean(1))
    return float((1 + (stats >= obs - 1e-12).sum()) / (1 + n_perm))


def fmt(v, lo, hi, nd=3):
    return f"{v:.{nd}f} [{lo:.{nd}f}, {hi:.{nd}f}]"


# ---------------------------------------------------------------------------
# loaders: each returns dict[(split, n)] -> list of per-seed rows
# ---------------------------------------------------------------------------
def group_gate(rows, split_key="split", n_key="n"):
    g = defaultdict(list)
    for r in rows:
        g[(r[split_key], r[n_key])].append(r)
    return g


def table_gate(path, label, metrics=("auc_off", "auc_seg", "auc_full")):
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    g = group_gate(rows)
    out = ["", f"### {label}", "",
           "| split | n | seeds | " + " | ".join(
               m.replace("auc_", "") for m in metrics) +
           " | Δ(seg−off) [95% CI] | p |",
           "|---|---|---|" + "---|" * len(metrics) + "---|---|"]
    for (sp, n) in sorted(g, key=lambda k: (k[0] != "ID", k[1])):
        rs = g[(sp, n)]
        cells = []
        for m in metrics:
            v = [r.get(m) for r in rs if r.get(m) is not None]
            cells.append(fmt(*boot_ci(v)))
        d = [r["auc_seg"] - r["auc_off"] for r in rs
             if r.get("auc_seg") is not None]
        p = signflip_p(d)
        dm, dlo, dhi = boot_ci(d)
        out.append(f"| {sp} | {n} | {len(rs)} | " + " | ".join(cells) +
                   f" | {dm:+.3f} [{dlo:+.3f}, {dhi:+.3f}] | {p:.3f} |")
    return "\n".join(out)


def table_2x3(path, label):
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    g = defaultdict(list)
    for r in rows:
        g[(r.get("tier"), r.get("arm", "row"))].append(r)
    tiers = [t for t in ("oracle", "attrib", "learned")
             if any(k[0] == t for k in g)]
    g = {(t, a): v for (t, a), v in g.items()}
    arms = ["off", "seg", "full"]
    split = "OOD" if any("acc_OOD_off" in r for r in rows) else "ID"
    key = lambda t, a: f"acc_{split}_{a}" if f"acc_{split}_{a}" in rows[0] else a
    out = ["", f"### {label} ({split} accuracy, mean [95% CI])", "",
           "| mask tier | " + " | ".join(arms) + " | seg−off | p |",
           "|---|" + "---|" * len(arms) + "---|---|"]
    for t in tiers:
        cells, ds = [], []
        for a in arms:
            v = [r.get(key(t, a), r.get("auc")) for r in g[(t, "row")]]
            v = [x for x in v if x is not None]
            cells.append(fmt(*boot_ci(v)))
        base = {r["seed"]: r.get(key(t, "off"), r.get("auc"))
                for r in g[(t, "row")]}
        seg = {r["seed"]: r.get(key(t, "seg"), r.get("auc"))
               for r in g[(t, "row")]}
        common = sorted(set(base) & set(seg))
        d = [seg[s] - base[s] for s in common]
        out.append(f"| {t} | " + " | ".join(cells) +
                   f" | {np.mean(d):+.3f} | {signflip_p(d):.3f} |")
    return "\n".join(out)


def table_node(prefix="results/node_gate"):
    parts = []
    for sh in ("concept", "covariate"):
        p = f"{prefix}_{sh}.json"
        if not os.path.exists(p):
            continue
        parts.append(table_gate(p, f"node-level / {sh}"))
    return "\n".join(parts) if parts else None


def table_fwer(path):
    if not os.path.exists(path):
        return None
    rows = json.load(open(path))
    keys = [k for k in ("accept", "accept_bh", "accept_bh_split", "accept_seg",
                        "accept_bh_boot", "accept_seg_boot")
            if any(k in r for r in rows)]
    names = {"accept": "level-α", "accept_bh": "BH in-sample",
             "accept_bh_split": "BH split (χ²)", "accept_seg": "segmented",
             "accept_bh_boot": "BH split (boot)",
             "accept_seg_boot": "segmented+boot"}
    out = ["", "### family-wise error (null envs) and power (E6 attr2)", "",
           "| n | " + " | ".join(names[k] for k in keys) + " |",
           "|---|" + "---|" * len(keys)]
    for n in sorted({r["n"] for r in rows}):
        nulls = [r for r in rows if r["n"] == n and r.get("null")]
        alts = [r for r in rows if r["n"] == n and not r.get("null")]
        cells = []
        for k in keys:
            fw = np.mean([len(r[k]) > 0 for r in nulls]) if nulls else float("nan")
            det = np.mean([[2 in r[k] for r in alts]]) if alts else float("nan")
            cells.append(f"{fw:.2f} / {det:.2f}")
        out.append(f"| {n} | " + " | ".join(cells) + " |")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="")
    args = ap.parse_args()
    os.makedirs(TAB_DIR, exist_ok=True)
    blocks = ["# Auto-generated tables (`scripts/make_stats.py`)",
              "",
              "Format: mean [95% bootstrap CI over seeds]. "
              "Δ comes with a paired sign-flip p-value (exact for n≤12).",
              ""]

    # real benchmarks: prefer the 10-seed runs when present
    for ds, label in [("BBBP", "BBBP (unseen scaffold)"),
                      ("HIV", "GOOD-HIV"),
                      ("ZINC", "GOOD-ZINC")]:
        for sh in ("scaffold", "covariate", "concept"):
            for suf, tag in (("_10s", "10 seeds"), ("", "5 seeds")):
                p = f"results/good_gate_{ds}_{sh}{suf}.json"
                if os.path.exists(p):
                    blocks.append(table_gate(p, f"{label} / {sh} — {tag}"))
                    break

    if not args.only or args.only in ("node",):
        t = table_node()
        if t:
            blocks.append(t)
    if not args.only or args.only in ("2x3",):
        for p, lab in (("results/mask_gate_2x3_a.json", "GSC 2×3 (oracle/attrib/learned)"),
                       ("results/mask_gate_2x3_b.json", "GSC 2×3 (rep b)")):
            t = table_2x3(p, lab)
            if t:
                blocks.append(t)
    if not args.only or args.only in ("fwer",):
        t = table_fwer("results/fwer_v12.json")
        if t:
            blocks.append(t)

    txt = "\n".join(b for b in blocks if b)
    open(os.path.join(TAB_DIR, "main.md"), "w", encoding="utf-8").write(txt)
    print(txt[-3000:])
    print(f"\nWROTE {TAB_DIR}/main.md")


if __name__ == "__main__":
    main()
