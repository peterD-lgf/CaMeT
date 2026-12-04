"""A3 (v13-18 plan): re-estimate the regime map with the full evidence grid.

Three-layer law (paper claim, post-E1 revision):
  L1  relational information is present in EVERY cell (E5 MR-RDS, 21/21);
  L2  under budget, CRT fusion gains are near-universal (E1 ep60, 94% pos);
  L3  at convergence, only mechanism-shift targets retain the gain
      (covariate/concept-style target shifts), pure scaffold-covariate
      targets flip negative.

This script assembles the map from existing results:
  - E1 budget snapshots (60/120/240 ep, best-lr by ID-val) per cell;
  - E4 cross-encoder (GraphMAE) converged comparison;
  - per-cell metadata: train budget (n), target size, shift type.

Outputs results/a3_regime_map.json with:
  - per-cell budget curves (best-lr gains at each snapshot);
  - grouped means by shift class x budget;
  - rank correlations (gain vs 1/budget; converged gain vs mechanism flag).
"""
import json

import numpy as np
from scipy import stats

# shift classification: mechanism-shift targets change the p(y|x) mapping or
# the environment assignment process; scaffold splits change only the graph
# support (pure covariate shift on the scaffold axis)
MECH = {"HIV:concept": True, "HIV:covariate": True, "DRUGOOD:scaffold": True,
        "BBBP:scaffold": False, "BACE:scaffold": False,
        "CHEMBL:scaffold": False, "CHEMBLM:scaffold": False}
SHIFT = {"HIV:concept": "concept", "HIV:covariate": "covariate",
         "DRUGOOD:scaffold": "scaffold", "BBBP:scaffold": "scaffold",
         "BACE:scaffold": "scaffold", "CHEMBL:scaffold": "scaffold",
         "CHEMBLM:scaffold": "scaffold"}
NTRAIN = {"BBBP:scaffold": 1631, "BACE:scaffold": 1210, "CHEMBL:scaffold": 961,
          "CHEMBLM:scaffold": 2500, "DRUGOOD:scaffold": 2500,
          "HIV:concept": 2500, "HIV:covariate": 2500}

# ------------------------------------------------------------------ E1 curves
recs = json.load(open("results/e1_sufficiency.json"))
# best-lr per (cell, seed, snap) by ID-val erm_val of the erm arm
best = {}
for r in recs:
    key = (r["cell"], r["seed"], r["snap"])
    if key not in best or r["erm_val"] > best[key]["erm_val"]:
        best[key] = r

cells = sorted(MECH)
curves = {c: {s: [] for s in (60, 120, 240)} for c in cells}
for (c, s, snap), r in best.items():
    curves[c][snap].append(r["fuseFree"] - r["erm"])

print("=== A3 regime map: per-cell best-lr fused-minus-ERM gain by budget ===")
print(f"{'cell':20s} {'mech':>5s} {'n_train':>7s} {'ep60':>8s} {'ep120':>8s} "
      f"{'ep240':>8s}")
table = []
for c in cells:
    row = {"cell": c, "mech": MECH[c], "shift": SHIFT[c],
           "n_train": NTRAIN[c]}
    for s in (60, 120, 240):
        v = np.array(curves[c][s]) * 100
        row[f"gain_ep{s}"] = float(v.mean())
        row[f"pos_ep{s}"] = int((v > 0).sum())
        row[f"n_ep{s}"] = len(v)
    table.append(row)
    print(f"{c:20s} {str(MECH[c]):>5s} {NTRAIN[c]:>7d} "
          f"{row['gain_ep60']:+.2f} ({row['pos_ep60']}/{row['n_ep60']})  "
          f"{row['gain_ep120']:+.2f} ({row['pos_ep120']}/{row['n_ep120']})  "
          f"{row['gain_ep240']:+.2f} ({row['pos_ep240']}/{row['n_ep240']})")

# ------------------------------------------------- law checks (rank based)
# L2: within-cell gain decays with budget -> Spearman(gain, snap) < 0
rhos = []
for c in cells:
    xs, ys = [], []
    for s in (60, 120, 240):
        for g in curves[c][s]:
            xs.append(s)
            ys.append(g)
    rho, p = stats.spearmanr(xs, ys)
    rhos.append(rho)
print(f"\nL2 budget decay: per-cell Spearman(gain, snap): "
      f"mean rho={np.mean(rhos):+.3f}, negative in "
      f"{sum(1 for r in rhos if r < 0)}/{len(rhos)} cells")

# L3: at convergence (ep240), mechanism-shift targets retain gains
mech_g = [r["gain_ep240"] for r in table if r["mech"]]
cov_g = [r["gain_ep240"] for r in table if not r["mech"]]
u, p_mwu = stats.mannwhitneyu(mech_g, cov_g, alternative="greater")
print(f"L3 at ep240: mech-shift mean={np.mean(mech_g):+.2f}pp "
      f"(n={len(mech_g)}), scaffold-covariate mean={np.mean(cov_g):+.2f}pp "
      f"(n={len(cov_g)}), Mann-Whitney p={p_mwu:.4f}")
rho, p_sp = stats.spearmanr([r["mech"] for r in table],
                            [r["gain_ep240"] for r in table])
print(f"    Spearman(mech flag, converged gain) rho={rho:+.3f} p={p_sp:.4f}")

# E4 cross-encoder replication: fuse-ermFT gains (converged-ish protocol)
e4 = json.load(open("results/e4_pretrained.json"))
e4_gain = {}
for r in e4:
    e4_gain.setdefault(r["cell"], []).append(
        (r["fuseFree"] - r["ermFT"]) * 100)
e4_m = {c: float(np.mean(v)) for c, v in e4_gain.items()}
rho2, p2 = stats.spearmanr([MECH[c] for c in e4_m], [e4_m[c] for c in e4_m])
print(f"\nE4 cross-encoder: fused gain mech={np.mean([v for c, v in e4_m.items() if MECH[c]]):+.2f}pp vs "
      f"scaffold={np.mean([v for c, v in e4_m.items() if not MECH[c]]):+.2f}pp, "
      f"Spearman rho={rho2:+.3f} p={p2:.4f}")

out = {"table": table, "L2_spearman_mean_rho": float(np.mean(rhos)),
       "L3_mwu_p": float(p_mwu), "L3_spearman": [float(rho), float(p_sp)],
       "E4_replication": {"gains": e4_m, "spearman": [float(rho2), float(p2)]}}
json.dump(out, open("results/a3_regime_map.json", "w"), indent=1)
print("\nwrote results/a3_regime_map.json")
