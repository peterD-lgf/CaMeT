"""v13-19 W2/W3/W4 report: pooled paired permutation tests + Holm.

W2  invariant-learning baselines (IRM/GroupDRO/CORAL) vs ERM, and their
    combination with CaMeT readout, paired on (cell, seed) against the
    existing sota_crt results.
W3  second pretrained encoder (SimGRACE-lite contrastive) -- same four-arm
    protocol as E4 (GraphMAE), plus cross-encoder agreement of the
    budget-regime law.
W4  ogbg-molpcba multi-label (mean AP) -- four arms.
"""
import json
import os

import numpy as np

RNG = np.random.default_rng(42)
NPERM = 20000


def perm_p(v):
    v = np.asarray(v, dtype=float)
    obs = v.mean()
    signs = RNG.choice([-1, 1], size=(NPERM, len(v)))
    pm = (signs * v).mean(axis=1)
    p = (np.sum(pm >= obs) + 1) / (NPERM + 1) if obs >= 0 \
        else (np.sum(pm <= obs) + 1) / (NPERM + 1)
    return obs, float(p), int((v > 0).sum()), len(v)


def holm(rows):
    rows = sorted(rows, key=lambda r: r[1])
    m = len(rows)
    out = []
    for i, (name, p, obs, pos, n) in enumerate(rows):
        out.append(dict(pair=name, mean=obs, pos=f"{pos}/{n}",
                        raw_p=p, holm_p=min(1.0, (m - i) * p)))
    return out


def fmt(rows):
    lines = ["| 对比 | 池化差 | 正向 | raw p | Holm p |",
             "|---|---|---|---|---|"]
    for r in rows:
        lines.append(f"| {r['pair']} | {r['mean']:+.4f} | {r['pos']} | "
                     f"{r['raw_p']:.5f} | {r['holm_p']:.5f} |")
    return lines


# ---------------------------------------------------------------- W2
def w2():
    p = "results/w2_inv_only.json"
    if not os.path.exists(p):
        return None, "W2 data missing"
    inv = json.load(open(p))
    base = json.load(open("results/sota_crt.json")) + \
        json.load(open("results/sota_crt_s5.json"))
    lut = {(r["cell"], r["seed"]): r for r in base}

    pairs = ["irm-erm", "groupdro-erm", "coral-erm",
             "fuse-irm", "fuse-groupdro", "fuse-coral"]
    pool = {k: [] for k in pairs}
    cellmeans = {}
    for r in inv:
        b = lut.get((r["cell"], r["seed"]))
        if b is None:
            continue
        key = r["cell"]
        cellmeans.setdefault(key, {})
        for a in ("irm", "groupdro", "coral"):
            cellmeans[key][a] = cellmeans[key].get(a, []) + [r[a]]
            pool[f"{a}-erm"].append(r[a] - b["erm"])
            pool[f"fuse-{a}"].append(b["fuseFree"] - r[a])
        cellmeans[key]["fuseFree"] = cellmeans[key].get("fuseFree", []) + \
            [b["fuseFree"]]
        cellmeans[key]["erm"] = cellmeans[key].get("erm", []) + [b["erm"]]

    rows = []
    for k in pairs:
        if not pool[k]:
            continue
        obs, pv, pos, n = perm_p(pool[k])
        rows.append((k, pv, obs, pos, n))
    rows = holm(rows)
    cm = {c: {a: float(np.mean(v)) for a, v in d.items()}
          for c, d in cellmeans.items()}
    return dict(rows=rows, cellmeans=cm), None


# ---------------------------------------------------------------- W3
def w3():
    p = "results/w3_contrastive.json"
    if not os.path.exists(p):
        return None, "W3 data missing"
    con = json.load(open(p))
    mae = json.load(open("results/e4_pretrained.json"))
    arms = ["psiFree", "fuseFree", "crtFree", "ermFT"]

    def table(rows):
        cells = sorted(set(r["cell"] for r in rows))
        d = {c: {a: [] for a in arms} for c in cells}
        for r in rows:
            for a in arms:
                d[r["cell"]][a].append(r[a])
        return d

    dc, dm = table(con), table(mae)
    pairs = ["fuseFree-ermFT", "fuseFree-crtFree", "fuseFree-psiFree",
             "psiFree-ermFT"]
    rows, cellmeans = [], {}
    for tag, dd in (("contrastive", dc), ("graphmae", dm)):
        pool = {k: [] for k in pairs}
        for c in sorted(dd):
            cellmeans.setdefault(tag, {})[c] = {
                a: float(np.mean(dd[c][a])) for a in arms if dd[c][a]}
            for k in pairs:
                a, b = k.split("-")
                if dd[c][a] and dd[c][b]:
                    n = min(len(dd[c][a]), len(dd[c][b]))
                    pool[k] += [dd[c][a][i] - dd[c][b][i] for i in range(n)]
        raw = []
        for k in pairs:
            if not pool[k]:
                continue
            obs, pv, pos, nn = perm_p(pool[k])
            raw.append((f"{tag}:{k}", pv, obs, pos, nn))
        rows += holm(raw)

    # cross-encoder agreement of per-cell best arm
    agree = {}
    for c in sorted(set(dc) & set(dm)):
        bc = max(arms, key=lambda a: np.mean(dc[c][a]))
        bm = max(arms, key=lambda a: np.mean(dm[c][a]))
        agree[c] = dict(contrastive=bc, graphmae=bm, same=bc == bm)
    n_same = sum(v["same"] for v in agree.values())
    # gain (fuse - ermFT) correlation across encoders
    g_c, g_m = [], []
    for c in sorted(set(dc) & set(dm)):
        g_c.append(np.mean(dc[c]["fuseFree"]) - np.mean(dc[c]["ermFT"]))
        g_m.append(np.mean(dm[c]["fuseFree"]) - np.mean(dm[c]["ermFT"]))
    rho = float(np.corrcoef(g_c, g_m)[0, 1]) if len(g_c) > 2 else float("nan")
    return dict(rows=rows, cellmeans=cellmeans, agree=agree,
                n_same=f"{n_same}/{len(agree)}",
                corr_gain_across_encoders=rho), None


# ---------------------------------------------------------------- W4
def w4():
    p = "results/w4_molpcba.json"
    if not os.path.exists(p):
        return None, "W4 data missing"
    rows = json.load(open(p))
    arms = ["erm", "psiFree", "crtFree", "fuseFree"]
    pairs = ["fuseFree-erm", "fuseFree-crtFree", "fuseFree-psiFree",
             "crtFree-erm"]
    pool = {k: [] for k in pairs}
    for r in rows:
        for k in pairs:
            a, b = k.split("-")
            pool[k].append(r[a] - r[b])
    out = []
    for k in pairs:
        obs, pv, pos, n = perm_p(pool[k])
        out.append(dict(pair=k, mean=obs, pos=f"{pos}/{n}", raw_p=pv,
                        holm_p=pv))
    means = {a: float(np.mean([r[a] for r in rows])) for a in arms}
    return dict(rows=out, means=means, per_seed=rows), None


def main():
    md = ["# v13-19 W2/W3/W4 报告（CaMeT 补齐清单）", ""]

    r2, e2 = w2()
    md += ["## W2：不变学习基线（IRM / GroupDRO / CORAL）", ""]
    if e2:
        md += [f"（{e2}）", ""]
    else:
        md += fmt(r2["rows"])
        md += ["", "### 分格均值", "", "| cell | erm | irm | groupdro | coral | fuseFree |",
               "|---|---|---|---|---|---|"]
        for c, d in sorted(r2["cellmeans"].items()):
            md.append(f"| {c} | {d.get('erm', float('nan')):.4f} | "
                      f"{d.get('irm', float('nan')):.4f} | "
                      f"{d.get('groupdro', float('nan')):.4f} | "
                      f"{d.get('coral', float('nan')):.4f} | "
                      f"{d.get('fuseFree', float('nan')):.4f} |")
        json.dump(r2, open("results/w2_report.json", "w"), indent=1)

    r3, e3 = w3()
    md += ["", "## W3：第二预训练编码器（SimGRACE-lite 对比式）", ""]
    if e3:
        md += [f"（{e3}）", ""]
    else:
        md += fmt(r3["rows"])
        md += ["", f"逐格最优臂一致：{r3['n_same']}；"
               f"增益（fuse−ermFT）跨编码器相关 ρ={r3['corr_gain_across_encoders']:.3f}",
               "", "| cell | 对比式最优 | GraphMAE 最优 | 一致 |",
               "|---|---|---|---|"]
        for c, v in sorted(r3["agree"].items()):
            md.append(f"| {c} | {v['contrastive']} | {v['graphmae']} | "
                      f"{'✓' if v['same'] else '✗'} |")
        json.dump(r3, open("results/w3_report.json", "w"), indent=1)

    r4, e4x = w4()
    md += ["", "## W4：ogbg-molpcba 多标签（mean AP，官方 split）", ""]
    if e4x:
        md += [f"（{e4x}）", ""]
    else:
        md += fmt(r4["rows"])
        md += ["", "四臂均值：" + "　".join(
            f"{a}={v:.4f}" for a, v in r4["means"].items())]
        json.dump(r4, open("results/w4_report.json", "w"), indent=1)

    open("results/v13_19_w234.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
