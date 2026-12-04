"""N3 (v13-19 post-check): task-level uncertainty for W4 (ogbg-molpcba).

W4 had only 3 seeds and no CI, so the +20.9% psiFree gain and the
"no CRT increment" claim were reported without uncertainty.  With the
per-task AP vectors (results/w4_molpcba_ap_s{0,1,2}.npz) we can do a
TASK-level paired bootstrap (the 128 tasks are the sampling units; seeds
are pooled) and a task-level paired sign/permutation check:

  units = (task, seed) differences arm_i - arm_j, resampled over tasks
  (all seeds of a task move together -- a task-level cluster bootstrap).

Output: results/n3_molpcba_ci.json / .md
"""
import json

import numpy as np

RNG = np.random.default_rng(11)
NBOOT = 10000
NPERM = 20000
PAIRS = [("psiFree", "erm"), ("fuseFree", "erm"), ("crtFree", "erm"),
         ("fuseFree", "psiFree"), ("crtFree", "psiFree")]
KEY = {"erm": "erm", "psiFree": "psi", "crtFree": "crt", "fuseFree": "fuse"}


def load():
    """Vectors are length-T with NaN at skipped tasks; for each pair we use
    tasks where BOTH arms have finite AP (skip sets are arm-independent in
    principle, but we do not rely on it)."""
    per_seed = []
    for s in (0, 1, 2):
        z = np.load(f"results/w4_molpcba_ap_s{s}.npz")
        per_seed.append({k: z[KEY[k]] for k in KEY})
    return per_seed


def boot_ci(diff_by_task, nboot=NBOOT):
    """diff_by_task: (n_seeds, T_valid); tasks are the cluster-resampling
    units (all seeds of a task move together)."""
    t = diff_by_task.mean(0)
    idx = RNG.integers(0, len(t), size=(nboot, len(t)))
    m = t[idx].mean(1)
    return float(t.mean()), float(np.percentile(m, 2.5)), \
        float(np.percentile(m, 97.5))


def perm_p(diff_by_task):
    t = diff_by_task.mean(0)
    obs = t.mean()
    signs = RNG.choice([-1, 1], size=(NPERM, len(t)))
    pm = (signs * t).mean(1)
    p = ((np.sum(pm >= obs) if obs >= 0 else np.sum(pm <= obs)) + 1) \
        / (NPERM + 1)
    return obs, float(p), int((t > 0).sum()), len(t)


def main():
    per_seed = load()
    out, md = {}, ["# N3：molpcba 逐任务不确定性（任务级聚类 bootstrap + 置换）",
                   "",
                   "单位 = 任务（128 个，seed 池化；bootstrap 按任务整簇重采样）；",
                   "均值差与 p 值在任务级配对计算。", "",
                   "| 对比 | 任务级均值差 | 95% CI | 正向任务 | raw p |",
                   "|---|---|---|---|---|"]
    for a, b in PAIRS:
        d = np.stack([ps[a] - ps[b] for ps in per_seed])  # (3, T)
        keep = np.isfinite(d).all(0)
        if keep.sum() < 20:
            raise RuntimeError(f"{a}-{b}: only {keep.sum()} aligned tasks")
        d = d[:, keep]
        obs, lo, hi = boot_ci(d)
        m, p, pos, n = perm_p(d)
        out[f"{a}-{b}"] = dict(mean=m, lo=lo, hi=hi, p=p, pos=pos, n=n)
        md.append(f"| {a} − {b} | {m:+.4f} | [{lo:+.4f}, {hi:+.4f}] | "
                  f"{pos}/{n} | {p:.5f} |")
    json.dump(out, open("results/n3_molpcba_ci.json", "w"), indent=1)
    open("results/n3_molpcba_ci.md", "w").write("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main()
