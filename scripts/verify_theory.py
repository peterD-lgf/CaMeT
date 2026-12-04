"""Verify §3.7: the price of honest (split) testing -- upper AND lower side.

Claim under test
  (i)  rule 2 (split-BH) is valid: FWER <= alpha, at any n where it is feasible;
  (ii) its detection threshold obeys  n*_split = 2(m + z^2/2)/(Delta^2 I)  while
       the oracle (theta_0 known) needs n*_orc = chi2_{m,.95}/(Delta^2 I),
       so the ratio -> 2 as m grows  (1.5 at m=32, 1.8 at m=128);
  (iii) below the feasibility floor n < 2m the split rule cannot run at all --
       this, not power loss, is why the measured threshold jumps 32 -> 128 at
       m = 64.  Hence the principled switch is n_switch = 2m.

Model (balanced logistic design, no intercept -- matches theta_k = slope only):
  psi ~ N(0, I_m),  y | psi ~ Bern(sigma(psi . theta)),  #positives fixed = n/2.

Rules
  oracle   : Rao score test with theta_0 known, df = m
  split    : fit on half A, chi2_1 p-value of the held-out gain on half B
  insample : in-sample gain vs chi2_.95(m)   (rule 1, no guarantee)

Output: results/theory_verify.json
"""
from __future__ import annotations

import json
import math
import os

import numpy as np

try:
    from scipy.stats import chi2

    def _thr(m, a=0.95):
        return float(chi2.ppf(a, m))

    def _sf1(x):
        return float(chi2.sf(max(x, 0.0), 1))
except Exception:                                               # pragma: no cover
    def _thr(m, a=0.95):
        z = 1.6449
        return m * (1 - 2 / (9 * m) + z * math.sqrt(2 / (9 * m))) ** 3

    def _sf1(x):
        if x <= 0:
            return 1.0
        z = ((x) ** (1 / 3) - (1 - 2 / 9)) / math.sqrt(2 / 9)
        return 0.5 * math.erfc(z / math.sqrt(2))


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-z))


def fit_logit(X, y, iters=30, ridge=1e-4):
    """Newton/IRLS logistic regression, no intercept."""
    n, m = X.shape
    w = np.zeros(m)
    for _ in range(iters):
        z = X @ w
        p = sigmoid(z)
        g = X.T @ (p - y) + ridge * w
        H = (X * (p * (1 - p) + 1e-9)[:, None]).T @ X + ridge * np.eye(m)
        try:
            step = np.linalg.solve(H, g)
        except np.linalg.LinAlgError:
            break
        cur = np.mean(np.logaddexp(0, z) - y * z)
        t = 1.0
        for _ in range(10):
            z2 = X @ (w - t * step)
            if np.mean(np.logaddexp(0, z2) - y * z2) <= cur + 1e-12:
                break
            t *= 0.5
        w = w - t * step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def nll(X, y, w):
    z = X @ w
    return float(np.mean(np.logaddexp(0, z) - y * z))


def score_test(X, y):
    U = X.T @ (y - 0.5)
    I = 0.25 * (X.T @ X) + 1e-8 * np.eye(X.shape[1])
    try:
        v = np.linalg.solve(I, U)
    except np.linalg.LinAlgError:
        v = np.linalg.pinv(I) @ U
    return float(U @ v)


def draw(n, m, theta, rng, balanced=False):
    X = rng.randn(n, m)
    p = sigmoid(X @ theta)
    return X, (rng.rand(n) < p).astype(float)


def boot_p(XB, yB, wA, m, rng, n_sim=99):
    """Parametric bootstrap p-value under H0: theta = 0 (rule 2')."""
    T = 2.0 * len(yB) * (nll(XB, yB, np.zeros(m)) - nll(XB, yB, wA))
    Y = (rng.rand(n_sim, len(yB)) < 0.5).astype(float)
    n0 = -(Y * np.log(0.5) + (1 - Y) * np.log(0.5)).mean(1)
    l1 = XB @ wA
    n1 = -(Y * np.log(sigmoid(l1)) + (1 - Y) * np.log(sigmoid(-l1))).mean(1)
    Ts = 2.0 * len(yB) * (n0 - n1)
    return (1.0 + float((Ts >= T).sum())) / (n_sim + 1.0)


def reject(method, X, y, m):
    if method == "oracle":
        return score_test(X, y) > _thr(m)
    half = len(y) // 2
    if half < m + 2:
        return False
    XA, yA, XB, yB = X[:half], y[:half], X[half:], y[half:]
    wA = fit_logit(XA, yA)
    if method == "split":
        T = 2.0 * len(yB) * (nll(XB, yB, np.zeros(m)) - nll(XB, yB, wA))
        return _sf1(T) < 0.05
    if method == "splitboot":
        return boot_p(XB, yB, wA, m, np.random.RandomState(len(y))) < 0.05
    if method == "insample":
        T = 2.0 * len(y) * (nll(X, y, np.zeros(m)) - nll(X, y, fit_logit(X, y)))
        return T > _thr(m)
    raise ValueError(method)


def power(method, n, m, theta, reps, seed=0):
    rng = np.random.RandomState(seed)
    hit = 0
    for _ in range(reps):
        X, y = draw(n, m, theta, rng)
        hit += bool(reject(method, X, y, m))
    return hit / reps


GRID = [16, 24, 32, 48, 64, 96, 128, 192, 256, 384, 512, 768, 1024, 1536, 2048]


def find_nstar(method, m, theta, reps=200, target=0.8):
    ps = []
    for i, n in enumerate(GRID):
        ps.append(power(method, n, m, theta, reps, seed=500 + i))
    for i, (n, p) in enumerate(zip(GRID, ps)):
        if p >= target:
            if i == 0 or ps[i - 1] <= 0:
                return float(n), ps
            n0, p0 = GRID[i - 1], ps[i - 1]
            frac = (target - p0) / max(p - p0, 1e-9)
            return round(float(math.exp(math.log(n0) + frac *
                                        (math.log(n) - math.log(n0)))), 1), ps
    return float("inf"), ps


def fwer(m, K, n, kind, reps=200, seed=0):
    rng = np.random.RandomState(seed)
    bad = 0
    for _ in range(reps):
        X = rng.randn(n, m * K)
        y = np.zeros(n)
        y[rng.permutation(n)[: n // 2]] = 1.0          # all-null balanced
        acc = 0
        for k in range(K):
            Xk = X[:, k * m:(k + 1) * m]
            if kind == "insample":
                acc += int(reject("insample", Xk, y, m))
            else:
                half = n // 2
                if half < m + 2:
                    continue
                wA = fit_logit(Xk[:half], y[:half])
                if kind == "split":
                    T = 2.0 * half * (nll(Xk[half:], y[half:], np.zeros(m))
                                      - nll(Xk[half:], y[half:], wA))
                    acc += int(_sf1(T) < 0.05 / K)      # Bonferroni
                else:
                    acc += int(boot_p(Xk[half:], y[half:], wA, m, rng)
                               < 0.05 / K)
        bad += int(acc > 0)
    return bad / reps


def main():
    reps = int(os.environ.get("REPS", 200))
    out = {"closed_form": {}, "table": [], "fwer": {}}
    rng0 = np.random.RandomState(11)
    for m in [8, 16, 32, 64, 128]:
        u = rng0.randn(m)
        u /= np.linalg.norm(u)
        pred = 2.0 * math.sqrt(2.0)
        out["closed_form"][m] = round(pred, 2)
        for d in [1.2, 2.0]:
            th = d * u
            o, _ = find_nstar("oracle", m, th, reps)
            s, _ = find_nstar("splitboot", m, th, reps)
            sc, _ = find_nstar("split", m, th, reps)
            i_, _ = find_nstar("insample", m, th, reps)
            ratio = s / o if (o > 0 and np.isfinite(s)) else float("nan")
            out["table"].append(dict(m=m, delta=d, n_oracle=o, n_split=s,
                                     n_split_chi2=sc, n_insample=i_,
                                     ratio=round(ratio, 2), floor=2 * m))
            print(f"m={m:3d} d={d:.1f} n*: orc {o:7.1f} boot {s:7.1f} "
                  f"chi2 {sc:7.1f} insample {i_:6.1f} | ratio {ratio:4.2f} "
                  f"(pred 2sqrt2={pred:.2f}, floor {2*m})", flush=True)

    for n in [32, 64, 128, 256]:
        e = {k: fwer(64, 8, n, k, reps=max(80, reps // 2)) for k in
             ["insample", "split", "splitboot"]}
        out["fwer"][n] = {k: round(v, 3) for k, v in e.items()}
        print(f"FWER m=64 K=8 n={n:3d}: " +
              " ".join(f"{k} {v:.2f}" for k, v in e.items()), flush=True)

    os.makedirs("results", exist_ok=True)
    json.dump(out, open("results/theory_verify.json", "w"), indent=1)
    print("WROTE results/theory_verify.json")


if __name__ == "__main__":
    main()
