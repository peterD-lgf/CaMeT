"""Per-attribute transfer gate: level-alpha heuristic, split-BH, segmented.

Three decision rules share one statistic family.  For attribute k with frozen
readout theta_k (source) and support features psi:

  level-alpha (heuristic)  accept iff Delta_k > chi2_.95(rd)
      Delta_k = 2n (nll0 - nll1) with BOTH likelihoods computed on the same
      support set the refit was fitted on.  This is an *in-sample improvement*,
      not a nested LR statistic under H0 -- hence the fixed conservative
      threshold.  High power (E6 attr2 detectable at n~32), no family-wise
      guarantee: measured FWER .31 at n=128 (16 null trials, results/fwer_v11.json).

  split-BH (valid)  p_k = erfc(sqrt(DeltaB_k/2)), DeltaB computed on a held-out
      half B while the refit is fitted on half A.  DeltaB IS a valid LR
      statistic under H0, so Benjamini-Hochberg at level q controls
      FDR <= q (independence; PRDS plausible but unproven here).  Measured
      FWER .19 at n=128, but power halves: detection threshold moves
      n* -> ~2n* because the effective fitting sample is n/2.

  segmented  use the heuristic rule while n < n_switch, split-BH above.
      Rationale: below ~2n* the split test has no power at all (measured:
      zero detections at n=32), so its guarantee buys nothing; the heuristic
      region's false accepts are bounded small by measurement (-0.4~-0.6 acc).
      The switch is a deployment hyperparameter, not fitted data.

Theorem (section 3.6 of the proposal, stated here for reference):
  (i)  Under H0_k (mechanism k unchanged), the split statistic DeltaB_k is
       asymptotically chi2_1, so E[FDP] <= q * pi0 under BH with independent
       (or PRDS) p-values.
  (ii) The heuristic rule controls per-attribute type-I error only through
       its fixed threshold; FWER <= 1-(1-alpha)^K is achievable as bound but
       is attained in practice (measured .31 vs bound .337).
  (iii) Splitting halves the fitting sample, so any detection threshold n*_j
       for the heuristic rule satisfies n*_j(split) <= 2 n*_j + c for the same
       power, c from the validation half (measured: 32 -> 128, consistent
       with 2n* + estimation noise at tiny n_B).
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from ctgnn.sms import _fit_theta

try:                                                        # scipy optional
    from scipy.stats import chi2 as _chi2
    _P95 = lambda df: float(_chi2.ppf(0.95, df))
except Exception:                                           # fallback: Wilson-Hilferty
    def _P95(df: float) -> float:
        return df * (1 - 2 / (9 * df) + 1.645 * math.sqrt(2 / (9 * df))) ** 3


def chi2_1_p(delta: float) -> float:
    """Two-sided p-value of delta ~ chi2_1 (erfc(sqrt(delta/2)))."""
    if delta <= 0:
        return 1.0
    return math.erfc(math.sqrt(delta / 2.0))


def heuristic_threshold(rd: int) -> float:
    return _P95(rd)


def in_sample_gains(model, psi, y):
    """Level-alpha heuristic statistic: 2n(nll0-nll1), refit and frozen both
    evaluated on the fitting support.  Returns (gains, refit_thetas)."""
    src = model.theta.detach()
    n = psi.shape[0]
    gs, ths = [], []
    for k in range(psi.shape[1]):
        nll0 = float(F.binary_cross_entropy_with_logits(
            psi[:, k] @ src[k], y[:, k], reduction="mean"))
        nll1, th = _fit_theta(psi[:, k], y[:, k], src[k])
        gs.append(2.0 * n * (nll0 - nll1))
        ths.append(th)
    return gs, ths


def param_pvalue(psiB, yB, theta0, thetaA, n_sim: int = 199, seed: int = 0):
    """Finite-sample exact p-value for H0: theta = theta0 (rule 2').

    Permuting labels in B is INVALID here: theta_A was fitted on A with the
    true labels, so it is aligned with y_B and the permutation distribution
    of T is shifted negative (measured: p = .005 at a true p of 1.0).
    The valid conditional null is parametric: y_B ~ Bern(sigma(psi_B theta0)),
    which is exactly the null model, so Monte-Carlo sampling of y_B under
    theta0 gives an exact test up to MC error.  Cheap: no refitting.

    Returns (p, T_obs).
    """
    g = torch.Generator().manual_seed(int(seed))
    logit0 = psiB @ theta0
    logit1 = psiB @ thetaA
    nB = int(psiB.shape[0])
    T_obs = 2.0 * nB * (float(F.binary_cross_entropy_with_logits(logit0, yB))
                        - float(F.binary_cross_entropy_with_logits(logit1, yB)))
    Y = (torch.rand(n_sim, nB, generator=g)
         < torch.sigmoid(logit0).unsqueeze(0)).float()
    nll0 = -(Y * F.logsigmoid(logit0) + (1 - Y) * F.logsigmoid(-logit0)).mean(1)
    nll1 = -(Y * F.logsigmoid(logit1) + (1 - Y) * F.logsigmoid(-logit1)).mean(1)
    T_sim = 2.0 * nB * (nll0 - nll1)
    p = (1.0 + float((T_sim >= T_obs).sum())) / (n_sim + 1.0)
    return p, T_obs


def split_statistics(model, psiA, yA, psiB, yB, theta=None, perm: int = 0):
    """Valid LR statistics: refit on A, evaluate both hypotheses on B.

    Returns (pvals, refit_thetas_fitted_on_A).  ``theta`` overrides the
    frozen source readouts (used for K-scaling timings beyond the trained
    head count)."""
    src = (model.theta.detach() if theta is None
           else theta.detach())
    nB = psiB.shape[0]
    ps, ths = [], []
    for k in range(psiA.shape[1]):
        _, th = _fit_theta(psiA[:, k], yA[:, k], src[k])
        if perm:
            p, _ = param_pvalue(psiB[:, k], yB[:, k], src[k], th,
                                n_sim=int(perm), seed=k)
            ps.append(p)
            ths.append(th)
            continue
        nll0 = float(F.binary_cross_entropy_with_logits(
            psiB[:, k] @ src[k], yB[:, k], reduction="mean"))
        nll1 = float(F.binary_cross_entropy_with_logits(
            psiB[:, k] @ th, yB[:, k], reduction="mean"))
        ps.append(chi2_1_p(2.0 * nB * (nll0 - nll1)))
        ths.append(th)
    return ps, ths


def bh_select(pvals, q: float = 0.10):
    """Benjamini-Hochberg; returns the accepted attribute indices."""
    p = np.asarray(pvals, dtype=float)
    order = np.argsort(p)
    k_max = 0
    for i, idx in enumerate(order, start=1):
        if p[idx] <= i * q / len(p):
            k_max = i
    return sorted(int(order[i]) for i in range(k_max))


class SegmentedGate:
    """Heuristic rule below ``n_switch`` support samples, split-BH above.

    deploy(psi, y) -> (accepted_indices, thetas_to_use)
    thetas_to_use[k] is the A-fitted refit for accepted k, else the frozen
    source readout -- so the returned matrix is directly usable at inference.
    """

    def __init__(self, model, q: float = 0.10, n_switch: int = 0,
                 n_sim: int = 0):
        """n_switch=0 -> 2*rd (the feasibility floor from Prop. 5: the split
        branch needs n/2 >= m samples to fit at all, so switching earlier
        silently makes every attribute untestable).  n_sim>0 selects rule 2'
        (parametric-bootstrap calibration) instead of the chi2_1 one, which
        removes the O(m) mis-centring penalty measured in verify_theory.py."""
        self.model = model
        self.q = q
        self.n_switch = n_switch or 2 * int(model.rd)
        self.n_sim = n_sim

    def deploy(self, psi, y, rng_seed: int = 0):
        psi = psi.detach()
        y = y.detach()
        src = self.model.theta.detach()
        if psi.shape[0] < self.n_switch:
            gs, ths = in_sample_gains(self.model, psi, y)
            thr = heuristic_threshold(self.model.rd)
            accept = [k for k in range(len(gs)) if gs[k] > thr]
            thetas = [ths[k] if k in accept else src[k] for k in range(len(gs))]
            return accept, thetas, dict(mode="heuristic", gains=gs)
        # split: even/odd permutation halves
        n = psi.shape[0]
        perm = np.random.RandomState(rng_seed).permutation(n)
        half = n // 2
        iA, iB = perm[:half], perm[half:]
        ps, ths = split_statistics(self.model, psi[iA], y[iA], psi[iB], y[iB],
                                   perm=self.n_sim)
        accept = bh_select(ps, self.q)
        thetas = [ths[k] if k in accept else src[k] for k in range(len(ps))]
        mode = "split_boot" if self.n_sim else "split_bh"
        return accept, thetas, dict(mode=mode, pvals=ps)
