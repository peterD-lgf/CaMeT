"""Can RELATIONS AMONG causal subgraphs count as a mechanism, and does
transferring that relation structure improve OOD? (v13-13)

v13-11/12 treated a graph as an ADDITIVE bag of subgraphs: mechanism = the
label mapping on marginal subgraph shares. The user's question lifts the
unit: the RELATION among several causal subgraphs. In SCM language there
are two different "relations" and the experiment must separate them:

  generative relation : the co-occurrence grammar P(S1..Sk) -- part of the
                        DISTRIBUTION, not of the label mechanism;
  label-side relation : interaction terms inside P(Y|S1..Sk) -- the minimal
                        non-additive extension of the mechanism.

Operationalisation (label-free, transductive vocabulary as in v13-12):
  subgraph presence matrix P (binary), high-df co-occurring pairs selected,
  relation feature  R_ij = P_i * P_j  (both present in this molecule).
Features X = [marginal presence | relation block].

Questions
  Q1  do relation statistics shift across domains beyond bootstrap noise?
      (z = dR / sd of bootstrapped source-target difference; the correct
      noise floor includes resampling BOTH domains)
  Q2  do relation features carry LABEL information?
      in-domain  : 5-fold CV AUC marginal-only vs marginal+relation;
      transfer   : frozen source model AUC on target stratum;
      PLACEBO    : "destroyed" relations -- permute every presence column
                   of the target independently (marginals EXACTLY kept,
                   co-occurrence gone) and re-score. auc_mr >> auc_dest is
                   the claim "relations, not just marginals, matter".
  Q3  where does the mechanism change live?  With full target labels:
      partial refit restricted to the marginal block vs the relation block
      (everything else frozen at source). The block that recovers more
      AUC hosts more of the changed mechanism.
  Q4  DECISIVE budget-matched targeted re-estimation on X=[M,R]:
      with b target labels, refit intercept + j coordinates:
        chgRel   top-j relation pairs by |per-stratum dR|   (hypothesis)
        chgRelG  top-j relation pairs by |global dR|        (v13-12 winner)
        chgMarg  top-j marginals by |per-stratum dM|        (v13-12 rule)
        chgMargG top-j marginals by |global dM|
        rndRel   j random relation pairs                    (placebo)
        freqRel  j random pairs from the most frequent ones (placebo)
        oracle   top-j coordinates by true coefficient movement
      If chgRel/chgRelG > rndRel AND > chgMarg, the RELATION level is the
      better transferable description of the mechanism; if chgRel ~ rndRel,
      relations are scenery for the label mechanism.
  T1  corr(shift magnitude, mechanism drop) at relation vs marginal level:
      does either unlabeled shift LOCATE the change?

Output: results/subgraph_rel.json
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from analyze_brics import (FG_MOLS, _brics_sets, f_node, f_ego,  # noqa: E402
                           kmeans_centers,
                           fit_logistic, fit_partial, pred, auc_of, cv_l2)
import run_good_gate as rg                                  # noqa: E402
from rdkit import Chem, RDLogger                            # noqa: E402

RDLogger.DisableLog("rdApp.*")

K_G = 4
J = 3
KPAIR = 40
PAIR_DFMIN = 20
BUDGETS = [8, 16, 32, 64]
NRAND, NBOOT, NFOLD = 20, 100, 5
MIN_STRAT = 60


# ------------------------------------------------------------- vocabularies
def build_presence(vocab, gs_src, gs_tgt):
    """Binary subgraph-presence matrices (NOT shares: products of shares
    would be a deterministic function of the histogram, products of
    indicators are genuine co-occurrence)."""
    if vocab == "node":
        # node-kmeans clusters (v13-11 vocabulary); PRESENCE = the cluster
        # has >=1 node in the molecule (not its share: shares would make the
        # "relation" features a deterministic function of the histogram).
        R = f_node(gs_src) + f_node(gs_tgt)
        rng_n = np.random.RandomState(0)
        # STREAMING: never materialise the full (N, D) node matrix.  Fit
        # kmeans on a <=150k-node subsample, then assign every node in
        # per-graph chunks (float32).
        fit_rows = []
        fit_total = 0
        for r in R:
            rf = np.asarray(r, dtype=np.float32)
            if fit_total < 150000:
                fit_rows.append(rf[:max(0, 150000 - fit_total)])
                fit_total += len(fit_rows[-1])
        Xf = np.concatenate(fit_rows, 0)
        mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
        Zf = ((Xf - mu) / sd).astype(np.float32)
        c = Zf[rng_n.choice(len(Zf), 8, replace=False)]

        def _assign(Zb, cc):
            lab = np.empty(len(Zb), dtype=np.int64)
            for i0 in range(0, len(Zb), 4096):
                Zi = Zb[i0:i0 + 4096]
                lab[i0:i0 + 4096] = ((Zi[:, None] - cc[None]) ** 2) \
                    .sum(-1).argmin(1)
            return lab

        for _ in range(30):
            m = _assign(Zf, c)
            for j in range(8):
                if (m == j).any():
                    c[j] = Zf[m == j].mean(0)

        def _z(r):
            rf = np.asarray(r, dtype=np.float32)
            return (rf - mu) / sd

        labs = [_z(r).astype(np.float32) if False else
                _assign(_z(r), c) for r in R]
        del Zf, Xf, fit_rows
        n_all = len(R)
        P = np.zeros((n_all, 8))
        for i in range(n_all):
            for cl in np.unique(labs[i]):
                P[i, int(cl)] = 1.0
        names = [f"node{j}" for j in range(8)]
    elif vocab == "ego":
        # Domain-general STRUCTURAL vocabulary (v13-18 E3): cluster nodes by
        # local-structure signatures [deg, log deg, triangles at node,
        # mean neighbour deg] -- no node features, no SMILES, works on any
        # graph. Presence = signature-cluster has >=1 node in the graph.
        R = f_ego(gs_src) + f_ego(gs_tgt)
        X = np.vstack(R)
        rng_n = np.random.RandomState(0)
        mu, sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - mu) / sd
        c = Z[rng_n.choice(len(Z), 8, replace=False)]

        def _assign(Zb, cc):
            # chunked argmin to avoid (N, K, D) broadcasts on wide features
            lab = np.empty(len(Zb), dtype=np.int64)
            for i0 in range(0, len(Zb), 4096):
                Zi = Zb[i0:i0 + 4096]
                lab[i0:i0 + 4096] = ((Zi[:, None] - cc[None]) ** 2) \
                    .sum(-1).argmin(1)
            return lab

        for _ in range(30):
            m = _assign(Z, c)
            for j in range(8):
                if (m == j).any():
                    c[j] = Z[m == j].mean(0)
        lab = _assign(Z, c)
        gid = np.concatenate([np.full(len(r), i) for i, r in enumerate(R)])
        n_all = len(R)
        P = np.zeros((n_all, 8))
        for i in range(n_all):
            cl = np.unique(lab[gid == i])
            P[i, cl] = 1.0
        names = [f"ego{j}" for j in range(8)]
    elif vocab == "fg":
        P = np.zeros((len(gs_src) + len(gs_tgt), len(FG_MOLS)))
        for i, g in enumerate(list(gs_src) + list(gs_tgt)):
            s = g["smiles"] if isinstance(g["smiles"], str) else g["smiles"][0]
            m = Chem.MolFromSmiles(s)
            if m is None:
                continue
            for j, (_, patt) in enumerate(FG_MOLS):
                if patt is not None and m.HasSubstructMatch(patt):
                    P[i, j] = 1.0
        names = [nm for nm, _ in FG_MOLS]
    else:  # brics
        sets = _brics_sets(gs_src) + _brics_sets(gs_tgt)
        df = {}
        for v in sets:
            for f in v:
                df[f] = df.get(f, 0) + 1
        keep = [f for f, c in sorted(df.items(), key=lambda kv: -kv[1])
                if c >= 15][:60]
        ix = {f: i for i, f in enumerate(keep)}
        P = np.zeros((len(sets), len(keep)))
        for i, v in enumerate(sets):
            for f in v:
                j = ix.get(f)
                if j is not None:
                    P[i, j] = 1.0
        names = keep
    n_s = len(gs_src)
    return P[:n_s], P[n_s:], names


def select_pairs(Ps, Pt):
    V = Ps.shape[1]
    Pall = np.vstack([Ps, Pt])
    co = (Pall.T @ Pall)
    np.fill_diagonal(co, 0)
    thr = max(PAIR_DFMIN, 0.02 * len(Pall))
    cand = [(i, j, co[i, j]) for i in range(V) for j in range(i + 1, V)
            if co[i, j] >= thr]
    cand.sort(key=lambda t: -t[2])
    return [(i, j) for i, j, _ in cand[:KPAIR]]


def rel_feats(P, pairs):
    R = np.empty((len(P), len(pairs)))
    for k, (i, j) in enumerate(pairs):
        R[:, k] = P[:, i] * P[:, j]
    return R


def destroy_presence(P, rng):
    """Independent permutation of every column: marginals preserved
    EXACTLY, all pairwise co-occurrence destroyed."""
    Pd = P.copy()
    for j in range(Pd.shape[1]):
        Pd[:, j] = Pd[rng.permutation(len(Pd)), j]
    return Pd


def destroy_presence_strat(P, y, rng):
    """Class-stratified destruction placebo (correct control): permute each
    column independently WITHIN each label group. This preserves P(S_j | Y)
    exactly for every j (hence all marginal-label association) while
    destroying the co-occurrence structure inside every class. Fit a model
    on the destroyed source and evaluate on the ORIGINAL target: the drop
    MR - MRs isolates pure co-occurrence information (no S-Y confound)."""
    Pd = P.copy()
    for c in np.unique(y):
        idx = np.where(y == c)[0]
        for j in range(Pd.shape[1]):
            Pd[idx, j] = Pd[idx[rng.permutation(len(idx))], j]
    return Pd


def std_block(Xs, Xt):
    mu, sd = Xs.mean(0), Xs.std(0)
    sd = np.where(sd < 1e-8, 1.0, sd)
    return (Xs - mu) / sd, (Xt - mu) / sd


def cv_auc(X, y, rng, k=NFOLD):
    idx = rng.permutation(len(y))
    folds = np.array_split(idx, k)
    sc = []
    for f in range(k):
        te = folds[f]
        tr = np.concatenate([folds[x] for x in range(k) if x != f])
        if len(np.unique(y[tr])) < 2 or len(np.unique(y[te])) < 2:
            continue
        l2 = cv_l2(X[tr], y[tr], None, rng=rng)
        bb = fit_logistic(X[tr], y[tr], l2=l2)
        if bb is None:
            continue
        v = auc_of(pred(bb, X[te]), y[te])
        if np.isfinite(v):
            sc.append(v)
    return float(np.mean(sc)) if sc else float("nan")


def rel_shift_z(Rs, Rt, rng, nboot=NBOOT):
    """Relation shift with a bootstrap noise floor that resamples BOTH
    domains (v13-9 lesson: a one-sided floor makes every shift trivially
    significant)."""
    d = Rt.mean(0) - Rs.mean(0)
    Z = np.empty((nboot, len(d)))
    for b in range(nboot):
        bi = rng.randint(0, len(Rs), len(Rs))
        ti = rng.randint(0, len(Rt), len(Rt))
        Z[b] = Rt[ti].mean(0) - Rs[bi].mean(0)
    sd = Z.std(0) + 1e-9
    return d, d / sd


# ------------------------------------------------------------- budget test
def budget_test_rel(Xs_g, ys_g, Xt_g, yt_g, coef_src, rng, marg_idx, rel_idx,
                    dM, dR, dMg, dRg, freq_pool):
    n = len(yt_g)
    if n < MIN_STRAT or len(rel_idx) < J:
        return None
    top_marg = marg_idx[np.argsort(-np.abs(dM))[:J]]
    top_rel = rel_idx[np.argsort(-np.abs(dR))[:J]]
    top_margG = marg_idx[np.argsort(-np.abs(dMg))[:J]]
    top_relG = rel_idx[np.argsort(-np.abs(dRg))[:J]]
    b_full = fit_logistic(Xt_g, yt_g, l2=1.0)
    if b_full is None:
        return None
    top_orc = np.argsort(-np.abs(b_full[1:] - coef_src[1:]))[:J]
    rules = ["all", "allR", "chgMarg", "chgMargG", "chgRel", "chgRelG",
             "rndRel", "freqRel", "oracle"]
    out = {r: {b: [] for b in BUDGETS} for r in rules}

    def push(rule, b, val):
        if np.isfinite(val):
            out[rule][b].append(float(val))

    order = rng.permutation(n)
    folds = np.array_split(order, NFOLD)
    for f in range(NFOLD):
        ev = folds[f]
        pool = np.concatenate([folds[x] for x in range(NFOLD) if x != f])
        base = auc_of(pred(coef_src, Xt_g[ev]), yt_g[ev])
        if not np.isfinite(base):
            continue
        for b in BUDGETS:
            if b > len(pool) - 10:
                continue
            sel = rng.choice(pool, b, replace=False)
            Xb, yb = Xt_g[sel], yt_g[sel]
            off_b = np.full(len(sel), coef_src[0])

            bb = fit_logistic(Xb, yb, l2=1.0, warm=coef_src)
            if bb is not None:
                push("all", b, auc_of(pred(bb, Xt_g[ev]), yt_g[ev]) - base)
            l2 = cv_l2(Xb, yb, coef_src, rng=rng)
            bb = fit_logistic(Xb, yb, l2=l2, warm=coef_src)
            if bb is not None:
                push("allR", b, auc_of(pred(bb, Xt_g[ev]), yt_g[ev]) - base)

            def part(idx):
                sb = fit_partial(Xb, yb, off_b, idx)
                return pred(coef_src, Xt_g[ev]) + np.hstack(
                    [np.ones((len(ev), 1)), Xt_g[ev][:, idx]]) @ sb

            push("chgMarg", b, auc_of(part(top_marg), yt_g[ev]) - base)
            push("chgMargG", b, auc_of(part(top_margG), yt_g[ev]) - base)
            push("chgRel", b, auc_of(part(top_rel), yt_g[ev]) - base)
            push("chgRelG", b, auc_of(part(top_relG), yt_g[ev]) - base)
            push("oracle", b, auc_of(part(top_orc), yt_g[ev]) - base)
            rv = []
            for _ in range(NRAND):
                ridx = rng.choice(rel_idx, J, replace=False)
                v = auc_of(part(ridx), yt_g[ev]) - base
                if np.isfinite(v):
                    rv.append(v)
            if rv:
                push("rndRel", b, float(np.mean(rv)))
            rv = []
            for _ in range(NRAND):
                ridx = rng.choice(freq_pool, J, replace=False)
                v = auc_of(part(ridx), yt_g[ev]) - base
                if np.isfinite(v):
                    rv.append(v)
            if rv:
                push("freqRel", b, float(np.mean(rv)))
    return out


def perm_p(diffs):
    """Two-sided sign-flip permutation p for paired differences."""
    d = np.asarray([v for v in diffs if np.isfinite(v)])
    if len(d) < 5:
        return float("nan")
    obs = float(np.mean(d))
    rng = np.random.RandomState(7)
    cnt = 0
    B = 5000
    for _ in range(B):
        s = d * rng.choice([-1.0, 1.0], len(d))
        if abs(s.mean()) >= abs(obs) - 1e-12:
            cnt += 1
    return (cnt + 1) / (B + 1)


# ------------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="BBBP:scaffold,HIV:concept")
    ap.add_argument("--vocabs", default="node,brics,fg")
    ap.add_argument("--streams", default="0,1,2")
    ap.add_argument("--out", default="results/subgraph_rel.json")
    args = ap.parse_args()

    t0 = time.time()
    res = {}
    for ds, shift in [tuple(x.split(":")) for x in args.datasets.split(",")]:
        cfg = rg.DS[ds]
        src0 = rg.load_split(cfg["root"], "no_shift_train",
                             cfg["train_cap"], 0, cfg["task"])
        tgt0 = rg.load_split(cfg["root"], f"{shift}_test", 4000, 0,
                             cfg["task"])
        print(f"[{ds}] src {len(src0)} tgt {len(tgt0)} "
              f"({time.time() - t0:.0f}s)", flush=True)
        ds_res = {}
        for vocab in args.vocabs.split(","):
            Ps_raw, Pt_raw, names = build_presence(vocab, src0, tgt0)
            V = Ps_raw.shape[1]
            pairs = select_pairs(Ps_raw, Pt_raw)
            if not pairs:
                print(f"[{ds}/{vocab}] no co-occurring pairs, skipped")
                continue
            Rs_raw, Rt_raw = rel_feats(Ps_raw, pairs), rel_feats(Pt_raw, pairs)
            Ms, Mt = std_block(Ps_raw, Pt_raw)
            Rs, Rt = std_block(Rs_raw, Rt_raw)
            freq_pool = np.argsort(-Rt_raw.mean(0))[:max(6, 2 * J)]
            print(f"[{ds}/{vocab}] V={V} pairs={len(pairs)} "
                  f"({time.time() - t0:.0f}s)", flush=True)

            acc = {k: [] for k in
                   ["q1_frac_z2", "q1_max_absz", "q2_cv_marg", "q2_cv_mr",
                    "q2_tr_marg", "q2_tr_mr", "q2_tr_dest", "q3_drop",
                    "q3_gain_marg", "q3_gain_rel", "t1_marg", "t1_rel"]}
            t5 = {r: {b: [] for b in BUDGETS} for r in
                  ["all", "allR", "chgMarg", "chgMargG", "chgRel", "chgRelG",
                   "rndRel", "freqRel", "oracle"]}
            t5_cells = []
            n_strat = 0
            for stream in [int(x) for x in args.streams.split(",")]:
                for seed in [0, 1, 2]:
                    ys = (np.array([int(g["label"]) for g in src0])
                          > 0).astype(int)
                    yt = (np.array([int(g["label"]) for g in tgt0])
                          > 0).astype(int)
                    _, _, Vt = np.linalg.svd(Ms, full_matrices=False)
                    P = Vt[:min(8, Vt.shape[0])].T
                    gc, assign = kmeans_centers(Ms @ P, K_G, seed=seed)
                    mem_s, mem_t = assign(Ms @ P), assign(Mt @ P)
                    rng = np.random.RandomState(500 + seed + 10 * stream)
                    dMg_g = Pt_raw.mean(0) - Ps_raw.mean(0)
                    dRg_g = Rt_raw.mean(0) - Rs_raw.mean(0)
                    for g in range(K_G):
                        isrc = np.where(mem_s == g)[0]
                        itgt = np.where(mem_t == g)[0]
                        if len(itgt) < 40 or len(isrc) < 40:
                            continue
                        dR, zR = rel_shift_z(Rs_raw[isrc], Rt_raw[itgt], rng)
                        dM = Pt_raw[itgt].mean(0) - Ps_raw[isrc].mean(0)
                        acc["q1_frac_z2"].append(
                            float((np.abs(zR) > 1.96).mean()))
                        acc["q1_max_absz"].append(float(np.abs(zR).max()))

                        Xs = np.hstack([Ms[isrc], Rs[isrc]])
                        Xt = np.hstack([Mt[itgt], Rt[itgt]])
                        marg_idx = np.arange(V)
                        rel_idx = V + np.arange(len(pairs))

                        # Q2 destroyed-relation placebo (marginals kept)
                        Pt_d = destroy_presence(Pt_raw[itgt], rng)
                        Rd = (rel_feats(Pt_d, pairs) - Rs_raw[isrc].mean(0)) \
                            / np.where(Rs_raw[isrc].std(0) < 1e-8, 1.0,
                                       Rs_raw[isrc].std(0))
                        cs = fit_logistic(Xs, ys[isrc], l2=1.0)
                        cs_m = fit_logistic(Ms[isrc], ys[isrc], l2=1.0)
                        if cs is None or cs_m is None:
                            continue
                        base_mr = auc_of(pred(cs, Xt), yt[itgt])
                        base_m = auc_of(pred(cs_m, Mt[itgt]), yt[itgt])
                        if not (np.isfinite(base_mr) and np.isfinite(base_m)):
                            continue
                        acc["q2_tr_marg"].append(base_m)
                        acc["q2_tr_mr"].append(base_mr)
                        acc["q2_tr_dest"].append(
                            auc_of(pred(cs, np.hstack([Mt[itgt], Rd])),
                                   yt[itgt]))
                        acc["q2_cv_marg"].append(
                            cv_auc(Ms[isrc], ys[isrc], rng))
                        acc["q2_cv_mr"].append(cv_auc(Xs, ys[isrc], rng))

                        # Q3 which block hosts the changed mechanism
                        bt = fit_logistic(Xt, yt[itgt], l2=1.0)
                        if bt is None:
                            continue
                        acc["q3_drop"].append(
                            auc_of(pred(bt, Xt), yt[itgt]) - base_mr)
                        off = np.full(len(itgt), cs[0])
                        sb_m = fit_partial(Xt, yt[itgt], off, marg_idx)
                        acc["q3_gain_marg"].append(
                            auc_of(pred(cs, Xt) + np.hstack(
                                [np.ones((len(itgt), 1)),
                                 Xt[:, marg_idx]]) @ sb_m,
                                yt[itgt]) - base_mr)
                        sb_r = fit_partial(Xt, yt[itgt], off, rel_idx)
                        acc["q3_gain_rel"].append(
                            auc_of(pred(cs, Xt) + np.hstack(
                                [np.ones((len(itgt), 1)),
                                 Xt[:, rel_idx]]) @ sb_r,
                                yt[itgt]) - base_mr)

                        # T1 shift -> mechanism drop
                        acc["t1_marg"].append(
                            (.5 * np.abs(dM).sum(),
                             auc_of(pred(bt, Xt), yt[itgt]) - base_m))
                        acc["t1_rel"].append(
                            (np.abs(dR).mean(),
                             auc_of(pred(bt, Xt), yt[itgt]) - base_mr))

                        # Q4 budget test
                        r5 = budget_test_rel(
                            Xs, ys[isrc], Xt, yt[itgt], cs, rng,
                            marg_idx, rel_idx, dM, dR, dMg_g, dRg_g,
                            freq_pool)
                        if r5 is not None:
                            n_strat += 1
                            for rule in t5:
                                for b in BUDGETS:
                                    t5[rule][b].extend(r5[rule][b])
                            t5_cells.append(dict(
                                ds=ds, vocab=vocab, seed=seed, g=g,
                                stream=stream, n_tgt=int(len(itgt)),
                                vals={r: {str(b): [float(x) for x in v]
                                          for b, v in r5[r].items()}
                                      for r in r5}))

            def corr(pairs_):
                a = np.array([p[0] for p in pairs_])
                b_ = np.array([p[1] for p in pairs_])
                if len(a) > 3 and a.std() > 0 and b_.std() > 0:
                    return float(np.corrcoef(a, b_)[0, 1])
                return float("nan")

            def paired(a, b):
                d = [x - y for x, y in zip(a, b)
                     if np.isfinite(x) and np.isfinite(y)]
                return (float(np.mean(d)) if d else float("nan"),
                        perm_p(d), len(d))

            out = dict(
                V=int(V), n_pairs=len(pairs), n_strata=n_strat,
                acc={k: (float(np.nanmean(v)) if v else float("nan"))
                     for k, v in acc.items()},
                n_cells={k: len(v) for k, v in acc.items()},
                t1_marg_corr=corr(acc["t1_marg"]),
                t1_rel_corr=corr(acc["t1_rel"]),
                q2_tests={
                    "mr-marg": paired(acc["q2_tr_mr"], acc["q2_tr_marg"]),
                    "mr-dest": paired(acc["q2_tr_mr"], acc["q2_tr_dest"]),
                    "cvmr-cvm": paired(acc["q2_cv_mr"], acc["q2_cv_marg"])},
                t5={r: {str(b): (float(np.mean(v)) if v else float("nan"),
                                 int(len(v))) for b, v in t5[r].items()}
                    for r in t5},
                t5_cells=t5_cells)
            ds_res[vocab] = out

            h = out["acc"]
            print(f"\n[{ds}/{vocab}] strata(cells) Q4={n_strat}")
            print(f"  Q1 rel-shift: frac|z|>2 {h['q1_frac_z2']:.3f}  "
                  f"max|z| {h['q1_max_absz']:.1f}")
            print(f"  Q2 in-domain CV  marg {h['q2_cv_marg']:.4f} vs "
                  f"m+rel {h['q2_cv_mr']:.4f} "
                  f"({(h['q2_cv_mr'] - h['q2_cv_marg']) * 100:+.2f} pt)")
            print(f"  Q2 transfer      marg {h['q2_tr_marg']:.4f} vs "
                  f"m+rel {h['q2_tr_mr']:.4f} vs destroyed "
                  f"{h['q2_tr_dest']:.4f}  "
                  f"(mr-dest {(h['q2_tr_mr'] - h['q2_tr_dest']) * 100:+.2f} pt)")
            print(f"  Q3 drop {h['q3_drop'] * 100:+.2f} | gain_marg "
                  f"{h['q3_gain_marg'] * 100:+.2f} | gain_rel "
                  f"{h['q3_gain_rel'] * 100:+.2f}")
            print(f"  T1 corr(shift, drop): marg {out['t1_marg_corr']:+.3f} "
                  f"rel {out['t1_rel_corr']:+.3f}")
            for k_, (m_, p_, n_) in out["q2_tests"].items():
                print(f"  Q2 paired {k_:10s} {m_ * 100:+6.2f} pt  p={p_:.4f}  "
                      f"n={n_}")
            for rule in t5:
                cells = " ".join(
                    f"b{b}:{out['t5'][rule][str(b)][0] * 100:+.2f}"
                    for b in BUDGETS)
                print(f"  Q4 {rule:8s} {cells}")
            print(f"  [{time.time() - t0:.0f}s]", flush=True)

        # cross-cell paired permutation tests for the headline contrasts
        for vocab in ds_res:
            cells = ds_res[vocab]["t5_cells"]
            cm = {}
            for c in cells:
                cm.setdefault((c["seed"], c["g"], c["stream"]), {})
                for r, bb in c["vals"].items():
                    for b, v in bb.items():
                        cm[(c["seed"], c["g"], c["stream"])].setdefault(
                            (r, b), []).extend(v)
            keys = sorted(cm.keys())
            tests = {}
            for b in BUDGETS:
                for a1, a2 in [("chgRelG", "rndRel"), ("chgRel", "rndRel"),
                               ("chgRelG", "chgMarg"), ("chgRelG", "chgMargG"),
                               ("chgRelG", "allR"), ("chgRel", "chgMarg")]:
                    d = [np.mean(cm[k][(a1, str(b))]) -
                         np.mean(cm[k][(a2, str(b))])
                         for k in keys
                         if cm[k].get((a1, str(b))) and cm[k].get((a2, str(b)))]
                    tests[f"{a1}-{a2}@b{b}"] = (
                        float(np.mean(d)) if d else float("nan"),
                        perm_p(d), len(d))
            ds_res[vocab]["paired_tests"] = tests
            print(f"\n[{ds}/{vocab}] paired contrasts (mean diff, perm p, n):")
            for k_, (m_, p_, n_) in tests.items():
                print(f"  {k_:22s} {m_ * 100:+6.2f} pt  p={p_:.4f}  n={n_}")

        res[ds] = ds_res
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"\nsaved {args.out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
