"""Does a CHEMICAL vocabulary turn "changed causal subgraph" into a positive result? (v13-12)

v13-11 showed, with a statistical node-kmeans vocabulary, that (a) the
subgraph->label mapping changes in ~100% of strata, (b) the IDENTITY of the
changed factor is not stable across runs (T2 = 0.167 on HIV, chance 0.125),
(c) distributional shift cannot locate mechanism change, and (d) exploiting
the change without target labels is negative transfer.

Its stated escape hatch was: swap the vocabulary for real chemistry
(functional groups / BRICS fragments), since a chemical vocabulary is the
operation definition closest to "causal substructure". This script runs that
swap and, more importantly, runs the test that actually decides whether the
hypothesis pays: a BUDGET-MATCHED targeted re-estimation experiment.

Design
  vocabularies (all label-free, built on source+target = transductive):
    node   : node-kmeans K=8 histogram shares           (v13-11 baseline)
    brics  : BRICS fragment shares (singlePass, whole-molecule
             fragment dropped, df>=DFMIN, top VMAX)     (chemical fragments)
    fg     : 25 curated functional-group SMARTS shares  (chemical groups)
  strata : kmeans K_G=4 over the source vocabulary features, both domains
           assigned to the same centres (same as v13-11).
  changed factor : argmax |d_share| per stratum (label-free).

Tests
  T1  corr(share shift, mechanism drop)             -- can shift locate change?
  T2a cross-seed identity agreement (v13-11 protocol, clustering randomised)
  T2b bootstrap identity stability with FIXED strata -- fair identity test
  T4  headline: global / per-stratum source / per-stratum refit (oracle)

  T5  DECISIVE: budget-matched targeted re-estimation. With b target labels
      in a stratum, five update rules are compared on a held-out fold:
        none    : source coefficients unchanged
        all     : refit every coefficient (warm start)
        chg     : refit intercept + the j fragments with the largest |d_share|
                  (label-free targeting -- the hypothesis, zero extra budget)
        rnd     : refit intercept + j RANDOM fragments (placebo)
        oracle  : refit intercept + the j fragments whose coefficient really
                  moved the most (uses all target labels = upper bound)
      If chg > rnd the identity carries usable, transferable information; if
      chg ~ rnd the vocabulary swap did not fix v13-11 (b).

Output: results/brics_vocab.json
"""
import json
import sys
import time

import numpy as np

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import run_good_gate as rg                                  # noqa: E402
from rdkit import Chem, RDLogger                            # noqa: E402
from rdkit.Chem import BRICS                                # noqa: E402

RDLogger.DisableLog("rdApp.*")

K_NODE, K_G = 8, 4
DFMIN, VMAX = 15, 60
J_TARGET = 3
BUDGETS = [8, 16, 32, 64]
NRAND, NBOOT, NFOLD = 20, 20, 5
MIN_STRAT = 60

# 25 curated functional groups (SMARTS). Chosen to be robust across RDKit
# versions and to span the polar/aromatic/aliphatic chemistry that drives
# BBBP (BBB permeability) and HIV (antiviral activity).
FG_PATTERNS = [
    ("hydroxyl", "[OX2H]"),
    ("carboxyl", "[CX3](=O)[OX2H1]"),
    ("ester", "[CX3](=O)[OX2H0][#6]"),
    ("amide", "[NX3][CX3](=[OX1])"),
    ("amine_prim", "[NX3;H2;!$(NC=O)]"),
    ("amine_sec", "[NX3;H1;!$(NC=O)]"),
    ("amine_tert", "[NX3;H0;!$(NC=O)]"),
    ("aniline", "[NX3][c]"),
    ("nitrile", "[NX1]#[CX2]"),
    ("nitro", "[N+](=O)[O-]"),
    ("ketone", "[#6][CX3](=O)[#6]"),
    ("aldehyde", "[CX3H1](=O)[#6]"),
    ("ether", "[OD2]([#6])[#6]"),
    ("thiol", "[SX2H]"),
    ("thioether", "[SX2]([#6])[#6]"),
    ("sulfonamide", "[SX4](=O)(=O)[NX3]"),
    ("sulfonyl", "[SX4](=O)(=O)[#6]"),
    ("phosphate", "[PX4](=O)"),
    ("fluoro", "[F]"),
    ("chloro", "[Cl]"),
    ("bromo", "[Br]"),
    ("arom_n", "[n]"),
    ("arom_o", "[o]"),
    ("alkene", "[CX3]=[CX3]"),
    ("alkyne", "[CX2]#[CX2]"),
]
FG_MOLS = [(nm, Chem.MolFromSmarts(sm)) for nm, sm in FG_PATTERNS]


# ---------------------------------------------------------------- utilities
def kmeans_centers(X, k, seed=0, iters=30):
    rng = np.random.RandomState(seed)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    c = Z[rng.choice(len(Z), k, replace=False)]
    for _ in range(iters):
        m = ((Z[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (m == j).any():
                c[j] = Z[m == j].mean(0)

    def assign2(A):
        return ((((A - mu) / sd)[:, None] - c[None]) ** 2).sum(-1).argmin(1)
    return c, assign2


def fit_logistic(X, y, l2=1.0, iters=100, warm=None):
    """Class-balanced L2 logistic regression, IRLS with a warm start."""
    pos, neg = float((y > 0).sum()), float((y == 0).sum())
    if pos == 0 or neg == 0:
        return None
    pw = neg / pos
    w = np.where(y > 0, pw, 1.0)
    Xd = np.hstack([np.ones((len(y), 1)), X])
    b = np.zeros(Xd.shape[1]) if warm is None else np.array(warm, float)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xd @ b)))
        g = Xd.T @ (w * (p - y)) + l2 * b
        W = w * p * (1 - p)
        H = (Xd * W[:, None]).T @ Xd + l2 * np.eye(Xd.shape[1])
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def fit_partial(X, y, offset, idx, l2=1.0, iters=100):
    """Refit ONLY the coefficients in idx (plus intercept); others frozen."""
    pos, neg = float((y > 0).sum()), float((y == 0).sum())
    if pos == 0 or neg == 0:
        return np.zeros(len(idx) + 1)
    pw = neg / pos
    w = np.where(y > 0, pw, 1.0)
    Z = np.hstack([np.ones((len(y), 1)), X[:, idx]])
    b = np.zeros(Z.shape[1])
    for _ in range(iters):
        eta = offset + Z @ b
        p = 1 / (1 + np.exp(-eta))
        g = Z.T @ (w * (p - y)) + l2 * b
        W = w * p * (1 - p)
        H = (Z * W[:, None]).T @ Z + l2 * np.eye(Z.shape[1])
        step = np.linalg.solve(H, g)
        b -= step
        if np.abs(step).max() < 1e-8:
            break
    return b


def pred(coef, X):
    return np.hstack([np.ones((len(X), 1)), X]) @ coef


def auc_of(z, y):
    o = np.argsort(z)
    r = np.empty(len(o))
    r[o] = np.arange(len(o))
    n1, n0 = int((y > 0).sum()), int((y == 0).sum())
    if not n1 or not n0:
        return float("nan")
    return (r[y > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


# ------------------------------------------------------------- vocabularies
def f_node(gs):
    rows = []
    for g in gs:
        x = g["x"].numpy() if hasattr(g["x"], "numpy") else np.asarray(g["x"])
        ei = g["edge_index"].numpy() if hasattr(g["edge_index"], "numpy") \
            else np.asarray(g["edge_index"])
        deg = np.bincount(ei[0], minlength=len(x)).astype(float)[:, None]
        rows.append(np.hstack([x, deg / max(deg.max(), 1.0)]))
    return rows


def f_ego(gs):
    """Domain-general local-structure signatures per node: [deg, log deg,
    #triangles through the node, mean neighbour degree]. No node features,
    no SMILES -- applicable to any graph (E3 vocabulary)."""
    rows = []
    for g in gs:
        x = g["x"].numpy() if hasattr(g["x"], "numpy") else np.asarray(g["x"])
        ei = g["edge_index"].numpy() if hasattr(g["edge_index"], "numpy") \
            else np.asarray(g["edge_index"])
        n = len(x)
        src, dst = ei[0], ei[1]
        nbrs = [set() for _ in range(n)]
        for a, b in zip(src, dst):
            nbrs[a].add(int(b))
        deg = np.bincount(src, minlength=n).astype(float)
        tri = np.zeros(n)
        nbrdeg = np.zeros(n)
        for v in range(n):
            nb = list(nbrs[v])
            nbrdeg[v] = np.mean(deg[nb]) if nb else 0.0
            t = 0
            for i in range(len(nb)):
                for j in range(i + 1, len(nb)):
                    if nb[j] in nbrs[nb[i]]:
                        t += 1
            tri[v] = t
        sig = np.stack([deg, np.log1p(deg), tri, nbrdeg], -1)
        rows.append(sig)
    return rows


def build_node(gs_src, gs_tgt):
    """K_NODE-histogram shares (v13-11 baseline)."""
    R = f_node(gs_src) + f_node(gs_tgt)
    X = np.vstack(R)
    gid = np.concatenate([np.full(len(r), i) for i, r in enumerate(R)])
    # plain kmeans on node rows
    rng = np.random.RandomState(0)
    mu, sd = X.mean(0), X.std(0) + 1e-6
    Z = (X - mu) / sd
    c = Z[rng.choice(len(Z), K_NODE, replace=False)]
    for _ in range(30):
        m = ((Z[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(K_NODE):
            if (m == j).any():
                c[j] = Z[m == j].mean(0)
    lab = ((Z[:, None] - c[None]) ** 2).sum(-1).argmin(1)
    n_s, n_t = len(gs_src), len(gs_tgt)
    H = np.zeros((n_s + n_t, K_NODE))
    for i in range(n_s + n_t):
        h = np.bincount(lab[gid == i], minlength=K_NODE).astype(float)
        H[i] = h / max(h.sum(), 1.0)
    return H[:n_s], H[n_s:], [f"node{j}" for j in range(K_NODE)]


def _brics_sets(gs):
    cache, out = {}, []
    for g in gs:
        s = g["smiles"] if isinstance(g["smiles"], str) else g["smiles"][0]
        v = cache.get(s)
        if v is None:
            m = Chem.MolFromSmiles(s)
            if m is None:
                v = frozenset()
            else:
                full = Chem.MolToSmiles(m)
                fs = BRICS.BRICSDecompose(m, singlePass=True)
                # drop the whole-molecule fragment (singlePass returns it)
                v = frozenset(f for f in fs if f != full)
            cache[s] = v
        out.append(v)
    return out


def build_brics(gs_src, gs_tgt):
    sets = _brics_sets(gs_src) + _brics_sets(gs_tgt)
    df = {}
    for v in sets:
        for f in v:
            df[f] = df.get(f, 0) + 1
    keep = [f for f, c in sorted(df.items(), key=lambda kv: -kv[1])
            if c >= DFMIN][:VMAX]
    if len(keep) < 6:
        return None, None, []
    ix = {f: i for i, f in enumerate(keep)}
    H = np.zeros((len(sets), len(keep)))
    for i, v in enumerate(sets):
        for f in v:
            j = ix.get(f)
            if j is not None:
                H[i, j] += 1.0
    H = H / np.maximum(H.sum(1, keepdims=True), 1.0)
    n_s = len(gs_src)
    return H[:n_s], H[n_s:], keep


def build_fg(gs_src, gs_tgt):
    H = np.zeros((len(gs_src) + len(gs_tgt), len(FG_MOLS)))
    for i, g in enumerate(list(gs_src) + list(gs_tgt)):
        s = g["smiles"] if isinstance(g["smiles"], str) else g["smiles"][0]
        m = Chem.MolFromSmiles(s)
        if m is None:
            continue
        for j, (_, patt) in enumerate(FG_MOLS):
            if patt is not None and m.HasSubstructMatch(patt):
                H[i, j] = 1.0
    H = H / np.maximum(H.sum(1, keepdims=True), 1.0)
    n_s = len(gs_src)
    return H[:n_s], H[n_s:], [nm for nm, _ in FG_MOLS]


# ------------------------------------------------------------ budget test
def cv_l2(Xb, yb, warm, grid=(0.1, 1.0, 10.0, 100.0), k=3, rng=None):
    """Ridge strength for a FULL refit, chosen by k-fold CV on the b labels.

    Without this, "uniform refit fails at small budget" would be an artefact
    of a hand-set penalty rather than a property of the budget.
    """
    if len(yb) < 6 or rng is None:
        return 1.0
    idx = rng.permutation(len(yb))
    folds = np.array_split(idx, k)
    best, bl = -1e9, 1.0
    for l2 in grid:
        sc = []
        for f in range(k):
            te = folds[f]
            tr = np.concatenate([folds[x] for x in range(k) if x != f])
            if len(np.unique(yb[tr])) < 2 or len(np.unique(yb[te])) < 2:
                continue
            bb = fit_logistic(Xb[tr], yb[tr], l2=l2, warm=warm)
            if bb is None:
                continue
            sc.append(auc_of(pred(bb, Xb[te]), yb[te]))
        if sc and np.mean(sc) > best:
            best, bl = float(np.mean(sc)), l2
    return bl


def budget_test(Hs_g, ys_g, Ht_g, yt_g, Hs_raw_g, Ht_raw_g, coef_src, rng,
                jj=J_TARGET, alt=None, glob=None):
    """Six update rules at matched label budget, held-out-fold AUC deltas.

    all    : full refit, fixed weak ridge (the naive uniform budget user)
    allR   : full refit, ridge strength CV-selected on the b labels
    chg    : intercept + the j fragments with the largest composition shift
    rnd    : intercept + j random fragments (placebo)
    rndTop : intercept + j random fragments drawn from the 2j most frequent
             ones (placebo with equally plausible chemistry; isolates
             "changed" from "merely frequent")
    oracle : intercept + the j fragments whose coefficient moved most
             (upper bound on what perfect targeting could buy)
    """
    n = len(yt_g)
    if n < MIN_STRAT:
        return None
    # targeting signal = raw composition shift (interpretable, and the same
    # quantity T1 correlates with the mechanism drop)
    d_share = np.abs(Ht_raw_g.mean(0) - Hs_raw_g.mean(0))
    top_chg = np.argsort(-d_share)[:jj]
    freq_pool = np.argsort(-Ht_raw_g.mean(0))[:max(10, 2 * jj)]
    var_pool = np.argsort(-Ht_raw_g.var(0))[:max(10, 2 * jj)]
    b_full = fit_logistic(Ht_g, yt_g, l2=1.0)
    if b_full is None:
        return None
    top_orc = np.argsort(-np.abs(b_full[1:] - coef_src[1:]))[:jj]
    rules = ["all", "allR", "chg", "chgOther", "chgGlob", "rnd", "rndTop",
             "rndVar", "oracle"]
    out = {r: {b: [] for b in BUDGETS} for r in rules}

    def push(rule, b, val):
        if np.isfinite(val):
            out[rule][b].append(float(val))

    order = rng.permutation(n)
    folds = np.array_split(order, NFOLD)
    for f in range(NFOLD):
        ev = folds[f]
        pool = np.concatenate([folds[x] for x in range(NFOLD) if x != f])
        base = auc_of(pred(coef_src, Ht_g[ev]), yt_g[ev])
        if not np.isfinite(base):
            continue
        for b in BUDGETS:
            if b > len(pool) - 10:
                continue
            sel = rng.choice(pool, b, replace=False)
            Xb, yb = Ht_g[sel], yt_g[sel]
            off_b = np.full(len(sel), coef_src[0])

            bb = fit_logistic(Xb, yb, l2=1.0, warm=coef_src)
            if bb is not None:
                push("all", b, auc_of(pred(bb, Ht_g[ev]), yt_g[ev]) - base)
            l2 = cv_l2(Xb, yb, coef_src, rng=rng)
            bb = fit_logistic(Xb, yb, l2=l2, warm=coef_src)
            if bb is not None:
                push("allR", b, auc_of(pred(bb, Ht_g[ev]), yt_g[ev]) - base)

            def part(idx):
                sb = fit_partial(Xb, yb, off_b, idx)
                return pred(coef_src, Ht_g[ev]) + np.hstack(
                    [np.ones((len(ev), 1)), Ht_g[ev][:, idx]]) @ sb

            push("chg", b, auc_of(part(top_chg), yt_g[ev]) - base)
            push("oracle", b, auc_of(part(top_orc), yt_g[ev]) - base)
            if alt is not None:
                push("chgOther", b, auc_of(part(alt), yt_g[ev]) - base)
            if glob is not None:
                push("chgGlob", b, auc_of(part(glob), yt_g[ev]) - base)

            rv = []
            for _ in range(NRAND):
                ridx = rng.choice(Ht_g.shape[1], jj, replace=False)
                v = auc_of(part(ridx), yt_g[ev]) - base
                if np.isfinite(v):
                    rv.append(v)
            if rv:
                push("rnd", b, float(np.mean(rv)))
            rv = []
            for _ in range(NRAND):
                ridx = rng.choice(freq_pool, jj, replace=False)
                v = auc_of(part(ridx), yt_g[ev]) - base
                if np.isfinite(v):
                    rv.append(v)
            if rv:
                push("rndTop", b, float(np.mean(rv)))
            rv = []
            for _ in range(NRAND):
                ridx = rng.choice(var_pool, jj, replace=False)
                v = auc_of(part(ridx), yt_g[ev]) - base
                if np.isfinite(v):
                    rv.append(v)
            if rv:
                push("rndVar", b, float(np.mean(rv)))
    return out


def main():
    global NRAND, NBOOT, NFOLD
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--datasets", default="BBBP:scaffold,HIV:concept")
    ap.add_argument("--vocabs", default="node,brics,fg")
    ap.add_argument("--nrand", type=int, default=NRAND)
    ap.add_argument("--nboot", type=int, default=NBOOT)
    ap.add_argument("--nfold", type=int, default=NFOLD)
    ap.add_argument("--out", default="results/brics_vocab.json")
    ap.add_argument("--rngbase", type=int, default=0,
                    help="offset for the fold/placebo RNG stream; run several "
                         "streams and aggregate to see run-to-run spread")
    args = ap.parse_args()
    NRAND, NBOOT, NFOLD = args.nrand, args.nboot, args.nfold

    t0 = time.time()
    res = {}
    for ds, shift in [tuple(x.split(":")) for x in args.datasets.split(",")]:
        cfg = rg.DS[ds]
        src0 = rg.load_split(cfg["root"], "no_shift_train", cfg["train_cap"],
                             0, cfg["task"])
        tgt0 = rg.load_split(cfg["root"], f"{shift}_test", 4000, 0,
                             cfg["task"])
        vocab_feats = {}
        all_fn = {"node": build_node, "brics": build_brics, "fg": build_fg}
        for name in args.vocabs.split(","):
            fn = all_fn[name]
            Hs, Ht, names = fn(src0, tgt0)
            if Hs is None:
                print(f"[{ds}] vocab {name}: skipped (too few units)")
                continue
            vocab_feats[name] = (Hs, Ht, names)
            print(f"[{ds}] vocab {name}: V={Hs.shape[1]} "
                  f"src {Hs.shape[0]} tgt {Ht.shape[0]}  "
                  f"({time.time() - t0:.0f}s)", flush=True)
        ds_res = {}
        for name, (Hs_raw, Ht_raw, names) in vocab_feats.items():
            # standardise on the SOURCE (no target information, no labels):
            # fragment shares are ~1e-2, so an unscaled L2 penalty dominates
            # the data term and any warm-started refit collapses to zero.
            mu_f = Hs_raw.mean(0)
            sd_f = Hs_raw.std(0)
            sd_f[sd_f < 1e-8] = 1.0
            Hs = (Hs_raw - mu_f) / sd_f
            Ht = (Ht_raw - mu_f) / sd_f
            # "subgraph profile" space = top-min(8,V) principal directions of
            # the SOURCE composition. This puts the 46-dim BRICS, 25-dim FG
            # and 8-dim node vocabularies on the same footing and stops the
            # high-dim sparse vocabularies from collapsing into empty
            # k-means clusters (for node, V=8, it is a rotation: unchanged).
            _, _, Vt = np.linalg.svd(Hs, full_matrices=False)
            n_pc = min(K_NODE, Vt.shape[0])
            P = Vt[:n_pc].T
            Hs_p, Ht_p = Hs @ P, Ht @ P
            rows, head = [], {k: [] for k in ["global", "special", "refit"]}
            t5 = {r: {b: [] for b in BUDGETS}
                  for r in ["all", "allR", "chg", "chgOther", "chgGlob",
                            "rnd", "rndTop", "rndVar", "oracle"]}
            t5_cells = []
            seed_changed, boot_stab = {}, []
            for seed in [0, 1, 2]:
                ys = (np.array([int(g["label"]) for g in src0]) > 0).astype(int)
                yt = (np.array([int(g["label"]) for g in tgt0]) > 0).astype(int)
                gc, assign = kmeans_centers(Hs_p, K_G, seed=seed)
                mem_s, mem_t = assign(Hs_p), assign(Ht_p)
                if seed == 0:
                    sz = [int((mem_t == g).sum()) for g in range(K_G)]
                    print(f"  [{name}] target stratum sizes {sz} "
                          f"(>=40: {sum(1 for v in sz if v >= 40)})")
                bg = fit_logistic(Hs, ys, l2=1.0)
                head["global"].append(auc_of(pred(bg, Ht), yt))
                spec = np.full(len(yt), np.nan)
                reft = np.full(len(yt), np.nan)
                chg_ids = []
                rng = np.random.RandomState(1000 + seed + args.rngbase)
                glob_set = np.argsort(
                    -np.abs(Ht_raw.mean(0) - Hs_raw.mean(0)))[:J_TARGET]
                strata = []
                for g in range(K_G):
                    isrc = np.where(mem_s == g)[0]
                    itgt = np.where(mem_t == g)[0]
                    if len(itgt) < 40 or len(isrc) < 40:
                        continue
                    strata.append(
                        (g, isrc, itgt,
                         Ht_raw[itgt].mean(0) - Hs_raw[isrc].mean(0)))
                # cross-stratum placebo: the top-j set of ANOTHER stratum,
                # same size and same "large shift" character, wrong identity
                top_sets = {gg: np.argsort(-np.abs(dd))[:J_TARGET]
                            for gg, _, _, dd in strata}
                order_g = [ss[0] for ss in strata]
                for i_s, (g, isrc, itgt, d_share) in enumerate(strata):
                    alt = top_sets[order_g[(i_s + 1) % len(order_g)]] \
                        if len(order_g) > 1 else None
                    bs = fit_logistic(Hs[isrc], ys[isrc], l2=1.0)
                    if bs is None:
                        continue
                    spec[itgt] = pred(bs, Ht[itgt])
                    bt = fit_logistic(Ht[itgt], yt[itgt], l2=1.0)
                    if bt is None:
                        continue
                    reft[itgt] = pred(bt, Ht[itgt])
                    am = int(np.argmax(np.abs(d_share)))
                    chg_ids.append(am)
                    rows.append(dict(
                        seed=seed, g=g, vocab=name, V=int(Hs.shape[1]),
                        n_src=int(len(isrc)), n_tgt=int(len(itgt)),
                        shift=float(.5 * np.abs(d_share).sum()),
                        drop=float(auc_of(reft[itgt], yt[itgt]) -
                                   auc_of(spec[itgt], yt[itgt])),
                        argmax=am,
                        auc_src_on_tgt=float(auc_of(spec[itgt], yt[itgt])),
                        share=[round(float(v), 4) for v in d_share]))
                    # T5 budget test on this stratum
                    r5 = budget_test(Hs[isrc], ys[isrc], Ht[itgt], yt[itgt],
                                     Hs_raw[isrc], Ht_raw[itgt], bs, rng,
                                     alt=alt, glob=glob_set)
                    if r5 is not None:
                        for rule in t5:
                            for b in BUDGETS:
                                t5[rule][b].extend(r5[rule][b])
                        t5_cells.append(dict(
                            seed=seed, g=g, n_tgt=int(len(itgt)),
                            stream=int(args.rngbase),
                            vals={r: {str(b): [float(x) for x in v]
                                      for b, v in r5[r].items()}
                                  for r in r5}))
                    # T2b bootstrap identity stability (fixed stratum):
                    # resample the TARGET half, recompute argmax |d_share|
                    for _ in range(NBOOT):
                        bi = rng.choice(len(itgt), len(itgt), replace=True)
                        d2 = (Ht_raw[itgt][bi].mean(0)
                              - Hs_raw[isrc].mean(0))
                        boot_stab.append(int(np.argmax(np.abs(d2))) == am)
                m = np.isfinite(spec)
                head["special"].append(auc_of(spec[m], yt[m]))
                head["refit"].append(auc_of(reft[m], yt[m]))
                seed_changed[seed] = chg_ids
            ag = []
            for a, b in [(0, 1), (0, 2), (1, 2)]:
                ca, cb = seed_changed[a], seed_changed[b]
                n = min(len(ca), len(cb))
                if n:
                    ag.append(float(np.mean(np.array(ca[:n]) ==
                                            np.array(cb[:n]))))
            sh = np.array([r["shift"] for r in rows])
            dr = np.array([r["drop"] for r in rows])
            corr = float(np.corrcoef(sh, dr)[0, 1]) if len(rows) > 3 else \
                float("nan")
            V = Hs.shape[1]
            ds_res[name] = dict(
                V=int(V), rows=rows,
                head={k: float(np.mean(v)) for k, v in head.items()},
                agree_cross_seed=float(np.mean(ag)) if ag else float("nan"),
                agree_boot=float(np.mean(boot_stab)) if boot_stab
                else float("nan"),
                corr_shift_drop=corr,
                t5={r: {str(b): (float(np.mean(v)) if v else float("nan"),
                                 int(len(v)))
                        for b, v in t5[r].items()} for r in t5},
                t5_cells=t5_cells,
                corr_by_seed={str(sd): (float(np.corrcoef(
                    [r["shift"] for r in rows if r["seed"] == sd],
                    [r["drop"] for r in rows if r["seed"] == sd])[0, 1])
                    if sum(1 for r in rows if r["seed"] == sd) > 3
                    else float("nan")) for sd in [0, 1, 2]})
            h = ds_res[name]["head"]
            print(f"\n[{ds}/{name}] V={V} strata {len(rows)}")
            print(f"  T4 AUC global {h['global']:.4f} | special "
                  f"{h['special']:.4f} | refit {h['refit']:.4f}  "
                  f"(spec gain {h['special'] - h['global']:+.4f}, "
                  f"refit gain {h['refit'] - h['special']:+.4f})")
            print(f"  T1 corr(shift,drop) {corr:+.3f}  mean drop "
                  f"{dr.mean() if len(dr) else float('nan'):+.4f}")
            print(f"  T2a cross-seed agree {ds_res[name]['agree_cross_seed']:.3f}"
                  f" (chance 1/V={1 / V:.3f}, adjusted "
                  f"{(ds_res[name]['agree_cross_seed'] - 1 / V) / (1 - 1 / V):+.3f})")
            print(f"  T2b bootstrap identity stability "
                  f"{ds_res[name]['agree_boot']:.3f}")
            for rule in ["all", "allR", "chg", "chgOther", "chgGlob", "rnd",
                         "rndTop", "rndVar", "oracle"]:
                cells = " ".join(
                    f"b{b}:{ds_res[name]['t5'][rule][str(b)][0] * 100:+.2f}"
                    for b in BUDGETS)
                print(f"  T5 {rule:6s} {cells}   (pt vs frozen source)")
            print(f"  [{time.time() - t0:.0f}s]", flush=True)
        res[ds] = ds_res
    json.dump(res, open(args.out, "w"), indent=1)
    print(f"\nsaved {args.out}")


if __name__ == "__main__":
    main()
