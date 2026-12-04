"""Transfer gate on GOOD-HIV / GOOD-ZINC (scaffold split) -- strata readouts.

GOOD's molecular datasets are single-label (HIV: binary, 3.5% positives;
ZINC: regression), so the GSC-style K=8 attribute readouts do not exist.
The decision layer is instead applied to **latent mechanism coordinates**:
K strata induced by cheap graph statistics (size, density, atom profile),
each with its own readout on a fixed random feature map psi.  This mirrors
the adjust-m machinery (q(u|G) strata + per-stratum readouts): the gate
decides, per stratum, whether to refit that stratum's readout on a small
labelled support from the deployment domain.

Decisions compared (paired, same source model, same support):
  off        gamma = 0, never refit (frozen source readouts)
  seg        SegmentedGate: heuristic below n_switch, split-BH above
  full       gamma = 1, refit every stratum on the whole support
  heur       level-alpha heuristic at every n (no FDR guarantee)

Support strata with fewer than MIN_STRAT examples cannot be tested and keep
the frozen readout (reject-by-default).

Metrics: ROC-AUC (rank statistic, no sklearn) for HIV; MAE/RMSE for ZINC.

Usage:
  python scripts/run_good_gate.py --dataset HIV --seeds 0,1,2,3,4
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "scripts"))

from rdkit import Chem, RDLogger                  # noqa: E402
from rdkit.Chem import AllChem                    # noqa: E402
from rdkit.Chem.Scaffolds import MurckoScaffold    # noqa: E402
from rdkit.DataStructs import ConvertToNumpyArray  # noqa: E402
from rdkit.ML.Cluster import Butina               # noqa: E402

RDLogger.DisableLog("rdApp.*")
_FP_CACHE = {}

from ctgnn.nn import make_encoder                      # noqa: E402
from ctgnn.sms import _fit_theta                       # noqa: E402
from ctgnn.gate import (SegmentedGate, bh_select,       # noqa: E402
                        chi2_1_p, split_statistics)

DS = {
    "HIV": dict(root="results/good/GOODHIV/scaffold/processed",
                task="cls", n_class=2, train_cap=9000, epochs=40),
    "ZINC": dict(root="results/good/GOODZINC/scaffold/processed",
                 task="reg", n_class=1, train_cap=12000, epochs=30),
    "BBBP": dict(root="results/good/BBBP/scaffold/processed",
                 task="cls", n_class=2, train_cap=4000, epochs=40),
    "BACE": dict(root="results/good/BACE/scaffold/processed",
                 task="cls", n_class=2, train_cap=4000, epochs=40),
    # ChEMBL 29 IC50, curated by scripts/curate_chembl.py and split by
    # build_molnet.py (same Murcko protocol as BBBP/BACE). CHEMBL is the single
    # largest target; CHEMBLM is the top-8 union with a median label. Both are
    # here for the large-n real-data arm: BBBP's scaffold-disjoint pool is only
    # 413 molecules, so Sec. 7.21 could not go past n=256.
    "CHEMBL": dict(root="results/good/CHEMBL_IC50/scaffold/processed",
                   task="cls", n_class=2, train_cap=20000, epochs=30),
    "CHEMBLM": dict(root="results/good/CHEMBL_MULTI/scaffold/processed",
                    task="cls", n_class=2, train_cap=30000, epochs=30),
    # Official DrugOOD lbap_core_ic50_scaffold, rebuilt by running DrugOOD's own
    # curator on the verified chembl_29 dump (`curate_drugood.py`) and then
    # featurised by `build_drugood.py`. Splits keep the official semantics:
    # no_shift_train / id_val / id_test / scaffold_val / scaffold_test.
    # train_cap=0: the official train split (22 304) is used whole -- it is
    # already small enough on this box and subsampling would weaken the
    # "official protocol" claim. Positive rate .943 (core IC50 is an active-
    # heavy set, thr pIC50 = 5).
    "DRUGOOD": dict(root="results/good/DRUGOOD_IC50/scaffold/processed",
                    task="cls", n_class=2, train_cap=0, epochs=30),
    # --- E2 breadth (v13-18 plan): additional GOOD splits, no new download --
    "HIVSZ": dict(root="results/good/GOODHIV/size/processed",
                  task="cls", n_class=2, train_cap=9000, epochs=40),
    "ZINCB": dict(root="results/good/GOODZINC/scaffold/processed",
                  task="reg", n_class=1, train_cap=12000, epochs=30),
    "ZINCSZ": dict(root="results/good/GOODZINC/size/processed",
                   task="reg", n_class=1, train_cap=12000, epochs=30),
    # --- E3 non-molecular (v13-18 plan): GOODMotif, 3-class motif type -----
    "MOTIFB": dict(root="results/good/GOODMotif/basis/processed",
                   task="cls", n_class=3, train_cap=9000, epochs=40),
    "MOTIFS": dict(root="results/good/GOODMotif/size/processed",
                   task="cls", n_class=3, train_cap=9000, epochs=40),
    # --- E2 official split (v13-18 plan): OGBG official scaffold split,
    # built by build_ogbg.py from snap.stanford.edu zips (no re-split) -----
    "OGBHIV": dict(root="results/good/OGBHIV/scaffold/processed",
                   task="cls", n_class=2, train_cap=6000, epochs=40),
    "OGBBACE": dict(root="results/good/OGBBACE/scaffold/processed",
                    task="cls", n_class=2, train_cap=4000, epochs=40),
    "OGBBBBP": dict(root="results/good/OGBBBBP/scaffold/processed",
                    task="cls", n_class=2, train_cap=4000, epochs=40),
    "OGBCLINTOX": dict(root="results/good/OGBCLINTOX/scaffold/processed",
                       task="cls", n_class=2, train_cap=4000, epochs=40),
    # --- N1 (v13-19 post-check): real NON-molecular social graphs
    # (TUDataset IMDB-BINARY, build_tud.py), size-shift domain split;
    # no node features -> ego structural vocabulary ------
    "IMDBB": dict(root="results/good/IMDBB/size/processed",
                  task="cls", n_class=2, train_cap=0, epochs=60),
    # N1 control split: same real graphs, DENSITY domain shift
    "IMDBBD": dict(root="results/good/IMDBB/density/processed",
                   task="cls", n_class=2, train_cap=0, epochs=60),
    # N1-v2 POSITIVE hunt: real proteins (TUDataset PROTEINS), node features
    # = one-hot secondary-structure word + log-deg + attr; size / density
    # domain splits (build_tud_prot.py)
    "PROTB": dict(root="results/good/PROTB/size/processed",
                  task="cls", n_class=2, train_cap=0, epochs=60),
    "PROTBD": dict(root="results/good/PROTB/density/processed",
                   task="cls", n_class=2, train_cap=0, epochs=60),
    # N1-v3 POSITIVE hunt: Cora citation network, ego-graph classification
    # with a REAL degree-domain shift (GOOD-Cora degree convention;
    # build_cora_ego.py); node vocabulary over bag-of-words clusters
    "CORAE": dict(root="results/good/CORAE/degree/processed",
                  task="cls", n_class=2, train_cap=0, epochs=60),
    # N1-v4: ogbn-arxiv ego graphs, TIME domain shift (size distribution
    # fixed; mechanism = subject area <-> citation-neighbourhood topics)
    "ARXIVE": dict(root="results/good/ARXIVE/time/processed",
                   task="cls", n_class=2, train_cap=6000, epochs=60),
}
K = 4                    # strata
MIN_STRAT = 6            # min support examples per stratum to test at all
STAT_DIM = 6


# ---------------------------------------------------------------------------
# data
# ---------------------------------------------------------------------------
def load_split(root: str, name: str, cap: int = 0, seed: int = 0,
               task: str = "cls"):
    data, slices = torch.load(f"{root}/{name}.pt", weights_only=False)
    n = data.y.shape[0]
    idx_all = np.arange(n)
    if cap and cap < n:
        rng = np.random.RandomState(seed)
        if task == "cls":                       # keep positives, cap negatives
            pos = idx_all[data.y.flatten().numpy() > 0]
            neg = idx_all[data.y.flatten().numpy() == 0]
            if cap <= len(pos):
                # balanced subsample when the cap is below the positive count
                # (DrugOOD core IC50 is 78-94% positive, so a plain
                # "cap - len(pos)" would go negative)
                take_pos = int(round(cap * len(pos) / n))
                take_neg = max(0, cap - take_pos)
                idx_all = np.concatenate([
                    rng.choice(pos, take_pos, replace=False),
                    rng.choice(neg, min(take_neg, len(neg)), replace=False)])
            else:
                neg = rng.choice(neg, min(cap - len(pos), len(neg)),
                                 replace=False)
                idx_all = np.concatenate([pos, neg])
        else:
            idx_all = rng.choice(n, cap, replace=False)
        idx_all.sort()
    graphs = []
    for i in idx_all:
        x = data.x[slices["x"][i]:slices["x"][i + 1]].float()
        ei = data.edge_index[:, slices["edge_index"][i]:slices["edge_index"][i + 1]].long()
        g = dict(x=x, edge_index=ei,
                 label=float(data.y[i]) if task == "reg" else int(data.y[i]))
        try:
            g["env"] = int(data.env_id[i])
        except (AttributeError, IndexError):
            try:
                g["env"] = int(data.domain_id[i])
            except (AttributeError, IndexError):
                g["env"] = 0
        try:
            g["smiles"] = str(data.smiles[i])
        except (AttributeError, IndexError):
            g["smiles"] = ""
        nn_ = x.shape[0]
        ne = ei.shape[1] / 2.0
        xm = x.mean(0)
        # use first 3 mean features (pad when node feature dim < 3, e.g.
        # GOODMotif: 1; truncate when > 3, e.g. molecules: 9)
        xm_v = np.asarray(xm.numpy() if hasattr(xm, "numpy") else xm)
        xm_p = (np.pad(xm_v, (0, 3 - len(xm_v)))[:3] if len(xm_v) < 3
                else xm_v[:3])
        g["stats"] = np.array([np.log(nn_ + 1), ne / max(nn_, 1),
                               float(xm_p[0]), float(xm_p[1]),
                               float(xm_p[2]), float(x.std(0).mean())],
                              dtype=np.float32)
        graphs.append(g)
    return graphs


def collate(graphs, task="cls"):
    xs, eis, bs, ys, qs, es = [], [], [], [], [], []
    off = 0
    for i, g in enumerate(graphs):
        xs.append(g["x"])
        eis.append(g["edge_index"] + off)
        bs.append(torch.full((g["x"].shape[0],), i, dtype=torch.long))
        ys.append(g["label"])
        qs.append(g["q"])
        es.append(g["env"])
        off += g["x"].shape[0]
    y = (torch.tensor(ys, dtype=torch.float) if task == "reg"
         else torch.tensor(ys, dtype=torch.long))
    return dict(x=torch.cat(xs, 0),
                edge_index=torch.cat(eis, 1),
                batch=torch.cat(bs, 0),
                y=y,
                q=torch.tensor(np.stack(qs), dtype=torch.float),
                env=torch.tensor(es, dtype=torch.long),
                num_graphs=len(graphs))


def assign_strata(graphs, centers, temp=0.5):
    """Soft strata posterior q(k|G) from graph statistics (deterministic)."""
    S = np.stack([g["stats"] for g in graphs])
    d2 = ((S[:, None, :] - centers[None]) ** 2).sum(-1)     # (N, K)
    d2 = d2 - d2.min(1, keepdims=True)                       # softmax-stable
    q = np.exp(-d2 / temp)
    q /= q.sum(1, keepdims=True)
    for g, qi in zip(graphs, q):
        g["q"] = qi
    return graphs


# ---------------------------------------------------------------------------
# stratum coordinate B: chemotype (Murcko scaffold) clusters
# ---------------------------------------------------------------------------
def _scaf_fp(smiles: str):
    """Murcko-scaffold Morgan fingerprint as a sorted index tuple (cached)."""
    key = smiles or ""
    if key in _FP_CACHE:
        return _FP_CACHE[key]
    out = ()
    m = Chem.MolFromSmiles(key) if key else None
    if m is not None:
        try:
            sc = MurckoScaffold.GetScaffoldForMol(m)
        except Exception:
            sc = None
        if sc is None or sc.GetNumAtoms() == 0:
            sc = m
        fp = AllChem.GetMorganFingerprintAsBitVect(sc, 2, nBits=2048)
        arr = np.zeros(2048, dtype=np.uint8)
        ConvertToNumpyArray(fp, arr)
        out = tuple(np.nonzero(arr)[0].tolist())
    _FP_CACHE[key] = out
    return out


def _fp_mat(fps):
    """(m, 2048) float32 binary matrix from index tuples."""
    A = np.zeros((len(fps), 2048), dtype=np.float32)
    for i, f in enumerate(fps):
        if f:
            A[i, list(f)] = 1.0
    return A


def _tani_block(A, B):
    """Tanimoto similarity between row blocks (binary matmuls)."""
    inter = A @ B.T
    na = A.sum(1, keepdims=True)
    nb = B.sum(1)[None, :]
    den = na + nb - inter
    return inter / np.maximum(den, 1e-9)


def scaffold_centers(train_graphs, k: int = K, cutoff: float = 0.45,
                     pool: int = 2500):
    """Cluster Murcko scaffolds of the source set; return k cluster medoids."""
    keys = {}
    for g in train_graphs:
        f = _scaf_fp(g.get("smiles", ""))
        if f:
            keys[f] = keys.get(f, 0) + 1
    if not keys:
        return []
    items = sorted(keys.items(), key=lambda kv: -kv[1])[:pool]
    F = [f for f, _ in items]
    n = len(F)
    if n <= k:
        return F
    A = _fp_mat(F)
    sim = _tani_block(A, A)
    iu = np.triu_indices(n, 1)
    dists = (1.0 - sim[iu]).astype(np.float64).tolist()
    try:
        clusters = Butina.ClusterData(dists, n, cutoff, isDistData=True)
    except Exception:
        return F[:k]
    clusters = sorted(clusters, key=lambda c: -sum(items[i][1] for i in c))
    centers = []
    for c in clusters[:k]:
        idx = list(c)
        sub = sim[np.ix_(idx, idx)].mean(1)
        centers.append(F[idx[int(sub.argmax())]])
    return centers


def assign_scaffold_strata(graphs, centers, temp=0.08, chunk=4096):
    """Soft strata posterior q(k|G) from Tanimoto similarity to scaffold medoids."""
    if not centers:
        for g in graphs:
            g["q"] = np.full(K, 1.0 / K, dtype=np.float32)
        return graphs
    M = _fp_mat(centers)                       # (K, 2048)
    fps = [_scaf_fp(g.get("smiles", "")) for g in graphs]
    for i in range(0, len(graphs), chunk):
        A = _fp_mat(fps[i:i + chunk])
        sims = _tani_block(A, M)               # (m, K)
        s = (sims - sims.max(1, keepdims=True)) / temp
        q = np.exp(s)
        q /= q.sum(1, keepdims=True)
        for g, qi in zip(graphs[i:i + chunk], q):
            g["q"] = qi.astype(np.float32)
    return graphs


def kmeans_centers(stats: np.ndarray, k: int = K, seed: int = 0, iters=25):
    rng = np.random.RandomState(seed)
    mu, sd = stats.mean(0), stats.std(0) + 1e-6
    X = (stats - mu) / sd
    c = X[rng.choice(len(X), k, replace=False)]
    for _ in range(iters):
        lab = ((X[:, None] - c[None]) ** 2).sum(-1).argmin(1)
        for j in range(k):
            if (lab == j).any():
                c[j] = X[lab == j].mean(0)
    # back to raw scale so posteriors use raw distances
    return c * sd + mu


# ---------------------------------------------------------------------------
# model: shared encoder + per-stratum readouts on a fixed feature map
# ---------------------------------------------------------------------------
class StrataNet(torch.nn.Module):
    def __init__(self, in_dim=9, hidden=64, layers=3, rd=64, k=K,
                 method="gate", backbone="gin"):
        super().__init__()
        self.method = method     # gate | dir | gsat | ciga | eerm
        self.enc = make_encoder(backbone, in_dim, hidden, layers, 0.15)
        d = self.enc.out_dim
        self.rd = rd
        self._q = None
        self.register_buffer("A", torch.randn(d, rd - d) / d ** 0.5)
        self.theta = torch.nn.Parameter(torch.zeros(k, rd))
        torch.nn.init.normal_(self.theta, 0, 0.1)
        if method in ("dir", "gsat", "ciga", "eerm"):
            # baselines have a single readout (they pool with their own mask)
            self.theta1 = torch.nn.Parameter(torch.zeros(rd))
            torch.nn.init.normal_(self.theta1, 0, 0.1)
            # node-level selection head over [h, deg]: DIR's causal attention
            # and GSAT's mask distribution share this parametrisation
        if method in ("dir", "gsat", "ciga", "ciga_gate"):
            self.sel = torch.nn.Sequential(
                torch.nn.Linear(d + 1, hidden), torch.nn.GELU(),
                torch.nn.Linear(hidden, 1))

    def psi(self, z):
        return torch.cat([z, F.elu(z @ self.A)], dim=-1)

    def pooled(self, b):
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        z = torch.zeros(b["num_graphs"], h.shape[-1])
        z.index_add_(0, b["batch"], h)
        return z / torch.bincount(b["batch"],
                                  minlength=b["num_graphs"]
                                  ).unsqueeze(-1).float()

    def rep(self, b):
        """Representation the readouts see.  Default = masked/mean pooling.

        `ciga_gate` overrides it with CIGA's causal + spurious sum, which is
        what makes the decision layer composable with a causal backbone.
        """
        if self.method == "ciga_gate":
            zc, zs = self.zsplit(b)
            return zc + zs
        if self.method in ("dir", "gsat"):
            return self.pooled_masked(b, self.mask(b))
        return self.pooled(b)

    def readout(self, z):
        """Scalar score per graph from a representation (gated or single)."""
        p = self.psi(z)
        if self.method in ("gate", "ciga_gate"):
            return (p @ self.theta.t() * self._q).sum(-1)
        return p @ self.theta1

    def zsplit(self, b):
        """CIGA's causal / spurious decomposition on node masks."""
        m = self.mask(b)
        return self.pooled_masked(b, m), self.pooled_masked(b, 1.0 - m)

    def score(self, b):
        self._q = b["q"]
        return self.readout(self.rep(b))

    def mask(self, b, temp=0.7):
        """Node mask from the selection head (DIR attention / GSAT mask)."""
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        deg = (torch.bincount(b["batch"], minlength=b["x"].shape[0])
               .float().unsqueeze(-1) / 8.0)
        m = torch.sigmoid(self.sel(torch.cat([h, deg], -1)) / temp).squeeze(-1)
        return m

    def pooled_masked(self, b, m):
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        z = torch.zeros(b["num_graphs"], h.shape[-1])
        z.index_add_(0, b["batch"], h * m.unsqueeze(-1))
        mass = torch.zeros(b["num_graphs"])
        mass.index_add_(0, b["batch"], m)
        return z / mass.clamp(min=1e-6).unsqueeze(-1)


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def auc(scores: np.ndarray, labels: np.ndarray) -> float:
    o = np.argsort(scores)
    r = np.empty(len(scores), dtype=float)
    r[o] = np.arange(1, len(scores) + 1)
    # midranks for ties
    s_sorted = scores[o]
    i = 0
    while i < len(s_sorted):
        j = i
        while j + 1 < len(s_sorted) and s_sorted[j + 1] == s_sorted[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + j + 2) / 2.0
        i = j + 1
    n1 = float((labels > 0).sum())
    n0 = len(labels) - n1
    if n1 == 0 or n0 == 0:
        return float("nan")
    return float((r[labels > 0].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


# ---------------------------------------------------------------------------
# gate decisions on strata
# ---------------------------------------------------------------------------
def strata_support(psi_s, q_s, y_s, split_seed):
    """Hard-assign support graphs to strata; return per-stratum index sets."""
    hard = q_s.argmax(-1)
    out = {}
    for k in range(K):
        idx = torch.where(hard == k)[0]
        out[k] = idx
    return out


def refit_accs(model, theta, b_sup, b_t):
    """AUC under readout matrix ``theta`` (K, rd)."""
    model.eval()
    with torch.no_grad():
        s_t = _score_with(model, b_t, theta)
        return s_t


def _score_with(model, b, theta):
    z = model.pooled(b)
    p = model.psi(z)
    if theta.dim() == 1:
        return p @ theta
    return (p @ theta.t() * b["q"]).sum(-1)


def gate_eval(model, b_sup, y_sup_np, b_t, y_t_np, n_switch=0, q_fdr=0.10,
              task="cls", seed=0, force_accept=None):
    """n_switch=0 -> 2*rd, the feasibility floor from §3.7 Prop. 5."""
    """Return AUC (or MAE) for each decision arm + accept sets."""
    with torch.no_grad():
        psi_s = model.psi(model.rep(b_sup))
        psi_t = model.psi(model.rep(b_t))
    q_s = b_sup["q"]
    y_sup_t = torch.as_tensor(y_sup_np, dtype=torch.float)
    hard = q_s.argmax(-1)
    src = model.theta.detach()
    res = dict(accept_heur=[], accept_seg=[], refit_idx=[])
    n = psi_s.shape[0]

    # ---- per-stratum statistics -------------------------------------------
    heur_stats, split_ps, A_thetas = [], [], []
    rng = np.random.RandomState(seed)
    perm = rng.permutation(n)
    half = n // 2
    iA, iB = torch.as_tensor(perm[:half]), torch.as_tensor(perm[half:])
    for k in range(K):
        idx = torch.where(hard == k)[0]
        if len(idx) < 2 * MIN_STRAT:
            heur_stats.append(-np.inf)           # untestable -> reject
            split_ps.append(1.0)
            A_thetas.append(None)
            continue
        # heuristic (in-sample) statistic
        if task == "reg":
            mse0 = _loss_with(psi_s[idx], None, y_sup_t[idx], src[k], task)
            _, th = _fit_stratum(psi_s[idx], q_s[idx][:, k],
                                 y_sup_t[idx], src[k], task)
            mse1 = _loss_with(psi_s[idx], None, y_sup_t[idx], th, task) + 1e-9
            heur_stats.append(len(idx) * float(np.log(mse0 / mse1)))
        else:
            pw0 = _pos_weight(y_sup_t[idx])
            nll0 = _loss_with(psi_s[idx], pw0, y_sup_t[idx], src[k], task)
            nll1, th = _safe_fit(psi_s[idx], y_sup_t[idx], src[k], task)
            heur_stats.append(2.0 * len(idx) * (nll0 - nll1))
        # split statistic: fit on A (stratum members), eval on B
        iA_k = idx[torch.isin(idx, iA)]
        iB_k = idx[torch.isin(idx, iB)]
        if len(iA_k) < MIN_STRAT or len(iB_k) < MIN_STRAT:
            split_ps.append(1.0)
            A_thetas.append(None)
            continue
        if task == "reg":
            _, thA = _fit_stratum(psi_s[iA_k], q_s[iA_k][:, k],
                                  y_sup_t[iA_k], src[k], task)
            mseB0 = _loss_with(psi_s[iB_k], None, y_sup_t[iB_k], src[k], task)
            mseB1 = _loss_with(psi_s[iB_k], None, y_sup_t[iB_k], thA,
                               task) + 1e-9
            split_ps.append(chi2_1_p(len(iB_k) * float(np.log(mseB0 / mseB1))))
        else:
            _, thA = _safe_fit(psi_s[iA_k], y_sup_t[iA_k], src[k], task)
            pwB = _pos_weight(y_sup_t[iB_k])
            nllB0 = _loss_with(psi_s[iB_k], pwB, y_sup_t[iB_k], src[k], task)
            nllB1 = _loss_with(psi_s[iB_k], pwB, y_sup_t[iB_k], thA, task)
            split_ps.append(chi2_1_p(2.0 * len(iB_k) * (nllB0 - nllB1)))
        A_thetas.append(thA)

    # ---- decisions ---------------------------------------------------------
    thr = 0.0
    from ctgnn.gate import _P95
    thr = _P95(model.rd)
    res["accept_heur"] = [k for k in range(K) if heur_stats[k] > thr]
    n_sw = n_switch or 2 * int(model.rd)
    res["accept_seg"] = ([k for k in range(K) if heur_stats[k] > thr]
                         if n < n_sw else bh_select(split_ps, q_fdr))
    if force_accept is not None:      # decision-validation gate (§7.21)
        res["accept_seg"] = [int(k) for k in force_accept]
    res["p_split"] = split_ps
    res["heur_stats"] = [None if s == -np.inf else float(s) for s in heur_stats]

    def auc_with(sel, fit_on_all=False):
        th = src.clone()
        for k in sel:
            if fit_on_all:
                idx = torch.where(hard == k)[0]
                if len(idx) >= MIN_STRAT:
                    _, thk = (_fit_stratum(psi_s[idx], q_s[idx][:, k],
                                            y_sup_t[idx], src[k], task)
                              if task == "reg"
                              else _safe_fit(psi_s[idx], y_sup_t[idx],
                                             src[k], task))
                    th[k] = thk
            elif A_thetas[k] is not None:
                th[k] = A_thetas[k]
        return _metric(model, b_t, y_t_np, th, task)

    res["auc_off"] = _metric(model, b_t, y_t_np, src, task)
    res["auc_heur"] = auc_with(res["accept_heur"])
    res["auc_seg"] = auc_with(res["accept_seg"])
    res["auc_full"] = auc_with(list(range(K)), fit_on_all=True)

    # ---- counterfactual decision quality --------------------------------
    # The accept set should predict "refitting this attribute helps on the
    # target".  That quantity is measurable on any dataset with target labels
    # (no attribute ground truth needed): refit attribute k alone and read the
    # change in the deployment metric.  Precision/recall of ``accept_seg``
    # against that oracle is the honest way to score the *decision*, which is
    # what this paper actually contributes -- the AUC delta is a different
    # (and, on real data, much weaker) question.
    th_full = src.clone()
    for k in range(K):
        idx = torch.where(hard == k)[0]
        if len(idx) >= MIN_STRAT:
            _, thk = (_fit_stratum(psi_s[idx], q_s[idx][:, k],
                                   y_sup_t[idx], src[k], task)
                      if task == "reg" else
                      _safe_fit(psi_s[idx], y_sup_t[idx], src[k], task))
            th_full[k] = thk
    base = res["auc_off"]
    sign = -1.0 if task == "reg" else 1.0      # MAE: lower is better
    dq = []
    for k in range(K):
        th = src.clone()
        th[k] = th_full[k]
        dq.append(sign * (_metric(model, b_t, y_t_np, th, task) - base))
    oracle = [k for k in range(K) if dq[k] > 0]
    acc_set = set(res["accept_seg"])
    tp = len(acc_set & set(oracle))
    res.update(dq=[float(x) for x in dq], dq_oracle=oracle,
               dq_prec=(tp / len(acc_set) if acc_set else None),
               dq_recall=(tp / len(oracle) if oracle else None),
               dq_base_prec=len(oracle) / float(K))
    return res


def _safe_fit(psi, y, theta0, task="cls"):
    """Refit with numeric-failure guard (imbalanced strata can blow up LBFGS).

    For binary tasks the refit is class-balanced: positives are weighted by
    neg/pos so the refit cannot collapse to the majority class (the measured
    failure: an unweighted refit on a 3.5%-positive support pushed the score
    to a constant and AUC fell to chance while CE still improved -- the LR
    statistic and the deployment metric disagree if the refit is allowed to
    change the base rate)."""
    if task == "cls":
        pos = float((y > 0).sum())
        neg = float((y == 0).sum())
        if pos == 0:
            return _loss_with(psi, _pos_weight(y), y, theta0, task), theta0.clone()
        pw = neg / pos
        th = theta0.clone().requires_grad_(True)
        opt = torch.optim.LBFGS([th], lr=1.0, max_iter=150,
                                line_search_fn="strong_wolfe")

        def closure():
            opt.zero_grad()
            nll = F.binary_cross_entropy_with_logits(
                psi @ th, y, pos_weight=torch.tensor(float(pw)),
                reduction="mean")
            (nll + 0.05 * (th * th).sum() / th.numel()).backward()
            return nll + 0.05 * (th * th).sum() / th.numel()

        try:
            opt.step(closure)
        except Exception:
            return _loss_with(psi, _pos_weight(y), y, theta0, task), theta0.clone()
        th = th.detach()
        if not torch.isfinite(th).all():
            return _loss_with(psi, _pos_weight(y), y, theta0, task), theta0.clone()
        nll = _loss_with(psi, None, y, th, task)
        return nll, th
    try:
        nll, th = _fit_theta(psi, y, theta0)
        if not torch.isfinite(th).all():
            return _loss_with(psi, _pos_weight(y), y, theta0, task), theta0.clone()
        return nll, th
    except Exception:
        return _loss_with(psi, _pos_weight(y), y, theta0, task), theta0.clone()


def _fit_stratum(psi, q, y, theta0, task):
    """Weighted ridge refit for regression (closed form, q as weight)."""
    if task == "reg":
        X = psi.double()
        yv = y.double()
        w = q.double()
        lam = 0.05
        A = X.t() @ (X * w.unsqueeze(-1)) + lam * torch.eye(X.shape[1]).double()
        b = X.t() @ (w * yv)
        th = torch.linalg.solve(A, b).float()
        return 0.0, th
    # binary: reuse gradient refit with q weights folded via repeat
    nll, th = _fit_theta(psi, y, theta0)
    return nll, th


def _loss_with(psi, pw, y, theta, task):
    """Hypothesis NLL on a set; ``pw`` is the pos_weight used by the refit so
    both hypotheses under the LR statistic share one objective."""
    if task == "reg":
        pred = psi @ theta
        return float(F.mse_loss(pred, y, reduction="mean"))
    if pw is not None:
        return float(F.binary_cross_entropy_with_logits(
            psi @ theta, y, pos_weight=torch.tensor(float(pw)),
            reduction="mean"))
    return float(F.binary_cross_entropy_with_logits(psi @ theta, y,
                                                    reduction="mean"))


def _pos_weight(y):
    pos = float((y > 0).sum())
    neg = float((y == 0).sum())
    return None if pos == 0 else neg / pos


def _metric(model, b_t, y_t, theta, task):
    with torch.no_grad():
        s = _score_with(model, b_t, theta)
    if task == "reg":
        pred = s.numpy()
        return float(np.abs(pred - y_t).mean())
    return auc(s.numpy(), y_t)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="HIV", choices=list(DS))
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--supports", default="32,128,512")
    ap.add_argument("--shift", default="covariate",
                    choices=["covariate", "concept", "no_shift", "scaffold"])
    ap.add_argument("--out", default="")
    ap.add_argument("--method", default="gate",
                    choices=["gate", "dir", "gsat", "ciga", "ciga_gate",
                             "eerm"])
    ap.add_argument("--strata", default="graph", choices=["graph", "scaffold"],
                    help="stratum coordinate: graph statistics or chemotype")
    ap.add_argument("--scaf-cut", type=float, default=0.45)
    ap.add_argument("--epochs", type=int, default=0)
    ap.add_argument("--backbone", default="gin", choices=["gin", "gcn", "transformer"])
    ap.add_argument("--env-mode", default="domain",
                    choices=["domain", "strata"],
                    help="what DIR's invariance penalty groups on: the dataset's "
                         "own env_id (DrugOOD domain_id is a molecule cluster, "
                         "so batches hold ~1 molecule per env and the penalty "
                         "goes silent) or the K coarse strata")
    args = ap.parse_args()
    cfg = DS[args.dataset]
    torch.manual_seed(0)

    records = []
    for seed in [int(s) for s in args.seeds.split(",")]:
        print(f"[seed {seed}] loading", flush=True)
        torch.manual_seed(seed)
        np.random.seed(seed)
        tr = load_split(cfg["root"], "no_shift_train", cfg["train_cap"],
                        seed, cfg["task"])
        if cfg["task"] == "reg":                    # z-score labels (train stats)
            yv = np.array([g["label"] for g in tr])
            mu, sd = float(yv.mean()), float(yv.std() + 1e-9)
            for g in tr:                            # normalize the train split too
                g["label"] = (g["label"] - mu) / sd
        else:
            mu, sd = 0.0, 1.0
        stats = np.stack([g["stats"] for g in tr])
        if args.strata == "graph":
            centers = kmeans_centers(stats, seed=seed)
            _assign = assign_strata
        else:
            centers = scaffold_centers(tr, cutoff=args.scaf_cut)
            _assign = assign_scaffold_strata
            cnt = np.zeros(K, dtype=int)
            tmp = _assign([dict(smiles=g.get("smiles", "")) for g in tr], centers)
            for g in tmp:
                cnt[int(np.argmax(g["q"]))] += 1
            print(f"  scaffold strata (train hard counts) {cnt.tolist()}", flush=True)
        tr = _assign(tr, centers)
        if args.env_mode == "strata":
            # DIR's penalty needs >=2 examples per env inside a batch. DrugOOD's
            # official domain_id is a scaffold cluster with ~3 molecules each,
            # so a 128-batch has ~120 singleton envs and the penalty is skipped.
            # Group by the coarse stratum instead and say so in the text.
            for g in tr:
                g["env"] = int(np.argmax(g["q"]))
            cnt_env = np.bincount([g["env"] for g in tr], minlength=K)
            print(f"  env-mode=strata: {cnt_env.tolist()}", flush=True)

        model = StrataNet(in_dim=tr[0]["x"].shape[1], method=args.method,
                          backbone=args.backbone)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
        n = len(tr)
        for ep in range(args.epochs or cfg["epochs"]):
            model.train()
            perm = torch.randperm(n)
            for i in range(0, n, 128):
                b = collate([tr[j] for j in perm[i:i + 128]], cfg["task"])
                s = model.score(b)
                if cfg["task"] == "reg":
                    loss = F.mse_loss(s, b["y"])
                else:
                    loss = F.binary_cross_entropy_with_logits(
                        s, b["y"].float())
                if model.method == "dir":
                    # DIR (Yu et al. 2021): causal-attention subgraph should
                    # be environment-invariant -- penalty = per-dim variance
                    # of the masked representation across env groups in batch
                    m = model.mask(b)
                    zm = model.pooled_masked(b, m)
                    grp = [zm[b["env"] == e] for e in b["env"].unique()
                           if (b["env"] == e).sum() > 1]
                    if len(grp) >= 2:      # BBBP has 1 025 scaffold envs
                        var = torch.stack([g.var(0) for g in grp]).mean()
                        loss = loss + 1.0 * var + 0.01 * m.mean()
                elif model.method in ("ciga", "ciga_gate"):
                    # CIGA (Chen et al. ICLR'22): causal subgraph + spurious
                    # subgraph; invariance by *intervention* on the spurious
                    # part -- pair z_c(i) with z_s(j != i) and keep the label
                    model._q = b["q"]
                    zc, zs = model.zsplit(b)
                    perm_j = torch.randperm(zc.shape[0])
                    s_i = model.readout(zc + zs)
                    s_j = model.readout(zc + zs[perm_j])
                    if cfg["task"] == "reg":
                        loss = F.mse_loss(s, b["y"]) + F.mse_loss(
                            s_i, b["y"]) + F.mse_loss(s_j, b["y"])
                    else:
                        loss = (F.binary_cross_entropy_with_logits(
                                    s, b["y"].float())
                                + F.binary_cross_entropy_with_logits(
                                    s_i, b["y"].float())
                                + F.binary_cross_entropy_with_logits(
                                    s_j, b["y"].float()))
                        # intra-class compactness of the causal representation
                        comp = 0.0
                        for c in (0.0, 1.0):
                            sel = b["y"] == c
                            if int(sel.sum()) > 1:
                                zc_c = zc[sel]
                                comp = comp + float(sel.sum()) * \
                                    (zc_c - zc_c.mean(0, keepdim=True)
                                     ).pow(2).sum(-1).mean()
                        loss = loss + 0.01 * comp / max(1.0, float(b["y"].numel()))
                    # target sparsity on the causal mask (CIGA uses a fixed
                    # top-k ratio; a KL towards rho does the same softly)
                    m = model.mask(b)
                    rho = 0.7
                    loss = loss + 0.05 * (m.mean() - rho).pow(2)
                elif model.method == "eerm":
                    # EERM (Wu et al. ICLR'22): K virtual environments from
                    # input perturbations, then extrapolate (variance penalty)
                    ls = []
                    for eps in (0.10, 0.30, 0.50):
                        bp = dict(b)
                        bp["x"] = b["x"] + eps * torch.randn_like(b["x"])
                        keep = torch.rand(b["edge_index"].shape[1]
                                          ) > 0.5 * eps
                        bp["edge_index"] = b["edge_index"][:, keep]
                        sk = model.score(bp)
                        ls.append(F.mse_loss(sk, b["y"])
                                  if cfg["task"] == "reg" else
                                  F.binary_cross_entropy_with_logits(
                                      sk, b["y"].float()))
                    L = torch.stack(ls)
                    loss = L.mean() + 1.0 * L.var()
                elif model.method == "gsat":
                    # GSAT (Miao et al. 2023): informational bottleneck --
                    # KL(q(a|G) || Bern(rho)) with rho = target sparsity,
                    # plus the mask entropy term
                    m = model.mask(b)
                    rho = 0.3
                    pg = torch.zeros(b["num_graphs"])
                    pg.index_add_(0, b["batch"], m)
                    pg = pg / torch.bincount(b["batch"],
                                             minlength=b["num_graphs"]
                                             ).float()
                    kl = pg * (torch.log(pg.clamp(min=1e-6)) -
                               torch.log(torch.tensor(rho))) + \
                        (1 - pg) * (torch.log((1 - pg).clamp(min=1e-6)) -
                                    torch.log(torch.tensor(1 - rho)))
                    ent = -(m * torch.log(m.clamp(min=1e-6)) +
                            (1 - m) * torch.log((1 - m).clamp(min=1e-6)))
                    loss = loss + 0.05 * kl.mean() + 0.01 * ent.mean()
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if ep % 10 == 0:
                print(f"    ep{ep} loss {float(loss):.4f}", flush=True)
        if not torch.isfinite(model.theta).all():
            print("  WARNING: theta diverged; aborting seed", flush=True)
            continue
        model.eval()
        print(f"  trained; src theta norms "
              f"{[round(float(model.theta[k].norm()), 2) for k in range(K)]}",
              flush=True)

        # ID eval from *_id_test; OOD eval from a disjoint slice of the full
        # shift_test pool (support is drawn from the pool's head)
        def load_norm(name, cap):
            gs = load_split(cfg["root"], name, cap, seed, cfg["task"])
            if cfg["task"] == "reg":
                for g in gs:
                    g["label"] = (g["label"] - mu) / sd
            return gs

        id_t = _assign(load_norm(f"{args.shift}_id_test", 2500), centers)
        pool = _assign(load_norm(f"{args.shift}_test", 0), centers)
        rng = np.random.RandomState(100 + seed)
        pool_idx = list(rng.permutation(len(pool)))
        MAX_SUP = max(int(x) for x in args.supports.split(","))
        b_id = collate(id_t, cfg["task"])
        b_ood = collate([pool[j] for j in pool_idx[MAX_SUP:MAX_SUP + 2500]],
                        cfg["task"])
        y_ood = b_ood["y"].numpy()

        for sup_n in [int(x) for x in args.supports.split(",")]:
            support = [pool[j] for j in pool_idx[:sup_n]]
            b_sup = collate(support, cfg["task"])
            y_sup = b_sup["y"].numpy()
            for tag, bt, yt in [("ID", b_id, b_id["y"].numpy()),
                                ("OOD", b_ood, y_ood)]:
                if args.method in ("gate", "ciga_gate"):
                    r = gate_eval(model, b_sup, y_sup, bt, yt,
                                  task=cfg["task"], seed=seed)
                    print(f"  n={sup_n:4d} {tag} off {r['auc_off']:.4f} "
                          f"heur {r['auc_heur']:.4f} seg {r['auc_seg']:.4f} "
                          f"full {r['auc_full']:.4f} "
                          f"accept {r['accept_seg']}", flush=True)
                else:
                    with torch.no_grad():
                        s_b = model.score(bt).numpy()
                    v = (float(np.abs(s_b - yt).mean())
                         if cfg["task"] == "reg" else auc(s_b, yt))
                    r = dict(auc_off=v)
                    print(f"  n={sup_n:4d} {tag} {args.method} "
                          f"{r['auc_off']:.4f}", flush=True)
                r.update(seed=seed, n=sup_n, split=tag, method=args.method)
                records.append(r)

    sfx = "" if args.strata == "graph" else f"_{args.strata}"
    out = args.out or (f"results/good_gate_{args.dataset}_{args.shift}{sfx}.json"
                       if args.method == "gate" else
                       f"results/goodbl_{args.method}_{args.dataset}"
                       f"_{args.shift}{sfx}.json")
    json.dump(records, open(out, "w"), indent=1)
    print("saved", out, flush=True)


if __name__ == "__main__":
    main()
