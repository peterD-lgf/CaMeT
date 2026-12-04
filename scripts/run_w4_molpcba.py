"""W4 (v13-19): task-diversity check on ogbg-molpcba (128-task multi-label,
official metric = mean Average Precision over tasks with test support).

Arms (budget-matched, same protocol as run_sota_crt):
  erm       ERM GNN, masked BCE, multi-label head
  psiFree   frozen ERM pooled representation + per-task l2 probe
  crtFree   CRT co-occurrence features + per-task l2 probe (zero-label)
  fuseFree  psi (+) CRT features + per-task l2 probe

Source: capped official train split; target: official scaffold test split.
"""

import sys
import json
import time

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
import run_good_gate as rg
from run_good_gate import StrataNet, collate
from analyze_subgraph_rel import (build_presence, select_pairs, rel_feats,
                                  std_block)
from run_sota_crt import BATCH, pooled_psi
from analyze_brics import auc_of

from sklearn.metrics import average_precision_score

SEEDS = [0, 1, 2]
EPOCHS = 60
SRC_CAP = 20000      # the whole (subsampled) official train split
TGT_CAP = 8000       # the whole (subsampled) official test split


def load_multi(root, name):
    """Load a multi-label bundle produced by build_ogbg (multi mode)."""
    b, slices = torch.load(f"{root}/{name}.pt", weights_only=False)
    n = len(slices["x"]) - 1
    out = []
    for i in range(n):
        x = b.x[slices["x"][i]:slices["x"][i + 1]].float()
        ei = b.edge_index[:, slices["edge_index"][i]:slices["edge_index"][i + 1]].long()
        y = b.y[slices["y"][i]:slices["y"][i + 1]].float().squeeze(0)
        out.append(dict(x=x, edge_index=ei, y=y, smiles=b.smiles[i],
                        label=0, q=np.zeros(4, dtype=np.float32), env=0,
                        stats=np.zeros(3, dtype=np.float32)))
    return out


def mean_ap(score, y, return_aps=False):
    """score/y: (n, T) arrays; AP per task with both classes in test.
    return_aps -> (mean, ap_vec, task_ids): ap_vec is a length-T vector with
    NaN at skipped tasks, task_ids the indices with finite AP -- task-aligned
    across arms by construction (v13-19 N3 fix: list-append alignment broke
    when arms skipped different task sets)."""
    ap_vec = np.full(y.shape[1], np.nan)
    skipped = []
    for t in range(y.shape[1]):
        col = y[:, t]
        m = np.isfinite(col)
        if m.sum() < 10 or len(np.unique(col[m])) < 2:
            continue
        try:
            ap_vec[t] = average_precision_score(col[m], score[m, t])
        except Exception as e:
            skipped.append((t, repr(e)))
    if return_aps:
        ids = np.where(np.isfinite(ap_vec))[0]
        return float(np.nanmean(ap_vec)) if len(ids) else float("nan"),             ap_vec, ids, skipped
    return float(np.nanmean(ap_vec)) if np.isfinite(ap_vec).any()         else float("nan")


def train_erm_multi(tr, in_dim, n_tasks, epochs, seed):
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = StrataNet(in_dim=in_dim, method="eerm")
    model.head = torch.nn.Linear(model.enc.out_dim, n_tasks)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-5)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            gs = [tr[j] for j in perm[i:i + BATCH]]
            b = collate(gs)
            h = model.enc(b["x"], b["edge_index"], b["batch"])
            z = torch.zeros(b["num_graphs"], h.shape[-1])
            z.index_add_(0, b["batch"], h)
            z = z / torch.bincount(b["batch"], minlength=b["num_graphs"]
                                   ).unsqueeze(-1).float()
            logits = model.head(z)
            y = torch.stack([g["y"] for g in gs])
            m = torch.isfinite(y)
            loss = F.binary_cross_entropy_with_logits(
                logits[m], y[m].float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        if ep % 20 == 0:
            print(f"      erm ep{ep} loss {float(loss):.4f}", flush=True)
    model.eval()
    return model


@torch.no_grad()
def psi_matrix(model, gs, bs=64):
    zs = []
    for i in range(0, len(gs), bs):
        sub = gs[i:i + bs]
        b = collate(sub)
        h = model.enc(b["x"], b["edge_index"], b["batch"])
        z = torch.zeros(b["num_graphs"], h.shape[-1])
        z.index_add_(0, b["batch"], h)
        z = (z / torch.bincount(b["batch"], minlength=b["num_graphs"])
             .unsqueeze(-1).float()).numpy()
        zs.append(z)
    return np.concatenate(zs)


@torch.no_grad()
def erm_scores(model, gs, n_tasks, bs=64):
    ss = []
    for i in range(0, len(gs), bs):
        sub = gs[i:i + bs]
        b = collate(sub)
        h = model.enc(b["x"], b["edge_index"], b["batch"])
        z = torch.zeros(b["num_graphs"], h.shape[-1])
        z.index_add_(0, b["batch"], h)
        z = z / torch.bincount(b["batch"], minlength=b["num_graphs"]
                               ).unsqueeze(-1).float()
        ss.append(model.head(z).numpy())
    return np.concatenate(ss)


def probe_multitask(Xs, Ys, Xt):
    """Per-task class-balanced logistic regression on source, applied to
    target.  Returns (n_tgt, T) score matrix; tasks without enough positive
    examples in the source get NaN.  liblinear is used because 128 tasks x
    20k graphs makes the IRLS used elsewhere needlessly slow."""
    from sklearn.linear_model import LogisticRegression
    T = Ys.shape[1]
    S = np.full((len(Xt), T), np.nan)
    for t in range(T):
        col = Ys[:, t]
        m = np.isfinite(col)          # missing labels must be excluded
        y = col[m].astype(int)
        pos = (y == 1).sum()
        if pos < 20 or pos > len(y) - 20:
            continue
        clf = LogisticRegression(C=1.0, class_weight="balanced",
                                 solver="liblinear", max_iter=200)
        clf.fit(Xs[m], y)
        S[:, t] = clf.decision_function(Xt)
    return S


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--epochs", type=int, default=EPOCHS)
    ap.add_argument("--out", default="results/w4_molpcba.json")
    args = ap.parse_args()

    root = "results/good/OGBPCBA/scaffold/processed"
    t0 = time.time()
    records = []
    for seed in [int(x) for x in args.seeds.split(",")]:
        torch.manual_seed(seed)
        np.random.seed(seed)
        src = load_multi(root, "no_shift_train")[:SRC_CAP]
        tgt = load_multi(root, "scaffold_test")[:TGT_CAP]
        n_tasks = src[0]["y"].shape[0]
        Ys = np.stack([g["y"].numpy() for g in src])
        Yt = np.stack([g["y"].numpy() for g in tgt])

        Ps_raw, Pt_raw, _ = build_presence("fg", src, tgt)
        pairs = select_pairs(Ps_raw, Pt_raw)
        Ms, Mt = std_block(Ps_raw, Pt_raw)
        Rs, Rt = std_block(rel_feats(Ps_raw, pairs),
                           rel_feats(Pt_raw, pairs))
        Cs, Ct = np.hstack([Ms, Rs]), np.hstack([Mt, Rt])
        mu_c = Cs.mean(0)
        sd_c = np.where(Cs.std(0) < 1e-8, 1, Cs.std(0))

        model = train_erm_multi(src, src[0]["x"].shape[1], n_tasks,
                                args.epochs, seed)
        a_erm, ap_vec, ap_ids, skipped = mean_ap(
            erm_scores(model, tgt, n_tasks), Yt, return_aps=True)
        if skipped:
            print(f"      [warn] AP skipped {len(skipped)} tasks: "
                  f"{skipped[:3]}", flush=True)

        psi_s = psi_matrix(model, src)
        psi_t = psi_matrix(model, tgt)
        mu = psi_s.mean(0)
        sd = np.where(psi_s.std(0) < 1e-8, 1, psi_s.std(0))

        s_psi = probe_multitask((psi_s - mu) / sd, Ys, (psi_t - mu) / sd)
        a_psi, v_psi, _, _ = mean_ap(s_psi, Yt, return_aps=True)
        s_crt = probe_multitask((Cs - mu_c) / sd_c, Ys, (Ct - mu_c) / sd_c)
        a_crt, v_crt, _, _ = mean_ap(s_crt, Yt, return_aps=True)
        s_fuse = probe_multitask(
            np.hstack([(psi_s - mu) / sd, (Cs - mu_c) / sd_c]), Ys,
            np.hstack([(psi_t - mu) / sd, (Ct - mu_c) / sd_c]))
        a_fuse, v_fuse, _, _ = mean_ap(s_fuse, Yt, return_aps=True)
        np.savez(
            f"results/w4_molpcba_ap_s{seed}.npz",
            erm=ap_vec, psi=v_psi, crt=v_crt, fuse=v_fuse, ids=ap_ids)

        rec = dict(cell="OGBPCBA:scaffold", seed=seed, erm=a_erm,
                   psiFree=a_psi, crtFree=a_crt, fuseFree=a_fuse,
                   n_tasks=int(n_tasks), n_src=len(src), n_tgt=len(tgt),
                   sec=round(time.time() - t0))
        records.append(rec)
        print(f"[OGBPCBA s{seed}] " + " ".join(
            f"{k}={v:.4f}" for k, v in rec.items()
            if k in ("erm", "psiFree", "crtFree", "fuseFree")), flush=True)
        json.dump(records, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
