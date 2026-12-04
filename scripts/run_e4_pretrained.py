"""E4 (v13-18 plan): encoder-family dependence test.

Label-free GraphMAE-core pretraining on the SOURCE domain (masked feature
reconstruction, no labels), frozen, then the same probes as E1:
  psiFree / fuseFree / crtFree (source-trained linear heads, zero target
  labels) vs a fine-tuned ERM at matched budget.

Answers: does the CRT fusion advantage depend on the specific ctgnn
encoder family, or does it persist on a self-supervised pretrained
encoder?
"""
from __future__ import annotations

import copy
import json
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "scripts")
sys.path.insert(0, ".")
from ctgnn.data.batch import readout  # noqa: E402
import run_good_gate as rg  # noqa: E402
from run_good_gate import (load_split, assign_strata, kmeans_centers,  # noqa: E402
                           DS, collate, auc)
from analyze_subgraph_rel import (build_presence, select_pairs,  # noqa: E402
                                  rel_feats, std_block)
from analyze_brics import fit_logistic, pred, auc_of  # noqa: E402
from run_sota_crt import pooled_psi  # noqa: E402
from run_e1_sufficiency import eval_snapshot  # noqa: E402

CELLS = [
    ("BBBP", "scaffold", 256),
    ("BACE", "scaffold", 128),
    ("HIV", "concept", 128),
    ("HIV", "covariate", 128),
    ("CHEMBL", "scaffold", 128),
    ("CHEMBLM", "scaffold", 128),
    ("DRUGOOD", "scaffold", 512),
]
SEEDS = [0, 1, 2]
PRE_EPOCHS = 80
BATCH = 128
MAX_OOD = 2500


def graphmae_pretrain(src, in_dim, epochs, seed, mask_rate=0.3, hidden=64,
                      layers=3):
    """GraphMAE-core: mask node features, reconstruct with a 2-layer decoder,
    scaled cosine error (SCE) loss. No labels used."""
    from ctgnn.nn import make_encoder
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = make_encoder("gin", in_dim, hidden, layers, 0.15)
    dec = nn.Sequential(nn.Linear(enc.out_dim, hidden), nn.ReLU(),
                        nn.Linear(hidden, in_dim))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(dec.parameters()),
                            lr=1e-3, weight_decay=1e-5)
    n = len(src)
    rng = np.random.RandomState(seed)
    for ep in range(epochs):
        enc.train()
        perm = rng.permutation(n)
        for i in range(0, n, BATCH):
            gs = [src[j] for j in perm[i:i + BATCH]]
            b = collate(gs)
            x0 = b["x"]
            mask = (torch.rand_like(x0[:, :1]).expand(-1, x0.shape[1])
                    < mask_rate)
            x_masked = x0.clone()
            x_masked[mask] = 0.0
            h = enc(x_masked, b["edge_index"], b["batch"])
            rec = dec(h)
            # SCE on masked positions
            err = 1.0 - F.cosine_similarity(rec, x0, dim=-1).clamp(min=0)
            loss = (err * mask[:, 0].float()).sum() / mask.sum().clamp(min=1)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(list(enc.parameters())
                                           + list(dec.parameters()), 5.0)
            opt.step()
        if ep % 20 == 0:
            print(f"      mae ep{ep} loss {float(loss):.4f}", flush=True)
    enc.eval()
    return enc


def contrastive_pretrain(src, in_dim, epochs, seed, hidden=64, layers=3,
                         temp=0.2):
    """SimGRACE-lite (W3, second encoder family): two augmented views
    (feature masking + edge dropout at different rates), NT-Xent loss.
    No labels used.  Different SSL objective AND augmentation family from
    the GraphMAE-core reconstruction encoder."""
    from ctgnn.nn import make_encoder
    torch.manual_seed(seed)
    np.random.seed(seed)
    enc = make_encoder("gin", in_dim, hidden, layers, 0.15)
    proj = nn.Sequential(nn.Linear(enc.out_dim, hidden), nn.ReLU(),
                         nn.Linear(hidden, hidden))
    opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()),
                            lr=1e-3, weight_decay=1e-5)
    n = len(src)
    rng = np.random.RandomState(seed)

    def view(x0, ei0, batch, mask_rate, drop):
        xm = x0.clone()
        m = torch.rand_like(x0[:, :1]).expand(-1, x0.shape[1]) < mask_rate
        xm[m] = 0.0
        ei = ei0
        if drop > 0 and ei0.shape[1] > 0:
            keep = torch.rand(ei0.shape[1]) >= drop
            ei = ei0[:, keep]
        return proj(enc(xm, ei, batch))

    for ep in range(epochs):
        enc.train()
        perm = rng.permutation(n)
        for i in range(0, n, BATCH):
            b = collate([src[j] for j in perm[i:i + BATCH]])
            z1 = F.normalize(view(b["x"], b["edge_index"], b["batch"],
                                  0.30, 0.10), dim=-1)
            z2 = F.normalize(view(b["x"], b["edge_index"], b["batch"],
                                  0.10, 0.20), dim=-1)
            logits = z1 @ z2.T / temp
            labels = torch.arange(z1.shape[0])
            loss = (F.cross_entropy(logits, labels)
                    + F.cross_entropy(logits.T, labels)) / 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(enc.parameters()) + list(proj.parameters()), 5.0)
            opt.step()
        if ep % 20 == 0:
            print(f"      ctr ep{ep} loss {float(loss):.4f}", flush=True)
    enc.eval()
    return enc


class EncHead(nn.Module):
    """ERM-style classifier on top of a (frozen or fine-tuned) encoder."""

    def __init__(self, enc, d, ft=True):
        super().__init__()
        self.enc = enc
        self.head = nn.Linear(d, 1)
        for p in self.enc.parameters():
            p.requires_grad_(ft)

    def score(self, b):
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        z = readout(h, b["batch"], b["num_graphs"], normalize=True)
        return self.head(z).squeeze(-1)

    @torch.no_grad()
    def pooled(self, b):
        from ctgnn.data.batch import readout
        h = self.enc(b["x"], b["edge_index"], b["batch"])
        return readout(h, b["batch"], b["num_graphs"], normalize=True)


def finetune_erm(enc_or_model, tr, yt_tr, seed, epochs=40, ft=True):
    torch.manual_seed(seed)
    if hasattr(enc_or_model, "enc"):          # already an EncHead
        model = enc_or_model
        for p in model.enc.parameters():
            p.requires_grad_(ft)
    else:                                     # bare encoder
        model = EncHead(enc_or_model, enc_or_model.out_dim, ft=ft)
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad],
                           lr=1e-3, weight_decay=1e-5)
    n = len(tr)
    for ep in range(epochs):
        model.train()
        perm = torch.randperm(n)
        for i in range(0, n, BATCH):
            b = collate([tr[j] for j in perm[i:i + BATCH]])
            s = model.score(b)
            loss = F.binary_cross_entropy_with_logits(s, b["y"].float())
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
    model.eval()
    return model


@torch.no_grad()
def enc_auc(model, gs, yt, bs=128):
    sc = []
    for i in range(0, len(gs), bs):
        b = collate(gs[i:i + bs])
        sc.append(model.score(b).numpy())
    return auc(np.concatenate(sc), yt)


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--cells", default=",".join(
        f"{d}:{s}" for d, s, _ in CELLS))
    ap.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    ap.add_argument("--pre-epochs", type=int, default=PRE_EPOCHS)
    ap.add_argument("--enc", default="graphmae",
                    choices=["graphmae", "contrastive"],
                    help="pretraining objective (W3: second encoder family)")
    ap.add_argument("--ft-epochs", type=int, default=40)
    ap.add_argument("--out", default="results/e4_pretrained.json")
    args = ap.parse_args()

    t0 = time.time()
    records = []
    cell_max_sup = {f"{d}:{s}": m for d, s, m in CELLS}
    for dspec in args.cells.split(","):
        ds, shift = dspec.split(":")
        cfg = DS[ds]
        max_sup = cell_max_sup[dspec]
        cap = min(cfg["train_cap"] or 6000, 6000)
        for seed in [int(x) for x in args.seeds.split(",")]:
            torch.manual_seed(seed)
            np.random.seed(seed)
            src = load_split(cfg["root"], "no_shift_train", cap, seed,
                             cfg["task"])
            pool = load_split(cfg["root"], f"{shift}_test", 0, seed,
                              cfg["task"])
            stats = np.stack([g["stats"] for g in src])
            centers = kmeans_centers(stats, seed=seed)
            src = assign_strata(src, centers)
            ys = (np.array([int(g["label"]) for g in src]) > 0).astype(int)
            rng = np.random.RandomState(100 + seed)
            pidx = rng.permutation(len(pool))
            ood = [pool[j] for j in pidx[max_sup:max_sup + MAX_OOD]]
            ood = assign_strata(ood, centers)
            yt = (np.array([int(g["label"]) for g in ood]) > 0).astype(int)

            Ps_raw, Pt_raw, _ = build_presence("fg", src, ood)
            pairs = select_pairs(Ps_raw, Pt_raw)
            Ms, Mt = std_block(Ps_raw, Pt_raw)
            Rs, Rt = std_block(rel_feats(Ps_raw, pairs),
                               rel_feats(Pt_raw, pairs))
            Cs, Ct = np.hstack([Ms, Rs]), np.hstack([Mt, Rt])

            # 1) label-free pretraining (GraphMAE-core | SimGRACE-lite)
            if args.enc == "contrastive":
                enc = contrastive_pretrain(src, src[0]["x"].shape[1],
                                           args.pre_epochs, seed)
            else:
                enc = graphmae_pretrain(src, src[0]["x"].shape[1],
                                        args.pre_epochs, seed)
            psi_s, _ = pooled_psi(EncHead(enc, enc.out_dim, ft=False), src)
            psi_t, _ = pooled_psi(EncHead(enc, enc.out_dim, ft=False), ood)
            mu, sd = psi_s.mean(0), np.where(psi_s.std(0) < 1e-8, 1,
                                             psi_s.std(0))
            mu_c, sd_c = Cs.mean(0), np.where(Cs.std(0) < 1e-8, 1,
                                              Cs.std(0))

            def probe(Xs, Xt):
                b = fit_logistic(Xs, ys, l2=1.0)
                return float(auc_of(pred(b, Xt), yt))

            r = dict(cell=dspec, seed=seed, n_ood=len(ood),
                     psiFree=probe((psi_s - mu) / sd, (psi_t - mu) / sd),
                     fuseFree=probe(np.hstack([(psi_s - mu) / sd,
                                               (Cs - mu_c) / sd_c]),
                                    np.hstack([(psi_t - mu) / sd,
                                               (Ct - mu_c) / sd_c])),
                     crtFree=probe((Cs - mu_c) / sd_c, (Ct - mu_c) / sd_c))

            # 2) fine-tuned ERM on the pretrained encoder (matched budget;
            #    the frozen-encoder+linear-head reference IS psiFree above
            #    (l2-regularized), an unregularized torch head overfits the
            #    source and anti-transfers -- verified in diagnostics)
            m_ft = finetune_erm(copy.deepcopy(enc), src, ys, seed,
                                epochs=args.ft_epochs, ft=True)
            r["ermFT"] = enc_auc(m_ft, ood, yt)

            records.append(r)
            print(f"[{dspec} s{seed}] " + " ".join(
                f"{k}={v:.4f}" for k, v in r.items()
                if k in ("ermFT", "psiFree", "fuseFree",
                         "crtFree")), flush=True)
            json.dump(records, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
