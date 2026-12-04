"""Train SMS-CT on GSC-Motif and run the sparse-transfer sweep.

Usage
-----
    python scripts/run_gsc.py --seed 0 --oracle-mask 0
    python scripts/run_gsc.py --seeds 0,1,2 --out results/gsc_sweep.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, asdict

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ctgnn.data.gsc import (NUM_ATTR, NUM_FEAT, SHIFTED_ATTRS,
                            collate_multi, make_benchmark)
from ctgnn.sms import (SMSNet, collect_target, evaluate, evaluate_with,
                       finetune_all, transfer)


@dataclass
class Cfg:
    encoder: str = "gin"
    hidden: int = 64
    layers: int = 3
    dropout: float = 0.15
    n_train_env: int = 3
    epochs: int = 60
    batch_size: int = 8
    lr: float = 1e-3
    weight_decay: float = 5e-4
    mask_temp: float = 0.5
    mask_l1: float = 0.02
    ciga_lambda: float = 0.5
    oracle_mask: bool = False
    readout_dim: int = 64
    per_attr_mask: bool = False
    l1_warmup: int = 0
    plain: bool = False
    device: str = "cpu"


def set_seed(s):
    import random
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def load(cfg, n_train=300, n_test=300, seed=0):
    os.makedirs("results/cache", exist_ok=True)
    p = f"results/cache/gsc6_s{seed}_n{n_train}.pt"
    if os.path.exists(p):
        return torch.load(p, weights_only=False)
    d = make_benchmark(n_train=n_train, n_test=n_test, seed=seed)
    torch.save(d, p)
    return d


def env_batches(train, cfg, rng):
    by = {e: [g for g in train if g["env"] == e] for e in range(cfg.n_train_env)}
    for e in by:
        rng.shuffle(by[e])
    ptr = {e: 0 for e in by}
    while True:
        chunk = []
        for e in by:
            pool = by[e]
            if ptr[e] + cfg.batch_size > len(pool):
                rng.shuffle(pool)
                ptr[e] = 0
            chunk.extend(pool[ptr[e]:ptr[e] + cfg.batch_size])
            ptr[e] += cfg.batch_size
        yield collate_multi(chunk)


def train(cfg, data, seed, model=None):
    set_seed(seed)
    if model is None:
        model = SMSNet(cfg, NUM_FEAT)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr,
                            weight_decay=cfg.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, cfg.epochs)
    rng = __import__("random").Random(seed)
    gen = env_batches(data["train"], cfg, rng)
    steps = max(1, len(data["train"]) // (cfg.batch_size * cfg.n_train_env))
    for ep in range(cfg.epochs):
        model.train()
        tot = 0.0
        # L1 warmup: keep the mask open early so the readout gets task
        # gradient (anti-deadlock), then tighten sparsity
        l1_scale = min(1.0, (ep + 1) / max(cfg.l1_warmup, 1)) \
            if cfg.l1_warmup > 0 else 1.0
        for _ in range(steps):
            b = next(gen)
            opt.zero_grad()
            loss, _ = model.loss(b, l1_scale=l1_scale)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            tot += float(loss.detach())
        sched.step()
        if (ep + 1) % 20 == 0:
            print(f"  ep{ep+1:3d} loss {tot/steps:.4f}", flush=True)
    model.eval()
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=300)
    ap.add_argument("--oracle-mask", type=int, default=0)
    ap.add_argument("--readout-dim", type=int, default=64)
    ap.add_argument("--n-bic", type=float, default=0.0,
                    help="weight of the m*log(n) BIC term in the gate "
                         "threshold; 0 = pure level-alpha LR test")
    ap.add_argument("--plain", type=int, default=0,
                    help="1 = ERM baseline (no mask, no invariance)")
    ap.add_argument("--per-attr-mask", type=int, default=0,
                    help="1 = per-attribute selection heads (K masks)")
    ap.add_argument("--l1-warmup", type=int, default=0,
                    help="epochs to ramp the mask-L1 weight from 0 to 1")
    ap.add_argument("--supports", default="0,2,4,8,16,32,64,128,256")
    ap.add_argument("--out", default="results/gsc_sweep.json")
    args = ap.parse_args()

    cfg = Cfg(epochs=args.epochs, oracle_mask=bool(args.oracle_mask),
              readout_dim=args.readout_dim, plain=bool(args.plain),
              per_attr_mask=bool(args.per_attr_mask),
              l1_warmup=args.l1_warmup)
    method = "ERM" if cfg.plain else "SMS-CT"
    supports = [int(x) for x in args.supports.split(",")]
    records = []

    for seed in [int(s) for s in args.seeds.split(",")]:
        print(f"[seed {seed}] training ({'oracle mask' if cfg.oracle_mask else 'learned mask'})",
              flush=True)
        data = load(cfg, args.n_train, args.n_test, seed)
        model = train(cfg, data, seed)

        base = {sp: evaluate(model, data[sp]) for sp in
                ["ID", "E1", "E2", "E3", "E4", "E5", "E6"]}
        print("  ID %.3f E1 %.3f E2 %.3f E3 %.3f E4 %.3f E5 %.3f E6 %.3f subF1 %.3f"
              % (base["ID"]["acc"], base["E1"]["acc"], base["E2"]["acc"],
                 base["E3"]["acc"], base["E4"]["acc"], base["E5"]["acc"],
                 base["E6"]["acc"], base["ID"]["sub_f1"]), flush=True)

        pool = data["E6_pool"]
        for n in supports:
            support = pool[:n] if n > 0 else []
            row = dict(seed=seed, n=n, oracle_mask=cfg.oracle_mask,
                       method=method, rd=cfg.readout_dim,
                       base_e6=base["E6"]["acc"],
                       base_e6_shifted=float(np.mean(
                           [base["E6"]["per_attr"][k] for k in SHIFTED_ATTRS])))
            if n > 0:
                for mode in ["none", "all", "scalar", "sparse", "oracle"]:
                    tr = transfer(model, support, mode=mode,
                                  n_bic=args.n_bic)
                    if cfg.readout_dim == 2:
                        ev = evaluate_with(model, data["E6"], scale=tr["scale"],
                                           bias=tr["bias"])
                    else:
                        ev = evaluate_with(model, data["E6"], theta=tr["theta"])
                    ev["refit"] = tr["refit"]
                    ev["gain"] = tr["gain"]
                    row[mode] = ev
                ft = finetune_all(model, support)
                row["full_ft"] = evaluate(ft, data["E6"])
            records.append(row)

        for name, m in base.items():
            records.append(dict(seed=seed, split=name, method=method,
                                rd=cfg.readout_dim,
                                oracle_mask=cfg.oracle_mask,
                                per_attr_mask=cfg.per_attr_mask, **m))

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    json.dump(records, open(args.out, "w"), indent=1)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
