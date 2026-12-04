# -*- coding: utf-8 -*-
"""P2: seeded re-runs behind Table 5 (audit) and Table S1 (vocabulary).

The published point values are single-seed (seed 0) runs of
run_w1_theory_link.part_a and run_w5_w6_vocab_cost.  This script repeats
both suites over seeds 0..4 with identical protocols and caps, so the
tables can report mean +- s.d. across subsample seeds.

--suite audit : B_m, B_r_lab (+floors), I_rel, auc_m, auc_mr, gain
--suite vocab : gain per (cell, vocab)

Outputs results/p2_seeded_{audit,vocab}.json (+ per-shard files).
"""
import argparse
import json
import sys
import time

sys.path.insert(0, "scripts")
import numpy as np
import run_good_gate as rg
import analyze_subgraph_rel as ar
import run_w1_theory_link as w1
import run_w5_w6_vocab_cost as w5


def audit_cell(cell, seed):
    root, tr_f, te_f, vocab = cell[1], cell[2], cell[3], cell[4]
    src = rg.load_split(root, tr_f, w1.SRC_CAP, seed, "cls")
    tgt = rg.load_split(root, te_f, w1.TGT_CAP, seed, "cls")
    Ps, Pt, names = ar.build_presence(vocab, src, tgt)
    ys = np.array([int(g["label"]) > 0 for g in src]).astype(int)
    yt = np.array([int(g["label"]) > 0 for g in tgt]).astype(int)
    pairs = ar.select_pairs(Ps, Pt)
    Rs, Rt = ar.rel_feats(Ps, pairs), ar.rel_feats(Pt, pairs)
    if len(pairs) < ar.KPAIR // 2:
        return None
    Ms = Ps
    Xs = np.hstack([Ms, Rs])
    Xt = np.hstack([Pt, Rt])
    Ms_z, Mt_z = w1.zblock(Ms, Pt)
    Xs_z, Xt_z = w1.zblock(Xs, Xt)
    auc_m = w1.frozen_auc(Ms_z, ys, Mt_z, yt)
    auc_mr = w1.frozen_auc(Xs_z, ys, Xt_z, yt)
    info = ar.cv_auc(Xs, ys, np.random.RandomState(1)) - \
        ar.cv_auc(Ms, ys, np.random.RandomState(1))
    B_m = w1.bm_estimate(Ps, Pt)
    Xs_all = np.hstack([Ps, Rs])
    Xt_all = np.hstack([Pt, Rt])
    B_r = w1.br_label_estimate(Xs_all, Xt_all, ys, yt)
    floor_m, _ = w1.noise_floors(Ps, Rs, ys)
    floor_r_lab = w1.br_label_floor(Xs_all, ys)
    return dict(cell=cell[0], seed=seed, B_m=B_m, B_r_lab=B_r,
                floor_m=floor_m, floor_r_lab=floor_r_lab,
                Bm_net=max(0.0, B_m - floor_m),
                Br_net=max(0.0, B_r - floor_r_lab),
                info=info, auc_m=auc_m, auc_mr=auc_mr,
                gain=auc_mr - auc_m)


def vocab_cell(cell, vocab, seed):
    root, tr_f, te_f = cell[1], cell[2], cell[3]
    src = rg.load_split(root, tr_f, w5.SRC_CAP, seed, "cls")
    tgt = rg.load_split(root, te_f, w5.TGT_CAP, seed, "cls")
    Ps, Pt, names = ar.build_presence(vocab, src, tgt)
    pairs = ar.select_pairs(Ps, Pt)
    Rs, Rt = ar.rel_feats(Ps, pairs), ar.rel_feats(Pt, pairs)
    ys = np.array([int(g["label"]) > 0 for g in src]).astype(int)
    yt = np.array([int(g["label"]) > 0 for g in tgt]).astype(int)
    Xs = np.hstack([Ps, Rs])
    Xt = np.hstack([Pt, Rt])
    Ms_z, Mt_z = w5.zblock(Ps, Pt)
    Xs_z, Xt_z = w5.zblock(Xs, Xt)
    auc_m = w5.frozen_auc(Ms_z, ys, Mt_z, yt)
    auc_mr = w5.frozen_auc(Xs_z, ys, Xt_z, yt)
    return dict(cell=cell[0], vocab=vocab, seed=seed,
                auc_m=auc_m, auc_mr=auc_mr, gain=auc_mr - auc_m)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--suite", choices=["audit", "vocab"], required=True)
    ap.add_argument("--cells", default="")
    ap.add_argument("--seeds", default="0,1,2,3,4")
    ap.add_argument("--out", required=True)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    cells = w1.CELLS if args.suite == "audit" else w5.CELLS
    if args.cells:
        keep = set(args.cells.split(","))
        cells = [c for c in cells if c[0] in keep]
    seeds = [int(x) for x in args.seeds.split(",")]

    records = []
    done = set()
    if args.resume:
        try:
            records = json.load(open(args.out))
            k = (lambda r: (r["cell"], r.get("vocab"), r["seed"]))
            done = {k(r) for r in records}
        except FileNotFoundError:
            pass

    for cell in cells:
        for seed in seeds:
            if args.suite == "audit":
                if (cell[0], None, seed) in done:
                    continue
                t0 = time.time()
                try:
                    r = audit_cell(cell, seed)
                except Exception as e:
                    print(f"{cell[0]} s{seed}: ERR {e}", flush=True)
                    r = None
                if r:
                    records.append(r)
                    json.dump(records, open(args.out, "w"), indent=1)
                print(f"[done] audit {cell[0]} s{seed} "
                      f"({time.time()-t0:.0f}s)"
                      + (f" gain {r['gain']:+.4f}" if r else ""),
                      flush=True)
            else:
                for vocab in w5.VOCS:
                    if (cell[0], vocab, seed) in done:
                        continue
                    t0 = time.time()
                    try:
                        r = vocab_cell(cell, vocab, seed)
                    except Exception as e:
                        print(f"{cell[0]} {vocab} s{seed}: ERR {e}",
                              flush=True)
                        r = dict(cell=cell[0], vocab=vocab, seed=seed,
                                 gain=float("nan"))
                    records.append(r)
                    json.dump(records, open(args.out, "w"), indent=1)
                    print(f"[done] vocab {cell[0]} {vocab} s{seed} "
                          f"gain {r['gain']:+.4f} ({time.time()-t0:.0f}s)",
                          flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
