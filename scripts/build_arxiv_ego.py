"""N1-v4 (v13-20): POSITIVE real non-molecular cell -- ogbn-arxiv ego-graph
classification with a TIME domain shift.

Why this candidate after IMDB/PROTEINS/Cora failed: degree/size splits shift
GRAPH SIZE (tiny -> hub), which kills any frozen encoder trained on small
graphs regardless of mechanism.  A temporal split keeps the size distribution
fixed -- the covariate shift is purely temporal, and the label mechanism
(paper's subject area <-> citation-neighbourhood topical composition) is
plausibly stable across 1990-2020.

Data: ogbn-arxiv (169,343 papers, 40 subject areas, 128-dim GVAE features).
Instance = 1-hop ego graph (undirected) of a paper, capped at 60 nodes (BFS).
Graph label = subject area; binary task = the two largest classes.
Vocabulary = clusters over the 128-dim features (`node` vocab).
Domain split (GOOD-Arxiv time convention): source = year <= median of the
selected centers, target = year >= p75.

Usage: python scripts/build_arxiv_ego.py   (needs data/ogb_zip/arxiv.zip)
"""
import os
import zipfile
from collections import deque

import numpy as np
import torch

ZIP = "data/ogb_zip/arxiv.zip"
BASE = "data/ogb_arxiv"
ROOT = "results/good/ARXIVE/time/processed"
MAX_NODES = 60


def load_dataset():
    import pandas as pd
    raw = os.path.join(BASE, "arxiv", "raw")
    if not os.path.exists(os.path.join(raw, "node-feat.csv.gz")):
        os.makedirs(BASE, exist_ok=True)
        with zipfile.ZipFile(ZIP) as z:
            z.extractall(BASE)
    x = pd.read_csv(os.path.join(raw, "node-feat.csv.gz"), header=None,
                    dtype=np.float32).values
    y = pd.read_csv(os.path.join(raw, "node-label.csv.gz"), header=None,
                    dtype=np.int64).values
    yr = pd.read_csv(os.path.join(raw, "node_year.csv.gz"), header=None,
                     dtype=np.int64).values
    ei = pd.read_csv(os.path.join(raw, "edge.csv.gz"), header=None,
                     dtype=np.int64).values.T
    from torch_geometric.data import Data
    return (Data(x=torch.from_numpy(x), edge_index=torch.from_numpy(ei),
                 y=torch.from_numpy(y), node_year=torch.from_numpy(yr)), 40)


def main():
    data, n_cls = load_dataset()
    x = data.x.numpy().astype(np.float32)
    yi = data.y.numpy().ravel()
    year = data.node_year.numpy().ravel()
    ei = data.edge_index.numpy()
    n = x.shape[0]
    # undirected adjacency
    adj = {i: [] for i in range(n)}
    for a, b in ei.T:
        adj[a].append(b)
        adj[b].append(a)
    deg = np.array([len(adj[i]) for i in range(n)])
    print(f"arxiv: {n} nodes, deg med={np.median(deg):.0f} "
          f"p75={np.percentile(deg, 75):.0f}")

    u, c = np.unique(yi, return_counts=True)
    order = np.argsort(-c)
    ca, cb = int(u[order[0]]), int(u[order[1]])
    print(f"class A={ca} ({c[order[0]]}), class B={cb} ({c[order[1]]})")
    ymap = {ca: 1, cb: 0}
    centers = [i for i in range(n) if yi[i] in ymap]
    yc = np.array([deg[i] for i in centers])
    print(f"centers {len(centers)}, deg med={np.median(yc):.0f} "
          f"max={yc.max()}")

    graphs = []
    skipped = 0
    for ctr in centers:
        seen = {ctr}
        dq = deque([ctr])
        while dq and len(seen) < MAX_NODES:
            v = dq.popleft()
            for w in adj[v]:
                if w not in seen and len(seen) < MAX_NODES:
                    seen.add(w)
                    dq.append(w)
        nodes = sorted(seen)
        if len(nodes) < 4:
            skipped += 1
            continue
        remap = {v: k for k, v in enumerate(nodes)}
        eis = set()
        for v in nodes:
            for w in adj[v]:
                if w in remap and remap[v] != remap[w]:
                    eis.add((min(remap[v], remap[w]),
                             max(remap[v], remap[w])))
        graphs.append((x[nodes],
                       np.array(sorted(eis), dtype=np.int64).T
                       if eis else np.zeros((2, 0), dtype=np.int64),
                       ymap[yi[ctr]], len(nodes), int(year[ctr])))
    print(f"ego graphs: {len(graphs)} (skipped {skipped} trivial)")

    ys = np.array([g[4] for g in graphs])
    med, p75 = np.median(ys), np.percentile(ys, 75)
    print(f"year med={med:.0f} p75={p75:.0f}")

    def pack(items, env):
        xs = torch.from_numpy(np.concatenate([it[0] for it in items]))
        cat = [torch.from_numpy(it[1].copy()) for it in items]
        ei2 = torch.cat(cat, 1) if cat else torch.zeros((2, 0), torch.long)
        y = torch.tensor([[it[2]] for it in items], dtype=torch.long)
        env_id = torch.tensor([env] * len(items), dtype=torch.long)
        smiles = [""] * len(items)
        sx, se = [0], [0]
        for it in items:
            sx.append(sx[-1] + it[0].shape[0])
            se.append(se[-1] + it[1].shape[1])
        from torch_geometric.data import Data
        return (Data(x=xs, edge_index=ei2, y=y, env_id=env_id, smiles=smiles),
                {"x": torch.tensor(sx), "edge_index": torch.tensor(se)})

    os.makedirs(ROOT, exist_ok=True)
    rng = np.random.RandomState(0)
    src_pool = [g for g in graphs if g[4] <= med]
    tgt_pool = [g for g in graphs if g[4] >= p75]
    idx = rng.permutation(len(src_pool))
    n_tr = int(0.8 * len(src_pool))
    tr = [src_pool[i] for i in idx[:n_tr]]
    va = [src_pool[i] for i in idx[n_tr:]]
    ps = np.mean([g[2] for g in src_pool])
    pt = np.mean([g[2] for g in tgt_pool])
    print(f"[time] src {len(tr)}+{len(va)} pos={ps:.3f} | "
          f"target {len(tgt_pool)} pos={pt:.3f}")
    for name, items, env in (("no_shift_train", tr, 0),
                             ("no_shift_val", va, 0),
                             ("time_test", tgt_pool, 1)):
        data2, slices = pack(items, env)
        torch.save((data2, slices), f"{ROOT}/{name}.pt")
        print("  wrote", name, len(items), "graphs")


if __name__ == "__main__":
    main()
