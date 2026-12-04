"""N1-v3 (v13-20): POSITIVE real non-molecular cell -- Cora ego-graph
classification with a degree-domain shift (GOOD-Cora degree convention).

Real citation network (Planetoid Cora, 2708 papers, 7 topics).  Instance =
1-hop ego graph of a paper; graph label = the paper's topic.  Subgraph
vocabulary = clusters over the paper's bag-of-words features (1433-dim) +
local degree: topic words of cited neighbours.  The label mechanism
(topic <-> citation-neighbourhood composition) is plausibly stable across
the degree domain, unlike IMDB/PROTEINS where it was not.

Binary task: the two largest Cora classes (Neural Networks vs Prob. Methods
/ Genetic Algorithms depending on the label map).  Domain split:
  source : center-node degree <= median (peripheral papers)
  target : center-node degree >= p75  (hub papers)   -- REAL covariate shift

Ego graphs are capped at MAX_NODES (BFS from center) so hub graphs stay
materialisable.  Node features = original 1433-dim bag-of-words (GIN gets
a real feature space; `node` vocabulary clusters them).

Usage: python scripts/build_cora_ego.py
"""
import os
import pickle
from collections import deque

import numpy as np
import torch

RAW = "data/Planetoid/Cora/raw"
ROOT = "results/good/CORAE/degree/processed"
MAX_NODES = 60


def load_planetoid(name="cora"):
    def pkl(fn):
        with open(os.path.join(RAW, fn), "rb") as f:
            return pickle.load(f, encoding="latin1")

    x = pkl(f"ind.{name}.x")            # train-node features (sparse)
    tx = pkl(f"ind.{name}.tx")          # test-node features
    allx = pkl(f"ind.{name}.allx")      # train+val features (allx rows 0..1707)
    y = pkl(f"ind.{name}.y")
    ty = pkl(f"ind.{name}.ty")
    ally = pkl(f"ind.{name}.ally")
    graph = pkl(f"ind.{name}.graph")    # node -> neighbour list
    test_idx = np.loadtxt(os.path.join(RAW, f"ind.{name}.test.index"))

    n = len(graph)
    # Planetoid layout (Cora has no isolated-node quirk): features and
    # labels are allx/ally (train+val nodes, rows 0..len(allx)-1) stacked
    # with tx/ty (test nodes, rows len(allx)..n-1).
    feats = np.vstack([allx.toarray(), tx.toarray()])[:n]
    labels = np.vstack([ally, ty]).argmax(1)[:n]  # ally/ty are one-hot
    assert len(test_idx) + allx.shape[0] >= n
    return feats.astype(np.float32), labels.astype(int), graph, n


def main():
    feats, labels, graph, n = load_planetoid()
    deg = np.array([len(graph[i]) for i in range(n)])
    print(f"Cora: {n} nodes, deg med={np.median(deg):.0f} "
          f"p75={np.percentile(deg, 75):.0f} max={deg.max()}")

    # binary task: two largest classes
    u, c = np.unique(labels, return_counts=True)
    order = np.argsort(-c)
    ca, cb = int(u[order[0]]), int(u[order[1]])
    print(f"class A={ca} ({c[order[0]]}), class B={cb} ({c[order[1]]})")
    centers = [i for i in range(n) if labels[i] in (ca, cb)]
    ymap = {ca: 1, cb: 0}

    # adjacency (undirected) for BFS capping
    adj = {i: set(graph[i]) for i in range(n)}
    for i in range(n):
        for j in graph[i]:
            adj[j].add(i)

    graphs = []
    skipped = 0
    for ctr in centers:
        # BFS ego graph capped at MAX_NODES, center kept
        seen = {ctr}
        dq = deque([ctr])
        while dq and len(seen) < MAX_NODES:
            v = dq.popleft()
            for w in sorted(adj[v]):
                if w not in seen and len(seen) < MAX_NODES:
                    seen.add(w)
                    dq.append(w)
        nodes = sorted(seen)
        # drop center and its graph if degree-zero (no neighbours: trivial)
        nb = [v for v in nodes if v != ctr]
        if len(nb) < 2:
            skipped += 1
            continue
        remap = {v: k for k, v in enumerate(nodes)}
        ci = remap[ctr]
        ei = set()
        for v in nodes:
            for w in adj[v]:
                if w in remap:
                    ei.add((remap[v], remap[w]))
        x = feats[nodes]
        graphs.append((x, np.array(sorted(ei), dtype=np.int64).T,
                       ymap[labels[ctr]], len(nodes), int(deg[ctr]), ci))
    print(f"ego graphs: {len(graphs)} (skipped {skipped} trivial)")

    dsz = np.array([g[4] for g in graphs])
    med, p75 = np.median(dsz), np.percentile(dsz, 75)
    print(f"center-degree med={med:.0f} p75={p75:.0f}")

    def pack(items, env):
        xs = torch.from_numpy(np.concatenate([it[0] for it in items]))
        cat = [torch.from_numpy(it[1].copy()) for it in items]
        ei = torch.cat(cat, 1) if cat else torch.zeros((2, 0), torch.long)
        y = torch.tensor([[it[2]] for it in items], dtype=torch.long)
        env_id = torch.tensor([env] * len(items), dtype=torch.long)
        smiles = [""] * len(items)
        sx, se = [0], [0]
        for it in items:
            sx.append(sx[-1] + it[0].shape[0])
            se.append(se[-1] + it[1].shape[1])
        from torch_geometric.data import Data
        return (Data(x=xs, edge_index=ei, y=y, env_id=env_id, smiles=smiles),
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
    print(f"[degree] src {len(tr)}+{len(va)} pos={ps:.3f} | "
          f"target {len(tgt_pool)} pos={pt:.3f}")
    for name, items, env in (("no_shift_train", tr, 0),
                             ("no_shift_val", va, 0),
                             ("degree_test", tgt_pool, 1)):
        data, slices = pack(items, env)
        torch.save((data, slices), f"{ROOT}/{name}.pt")
        print("  wrote", name, len(items), "graphs")


if __name__ == "__main__":
    main()
