"""N1-v2 (v13-20): POSITIVE real non-molecular cell hunt -- PROTEINS.

TUDataset PROTEINS: 1113 protein graphs, binary label (1/2), node labels
= secondary-structure word {0,1,2} (helix/sheet/loop), one continuous node
attribute.  Unlike IMDB-B (no node features, label mechanism unstable),
here the label mechanism is plausibly carried by CO-OCCURRENCE of
secondary-structure words -- exactly the regime the `node` vocabulary
(clusters over [one-hot word | log deg | attr]) is built for.

Domain splits, GOOD convention:
  size    : source #nodes <= median, target >= p75   (covariate shift)
  density : source avg-degree <= median, target >= p75 (control)

Saved in run_good_gate.load_split format (Data, slices).
Usage: python scripts/build_tud_prot.py
"""
import os
import urllib.request
import zipfile

import numpy as np
import torch

NAME = "PROTEINS"
RAW = "results/good/PROTB/raw"


def download():
    d = os.path.join(RAW, NAME)
    if not os.path.exists(os.path.join(d, f"{NAME}_A.txt")):
        url = f"https://www.chrsmrrs.com/graphkerneldatasets/{NAME}.zip"
        zp = os.path.join(RAW, f"{NAME}.zip")
        if not os.path.exists(zp):
            req = urllib.request.Request(
                url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=120) as r:
                open(zp, "wb").write(r.read())
        with zipfile.ZipFile(zp) as z:
            z.extractall(RAW)
    return d


def read_graphs(d):
    def arr(fn, **kw):
        return np.loadtxt(os.path.join(d, fn), **kw)

    A = [tuple(int(v) - 1 for v in ln.replace(",", " ").split())
         for ln in open(os.path.join(d, f"{NAME}_A.txt")) if ln.strip()]
    gi = arr(f"{NAME}_graph_indicator.txt", dtype=int)
    gl = arr(f"{NAME}_graph_labels.txt", dtype=int)
    nl = arr(f"{NAME}_node_labels.txt", dtype=int)
    na = arr(f"{NAME}_node_attributes.txt", dtype=float).ravel()
    n_g = int(gi.max())
    nodes = [np.where(gi == g)[0] for g in range(1, n_g + 1)]
    local = {}
    for g, ns in enumerate(nodes):
        for i, old in enumerate(ns):
            local[old] = i
    edges_by_g = {g: set() for g in range(n_g)}
    for u, v in A:
        gu = int(gi[u]) - 1
        lu, lv = local[u], local[v]
        edges_by_g[gu].add((lu, lv))
        edges_by_g[gu].add((lv, lu))
    graphs = []
    for g in range(n_g):
        ns = nodes[g]
        n = len(ns)
        deg = {i: 0 for i in range(n)}
        for u, v in edges_by_g[g]:
            deg[u] = deg.get(u, 0) + 1
        # node features: one-hot secondary-structure word + log-degree + attr
        x = np.zeros((n, 5), dtype=np.float32)
        for i in range(n):
            x[i, int(nl[ns[i]])] = 1.0
            x[i, 3] = np.log1p(deg.get(i, 0))
            x[i, 4] = na[ns[i]]
        ei = np.array(sorted(edges_by_g[g]), dtype=np.int64).T \
            if edges_by_g[g] else np.zeros((2, 0), dtype=np.int64)
        graphs.append((x, ei, int(gl[g]), n))
    return graphs, gl


def pack(items, env, lo):
    xs = torch.from_numpy(np.concatenate([it[0] for it in items]))
    off, cat = 0, []
    for it in items:
        cat.append(torch.from_numpy(it[1].copy()))
        off += it[0].shape[0]
    ei = torch.cat(cat, 1) if cat else torch.zeros((2, 0), dtype=torch.long)
    y = torch.tensor([[it[2] - lo] for it in items], dtype=torch.long)
    env_id = torch.tensor([env] * len(items), dtype=torch.long)
    smiles = [""] * len(items)
    sx, se = [0], [0]
    for it in items:
        sx.append(sx[-1] + it[0].shape[0])
        se.append(se[-1] + it[1].shape[1])
    from torch_geometric.data import Data
    return (Data(x=xs, edge_index=ei, y=y, env_id=env_id, smiles=smiles),
            {"x": torch.tensor(sx), "edge_index": torch.tensor(se)})


def main():
    d = download()
    graphs, gl = read_graphs(d)
    lo = min(gl)
    sizes = np.array([s for _, _, _, s in graphs])
    dens = np.array([e.shape[1] / 2.0 / max(s, 1) for _, e, _, s in graphs])
    print(f"{len(graphs)} graphs; size med={np.median(sizes):.0f} "
          f"p75={np.percentile(sizes, 75):.0f}; "
          f"density med={np.median(dens):.3f} p75={np.percentile(dens, 75):.3f}")

    def emit(dirname, src_pool, tgt_pool):
        rng = np.random.RandomState(0)
        idx = rng.permutation(len(src_pool))
        n_tr = int(0.8 * len(src_pool))
        tr = [src_pool[i] for i in idx[:n_tr]]
        va = [src_pool[i] for i in idx[n_tr:]]
        root = f"results/good/PROTB/{dirname}/processed"
        os.makedirs(root, exist_ok=True)
        sr = np.mean([it[2] == lo for it in src_pool])
        tr_ = np.mean([it[2] == lo for it in tgt_pool])
        print(f"[{dirname}] src {len(tr)}+{len(va)} pos={sr:.3f} | "
              f"target {len(tgt_pool)} pos={tr_:.3f}")
        for name, items, env in (("no_shift_train", tr, 0),
                                 ("no_shift_val", va, 0),
                                 (f"{dirname}_test", tgt_pool, 1)):
            data, slices = pack(items, env, lo)
            torch.save((data, slices), f"{root}/{name}.pt")
            print("  wrote", name, len(items), "graphs")

    med = np.median(sizes)
    p75 = np.percentile(sizes, 75)
    emit("size", [g for g in graphs if g[3] <= med],
         [g for g in graphs if g[3] >= p75])
    dm, d75 = np.median(dens), np.percentile(dens, 75)
    emit("density", [g for g, dd in zip(graphs, dens) if dd <= dm],
         [g for g, dd in zip(graphs, dens) if dd >= d75])


if __name__ == "__main__":
    main()
