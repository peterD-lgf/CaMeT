"""N1 (v13-19 post-check): real NON-molecular graph-classification cell.

IMDB-BINARY (TUDataset): 1000 ego-networks of movie actors, binary graph
label (genre), real-world social graphs with NO node features -- the natural
testbed for the domain-general ego vocabulary (E3) on REAL data.

Domain split = size shift (covariate), following the GOOD "size" convention:
  source pool : graphs with #nodes <= median   (train 80% / val 20%)
  target pool : graphs with #nodes >= p75      (size_test, all)

Saved in the run_good_gate.load_split format: (Data, slices) with per-graph
node features [1, log(1+deg)] so the GIN encoder has an input; stats are
computed downstream.  env_id records the size bin (0 small / 1 large).

Usage: python scripts/build_tud.py
"""
import io
import os
import sys
import urllib.request
import zipfile

import numpy as np
import torch

NAME = "IMDB-BINARY"
URL = f"https://www.chrsmrrs.com/graphkerneldatasets/{NAME}.zip"
ROOT = "results/good/IMDBB/size"
RAW = "results/good/IMDBB/raw"


def download():
    os.makedirs(RAW, exist_ok=True)
    zpath = os.path.join(RAW, f"{NAME}.zip")
    if not os.path.exists(zpath):
        print("downloading", URL)
        req = urllib.request.Request(
            URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            data = r.read()
        with open(zpath, "wb") as f:
            f.write(data)
        print("saved", zpath, len(data), "bytes")
    d = os.path.join(RAW, NAME)
    if not os.path.exists(os.path.join(d, f"{NAME}_A.txt")):
        with zipfile.ZipFile(zpath) as z:
            z.extractall(RAW)
        print("extracted to", d)
    return d


def read_graphs(d):
    def lines(fn):
        with open(os.path.join(d, fn)) as f:
            return [ln.strip() for ln in f if ln.strip()]

    A = [tuple(int(v) - 1 for v in ln.replace(",", " ").split())
         for ln in lines(f"{NAME}_A.txt")]
    gi = np.array([int(ln) for ln in lines(f"{NAME}_graph_indicator.txt")])
    gl = np.array([int(ln) for ln in lines(f"{NAME}_graph_labels.txt")])
    n_g = int(gi.max())
    nodes = [np.where(gi == g)[0] for g in range(1, n_g + 1)]
    # relabel nodes 0..N-1 in graph order so per-graph slices are contiguous
    # per-graph LOCAL node ids: local[old_global] = position within its graph
    local = {}
    for g, ns in enumerate(nodes):
        for i, old in enumerate(ns):
            local[old] = i
    edges_by_g = {g: set() for g in range(n_g)}
    for u, v in A:
        gu, gv = int(gi[u]) - 1, int(gi[v]) - 1
        assert gu == gv, "TU edge crosses graphs"
        lu, lv = local[u], local[v]
        edges_by_g[gu].add((lu, lv))
        edges_by_g[gu].add((lv, lu))
    graphs = []
    for g in range(n_g):
        ns = nodes[g]
        deg = {i: 0 for i in range(len(ns))}
        for u, v in edges_by_g[g]:
            deg[u] = deg.get(u, 0) + 1
        x = np.array([[1.0, np.log1p(deg.get(i, 0))]
                      for i in range(len(ns))], dtype=np.float32)
        ei = np.array(sorted(edges_by_g[g]), dtype=np.int64).T \
            if edges_by_g[g] else np.zeros((2, 0), dtype=np.int64)
        y = int(gl[g])
        graphs.append((x, ei, y, int(ns.size)))
    return graphs, gl


def main():
    d = download()
    graphs, gl = read_graphs(d)
    labels = sorted(set(gl))
    print(f"{len(graphs)} graphs, labels {labels}")
    # normalize labels to 0/1
    lo = min(gl)
    sizes = np.array([s for _, _, _, s in graphs])
    med, p75 = np.median(sizes), np.percentile(sizes, 75)
    print(f"node-count median={med:.0f} p75={p75:.0f}")

    def pack(items, env):
        xs = torch.from_numpy(np.concatenate([it[0] for it in items]))
        eis = [torch.from_numpy(it[1]) for it in items]
        # per-graph edges stay LOCAL (load_split slices them out as-is;
        # collate re-adds offsets from x slice sizes)
        off, cat = 0, []
        for it in items:
            cat.append(torch.from_numpy(it[1].copy()))
            off += it[0].shape[0]
        ei = torch.cat(cat, 1) if cat else torch.zeros((2, 0), dtype=torch.long)
        y = torch.tensor([[it[2] - lo] for it in items], dtype=torch.long)
        env_id = torch.tensor([env] * len(items), dtype=torch.long)
        smiles = [""] * len(items)
        slices = {
            "x": torch.arange(len(items) + 1) * 0  # placeholder, fixed below
        }
        # per-graph slice offsets
        sx = [0]
        for it in items:
            sx.append(sx[-1] + it[0].shape[0])
        se = [0]
        for it in items:
            se.append(se[-1] + it[1].shape[1])
        slices = {"x": torch.tensor(sx), "edge_index": torch.tensor(se)}
        from torch_geometric.data import Data
        return (Data(x=xs, edge_index=ei, y=y, env_id=env_id,
                     smiles=smiles), slices)

    # density per graph for the second (control) domain split
    dens = np.array([e.shape[1] / 2.0 / max(s, 1) for _, e, _, s in graphs])

    def emit(dirname, src_pool, tgt_pool):
        rng = np.random.RandomState(0)
        idx = rng.permutation(len(src_pool))
        n_tr = int(0.8 * len(src_pool))
        tr = [src_pool[i] for i in idx[:n_tr]]
        va = [src_pool[i] for i in idx[n_tr:]]
        root = f"results/good/IMDBB/{dirname}/processed"
        os.makedirs(root, exist_ok=True)
        print(f"[{dirname}] src pool {len(src_pool)} (train {len(tr)} / "
              f"val {len(va)}), target pool {len(tgt_pool)}")
        for name, items, env in (("no_shift_train", tr, 0),
                                 ("no_shift_val", va, 0),
                                 (f"{dirname}_test", tgt_pool, 1)):
            data, slices = pack(items, env)
            torch.save((data, slices), f"{root}/{name}.pt")
            print("wrote", f"{root}/{name}.pt", len(items), "graphs")

    # size shift: source = small graphs, target = large graphs
    emit("size", [g for g in graphs if g[3] <= med],
         [g for g in graphs if g[3] >= p75])
    # density shift (control): source = sparse graphs, target = dense graphs
    dm, d75 = np.median(dens), np.percentile(dens, 75)
    print(f"density median={dm:.3f} p75={d75:.3f}")
    emit("density", [g for g, dd in zip(graphs, dens) if dd <= dm],
         [g for g, dd in zip(graphs, dens) if dd >= d75])


if __name__ == "__main__":
    main()
