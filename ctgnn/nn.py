"""Backbone encoders: GIN, GCN and a light graph transformer (pure PyTorch)."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.batch import degree


class MLP(nn.Module):
    def __init__(self, dims, dropout=0.0, act=nn.ReLU, out_act=False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2 or out_act:
                layers.append(act())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


class GINLayer(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.eps = nn.Parameter(torch.zeros(1))
        self.lin = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h, edge_index, edge_weight=None):
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            msg = h[edge_index[1]]
            if edge_weight is not None:
                # edge granularity (Sec. 7.23): a bond-level selector gates the
                # message it carries, so the selected subgraph is a set of
                # *bonds* rather than a set of atoms
                msg = msg * edge_weight.unsqueeze(-1)
            agg.index_add_(0, edge_index[0], msg)
        out = self.lin((1.0 + self.eps) * h + agg)
        out = F.dropout(out, self.dropout, self.training)
        return self.norm(out + h)


class GCNLayer(nn.Module):
    def __init__(self, dim, dropout=0.0):
        super().__init__()
        self.lin = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.dropout = dropout

    def forward(self, h, edge_index, deg, edge_weight=None):
        agg = torch.zeros_like(h)
        if edge_index.numel() > 0:
            msg = h[edge_index[1]]
            if edge_weight is not None:
                msg = msg * edge_weight.unsqueeze(-1)
            agg.index_add_(0, edge_index[0], msg)
        agg = agg / deg.clamp(min=1.0).unsqueeze(-1)
        out = self.lin(agg)
        out = F.dropout(out, self.dropout, self.training)
        return self.norm(out + h)


class GIN(nn.Module):
    kind = "gin"

    def __init__(self, in_dim, hid, n_layers=3, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.layers = nn.ModuleList([GINLayer(hid, dropout) for _ in range(n_layers)])
        self.out_dim = hid

    def forward(self, x, edge_index, batch, edge_weight=None):
        h = self.inp(x)
        for l in self.layers:
            h = l(h, edge_index, edge_weight)
        return h


class GCN(nn.Module):
    kind = "gcn"

    def __init__(self, in_dim, hid, n_layers=3, dropout=0.1):
        super().__init__()
        self.inp = nn.Linear(in_dim, hid)
        self.layers = nn.ModuleList([GCNLayer(hid, dropout) for _ in range(n_layers)])
        self.out_dim = hid

    def forward(self, x, edge_index, batch, edge_weight=None):
        h = self.inp(x)
        deg = degree(x, edge_index) + 1.0
        for l in self.layers:
            h = l(h, edge_index, deg, edge_weight)
        return h


class GraphTrans(nn.Module):
    """Light transformer over nodes, strictly within-graph attention."""

    kind = "transformer"

    def __init__(self, in_dim, hid, n_layers=2, n_heads=4, dropout=0.1):
        super().__init__()
        self.n_heads = n_heads
        self.inp = nn.Linear(in_dim, hid)
        self.layers = nn.ModuleList([
            nn.TransformerEncoderLayer(d_model=hid, nhead=n_heads,
                                       dim_feedforward=2 * hid,
                                       dropout=dropout, batch_first=True,
                                       norm_first=True)
            for _ in range(n_layers)
        ])
        self.out_dim = hid

    def forward(self, x, edge_index, batch, edge_weight=None):
        """Padded per-graph attention; equivalent to a block-diagonal mask over
        the concatenated batch but ~4x cheaper because the sequence length is the
        largest graph, not the whole batch."""
        h0 = self.inp(x)
        n = h0.shape[0]
        B = int(batch.max().item()) + 1
        counts = torch.bincount(batch, minlength=B)
        Nmax = int(counts.max().item())
        offset = torch.zeros(B, dtype=torch.long, device=h0.device)
        offset[1:] = torch.cumsum(counts, 0)[:-1]
        pos = torch.arange(n, device=h0.device) - offset[batch]

        h = h0.new_zeros(B, Nmax, h0.shape[-1])
        h[batch, pos] = h0

        # structure-aware mask: within-graph AND 1-hop adjacency (plus self)
        A = torch.zeros(B, Nmax, Nmax, dtype=torch.bool, device=h0.device)
        if edge_index.numel() > 0:
            A[batch[edge_index[0]], pos[edge_index[0]],
              pos[edge_index[1]]] = True
        A = A | A.transpose(1, 2) | torch.eye(Nmax, dtype=torch.bool,
                                              device=h0.device)
        # pad rows keep only their (self) diagonal entry -> no fully masked row
        blocked = ~A
        nh = self.n_heads
        blocked = blocked.unsqueeze(1).expand(B, nh, Nmax, Nmax).reshape(
            B * nh, Nmax, Nmax)
        for blk in self.layers:
            h = blk(h, src_mask=blocked)
        return h[batch, pos]


def make_encoder(kind: str, in_dim: int, hid: int, n_layers: int, dropout: float):
    if kind == "gin":
        return GIN(in_dim, hid, n_layers, dropout)
    if kind == "gcn":
        return GCN(in_dim, hid, n_layers, dropout)
    if kind == "transformer":
        return GraphTrans(in_dim, hid, max(2, n_layers - 1), 4, dropout)
    raise ValueError(kind)


class GradReverse(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.lambd * grad, None


def grad_reverse(x, lambd=1.0):
    return GradReverse.apply(x, lambd)
