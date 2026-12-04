"""SMS-CT: sparse mechanism shift with per-task transfer.

The model factorises the label mechanism into a shared *structural*
representation and one readout per attribute:

    z     = Pool_{m}(Enc(G))                # causal subgraph representation
    psi   = [z, elu(A z)]                   # readout feature map (A frozen)
    p_k   = sigmoid( theta_k . psi )        # mechanism for attribute k

Two parameterisations are supported (``cfg.readout_dim``):

* ``rd = 2``  -- the v3 readout ``sigmoid(s_k (w_k . z) + b_k)``: 2 free
  parameters per attribute.  Its estimation error vanishes as sqrt(2/n), so
  beyond a handful of target labels "transfer or not" no longer matters
  (proposal 7.5c).  Kept only for the m-ablation.
* ``rd = 64`` -- the v4 readout: theta_k spans a 64-dim feature map.  Because
  the motif vocabulary is finite, any dichotomy of the 8 motifs is linearly
  separable in psi-space, so a *partial* mechanism shift (negate an attribute
  for a subset of motifs) is representable -- the property the 2-parameter
  readout lacked (proposal 7.4: detected but not fixable).

Transfer keeps the closed-form decision rule.  The likelihood-ratio statistic
``2n(nll0 - nll1)`` between the frozen source readout (H0) and a refit (H1) is
compared against ``max(chi2_95(m), m * log n)``: the chi-square term restores
the correct finite-sample size for tiny n (a pure BIC penalty accepts a
memorising refit from a single point), the BIC term gives consistency in n.
That is the executable version of ``gamma_k = 1{|Delta_k| > |eps_k|}``.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .data.batch import degree, readout
from .data.gsc import NUM_ATTR, SHIFTED_ATTRS, collate_multi
from .nn import MLP, make_encoder

# 95% quantiles of chi-square(m): the size-controlled floor of the gate.
CHI2_95 = {1: 3.841, 2: 5.991, 3: 7.815, 8: 15.507}


def chi2_95(m: int) -> float:
    if m in CHI2_95:
        return CHI2_95[m]
    z = 1.6448536269514722                       # Wilson-Hilferty approximation
    return m * (1 - 2 / (9 * m) + z * (2 / (9 * m)) ** 0.5) ** 3


class SMSNet(nn.Module):
    def __init__(self, cfg, in_dim: int):
        super().__init__()
        self.cfg = cfg
        self.rd = int(getattr(cfg, "readout_dim", 2))
        self.plain = bool(getattr(cfg, "plain", False))
        # per-attribute masks: each attribute k pools with its own node
        # weights m_k -- the direct answer to mask non-uniqueness under
        # multi-attribute labels (one shared mask must compromise; K masks
        # let each mechanism read its own minimal sufficient support)
        self.per_attr = bool(getattr(cfg, "per_attr_mask", False))
        # Selector granularity (Sec. 7.23). "node" = a set of atoms is selected
        # (the default everywhere else in the paper). "edge" = a set of *bonds*
        # is selected: bonds gate the messages they carry and a node is pooled
        # with the strongest incident bond weight, so the selected object is a
        # subgraph of bonds. The only difference between the two is where the
        # latent selection variable lives -- which is exactly the variable the
        # scope-alignment prediction is about.
        self.gran = str(getattr(cfg, "mask_gran", "node"))
        self.bond_dim = int(getattr(cfg, "bond_feat", 0))
        self.enc = make_encoder(cfg.encoder, in_dim, cfg.hidden, cfg.layers,
                                cfg.dropout)
        d = self.enc.out_dim
        self.sel = MLP([d + 2, cfg.hidden, NUM_ATTR if self.per_attr else 1],
                       cfg.dropout)
        if self.rd == 2:
            self.w = nn.Parameter(torch.randn(NUM_ATTR, d) * 0.1)
            self.scale = nn.Parameter(torch.ones(NUM_ATTR))
            self.bias = nn.Parameter(torch.zeros(NUM_ATTR))
        else:
            # frozen random feature map; theta_k lives on top of it.
            # rd > d: psi = [z, elu(A z)] keeps the raw representation.
            # rd <= d (m-ablation): psi = elu(A z), A: d -> rd, so the
            # readout *freedom* m is exactly rd regardless of encoder width.
            w = self.rd - d if self.rd > d else self.rd
            self.register_buffer("A", torch.randn(d, w) / d ** 0.5)
            self.theta = nn.Parameter(torch.zeros(NUM_ATTR, self.rd))
        if self.gran == "edge":
            k = NUM_ATTR if self.per_attr else 1
            self.sel_e = MLP([2 * d + self.bond_dim, cfg.hidden, k], cfg.dropout)

    # ------------------------------------------------------------------
    def select(self, h, batch):
        deg = degree(h, batch["edge_index"]).unsqueeze(-1) / 5.0
        cc = batch["x"][:, 6:7]
        s = self.sel(torch.cat([h, deg.clamp(0, 2), cc], dim=-1))
        s = torch.sigmoid(s / self.cfg.mask_temp)
        return s.squeeze(-1) if s.shape[-1] == 1 else s     # (N,) or (N, K)

    def select_edges(self, h, batch):
        """Per-directed-edge selection weight from the bonded pair's states."""
        ei = batch["edge_index"]
        # concatenate (not sum) the two endpoint states: a bond is directed and
        # the two ends are not interchangeable for the predicate
        feats = [torch.cat([h[ei[0]], h[ei[1]]], dim=-1)]
        ea = batch.get("edge_attr")
        if ea is not None and self.bond_dim and ea.shape[-1] >= self.bond_dim:
            feats.append(ea[:, :self.bond_dim].float())
        s = self.sel_e(torch.cat(feats, dim=-1))
        s = torch.sigmoid(s / self.cfg.mask_temp)
        return s.squeeze(-1) if s.shape[-1] == 1 else s

    def _psi_of(self, z):
        """Feature map psi applied to z, which is (B, d) or (B, K, d)."""
        if self.rd > self.enc.out_dim:
            if z.dim() == 3:
                return torch.cat([z, F.elu(torch.einsum("bkd,dr->bkr",
                                                        z, self.A))], dim=-1)
            return torch.cat([z, F.elu(z @ self.A)], dim=-1)
        if z.dim() == 3:
            return F.elu(torch.einsum("bkd,dr->bkr", z, self.A))
        return F.elu(z @ self.A)

    def forward(self, batch):
        h = self.enc(batch["x"], batch["edge_index"], batch["batch"])
        mask_e = None
        if self.plain:
            # ERM baseline: unweighted mean pooling over the whole graph
            m = torch.ones_like(batch["causal"])
            z = readout(h, batch["batch"], batch["num_graphs"], normalize=True)
        elif self.gran == "edge":
            # two-pass: the selector reads the unweighted states, then the
            # encoder is re-run with the selected bonds gating their messages
            s_e = self.select_edges(h, batch)
            if self.cfg.oracle_mask and "causal_e" in batch:
                s_e = batch["causal_e"]
            h = self.enc(batch["x"], batch["edge_index"], batch["batch"],
                         edge_weight=s_e)
            ei = batch["edge_index"]
            # out-of-place reduces (the in-place variants break autograd through
            # the pooling weights)
            base = torch.zeros(h.shape[0], dtype=h.dtype, device=h.device)
            m = base.scatter_reduce(0, ei[0], s_e, reduce="amax",
                                    include_self=True)
            m = m.scatter_reduce(0, ei[1], s_e, reduce="amax",
                                 include_self=True)
            z = readout(h, batch["batch"], batch["num_graphs"],
                        weights=m, normalize=True)
            mask_e = s_e
        else:
            m = self.select(h, batch)
            if self.cfg.oracle_mask:
                if m.dim() == 2:
                    # per-attribute heads still exist; the oracle mask is
                    # broadcast to all of them so the pooling machinery
                    # (and any per-(N,K) evaluation path) stays uniform
                    m = batch["causal"].unsqueeze(-1) \
                        .expand(-1, m.shape[1]).contiguous()
                else:
                    m = batch["causal"]
            if m.dim() == 2:                     # (N, K) per-attribute masks
                z = torch.stack(
                    [readout(h, batch["batch"], batch["num_graphs"],
                             weights=m[:, k], normalize=True)
                     for k in range(m.shape[1])], dim=1)   # (B, K, d)
            else:
                z = readout(h, batch["batch"], batch["num_graphs"],
                            weights=m, normalize=True)      # (B, d)
        if self.rd == 2:
            u = z @ self.w.t()                   # (B, K) per-attribute evidence
            logits = self.scale * u + self.bias
        else:
            u = self._psi_of(z)                  # (B, rd) or (B, K, rd)
            if u.dim() == 3:
                logits = torch.einsum("bkr,kr->bk", u, self.theta)
            else:
                logits = u @ self.theta.t()
        return dict(z=z, mask=m, mask_e=mask_e, u=u, logits=logits)

    # ------------------------------------------------------------------
    def loss(self, batch, l1_scale: float = 1.0):
        out = self.forward(batch)
        per_task = F.binary_cross_entropy_with_logits(
            out["logits"], batch["y"], reduction="none")          # (B, K)
        if self.plain:
            cls = per_task.mean()
            inv = torch.zeros(())
            sparsity = out["mask"].mean()
        else:
            risks = torch.stack([per_task[batch["env"] == e].mean()
                                 for e in range(self.cfg.n_train_env)])
            cls = risks.mean()
            inv = risks.var(unbiased=False) if risks.numel() > 1 \
                else torch.zeros(())
            sparsity = out["mask"].mean()
        loss = cls + (0.0 if self.plain else self.cfg.ciga_lambda * inv) \
            + (0.0 if self.plain else l1_scale * self.cfg.mask_l1 * sparsity)
        return loss, dict(cls=float(cls.detach()), inv=float(inv.detach()),
                          mask=float(sparsity.detach()))


# ---------------------------------------------------------------------------
# evaluation
# ---------------------------------------------------------------------------
@torch.no_grad()
def evaluate(model, graphs, batch_size: int = 64):
    model.eval()
    preds, golds, masks, caus = [], [], [], []
    for i in range(0, len(graphs), batch_size):
        b = collate_multi(graphs[i:i + batch_size])
        out = model(b)
        preds.append((out["logits"] > 0).float())
        golds.append(b["y"])
        masks.append(out["mask"])
        caus.append(b["causal"])
    p = torch.cat(preds)
    g = torch.cat(golds)
    acc = (p == g).float().mean(0)                     # per attribute
    m = torch.cat(masks)
    c = torch.cat(caus)
    if m.dim() == 2:                                   # (N, K) per-attribute
        pk = (m >= 0.5).float()
        pred_bin = pk.max(dim=-1).values               # union = predicted causal
        prec_k = (pk * c.unsqueeze(-1)).sum(0) / pk.sum(0).clamp(min=1)
        rec_k = (pk * c.unsqueeze(-1)).sum(0) / c.sum().clamp(min=1)
        f1_k = 2 * prec_k * rec_k / (prec_k + rec_k).clamp(min=1e-6)
    else:
        pred_bin = (m >= 0.5).float()
    tp = (pred_bin * c).sum()
    prec = tp / pred_bin.sum().clamp(min=1)
    rec = tp / c.sum().clamp(min=1)
    f1 = 2 * prec * rec / (prec + rec).clamp(min=1e-6)
    res = dict(acc=float(acc.mean()), per_attr=acc.tolist(),
               sub_prec=float(prec), sub_rec=float(rec), sub_f1=float(f1))
    if m.dim() == 2:
        res["sub_f1_per_attr"] = f1_k.tolist()
        res["mask_cover"] = float(pred_bin.mean())     # union size
    return res


# ---------------------------------------------------------------------------
# sparse mechanism transfer
# ---------------------------------------------------------------------------
def _fit_readout(u: torch.Tensor, y: torch.Tensor, init_s: float, init_b: float,
                 steps: int = 80):
    """Fit ``sigmoid(s*u + b)`` by LBFGS; returns (nll_mean, s, b)."""
    s = torch.tensor([float(init_s)], requires_grad=True)
    b = torch.tensor([float(init_b)], requires_grad=True)
    opt = torch.optim.LBFGS([s, b], lr=0.5, max_iter=steps,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        l = F.binary_cross_entropy_with_logits(s * u + b, y, reduction="mean")
        l.backward()
        return l

    opt.step(closure)
    with torch.no_grad():
        nll = F.binary_cross_entropy_with_logits(s * u + b, y, reduction="mean")
    return float(nll.detach()), float(s.detach()), float(b.detach())


def _fit_theta(psi: torch.Tensor, y_k: torch.Tensor, theta0: torch.Tensor,
               lam: float = 0.05, steps: int = 150):
    """Refit one 64-dim readout by L2-regularised LBFGS.

    The ridge term is the finite-sample regularisation: without it a 64-parameter
    fit on a small support memorises the annotation noise, and the LR statistic
    would reward exactly that memorisation.  The reported NLL excludes the ridge
    so that the gain stays a likelihood-ratio statistic.
    """
    th = theta0.clone().requires_grad_(True)
    opt = torch.optim.LBFGS([th], lr=1.0, max_iter=steps,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        nll = F.binary_cross_entropy_with_logits(psi @ th, y_k,
                                                 reduction="mean")
        (nll + lam * (th * th).sum() / th.numel()).backward()
        return nll + lam * (th * th).sum() / th.numel()

    opt.step(closure)
    with torch.no_grad():
        nll = F.binary_cross_entropy_with_logits(psi @ th.detach(), y_k,
                                                 reduction="mean")
    return float(nll.detach()), th.detach()


@torch.no_grad()
def collect_target(model, graphs):
    model.eval()
    zs, ys = [], []
    for i in range(0, len(graphs), 64):
        b = collate_multi(graphs[i:i + 64])
        zs.append(model(b)["u"])
        ys.append(b["y"])
    return torch.cat(zs), torch.cat(ys)


def _accept(gains, n, mode, m_free, n_bic):
    penalty = max(chi2_95(m_free),
                  m_free * float(torch.log(torch.tensor(float(n)))) * n_bic)
    if mode == "scalar":
        # a single gamma for all attributes: the v1 parameterisation
        accept = sum(gains) > len(gains) * penalty
        return list(range(len(gains))) if accept else []
    if mode == "all":
        return list(range(len(gains)))
    if mode == "oracle":
        return [k for k in range(len(gains)) if k in SHIFTED_ATTRS]
    # 'sparse': per-attribute threshold decision
    return [k for k in range(len(gains)) if gains[k] > penalty]


def transfer(model, support, mode: str = "sparse", n_bic: float = 1.0):
    """Return refitted readout parameters and the set of transferred tasks.

    mode: 'none'   keep the source readout (gamma = 0)
          'all'    refit every attribute (gamma = 1)
          'scalar' one gate for all attributes (v1 parameterisation)
          'sparse' refit only the attributes accepted by the threshold rule
          'oracle' refit exactly the attributes that truly shifted
    """
    u, y = collect_target(model, support)
    n = u.shape[0]

    if model.rd == 2:
        src_s = model.scale.detach().clone()
        src_b = model.bias.detach().clone()
        out_s, out_b = src_s.clone(), src_b.clone()
        gains, fits = [], []
        if mode != "none":
            for k in range(NUM_ATTR):
                nll0 = float(F.binary_cross_entropy_with_logits(
                    src_s[k] * u[:, k] + src_b[k], y[:, k], reduction="mean"))
                nll1, s1, b1 = _fit_readout(u[:, k], y[:, k],
                                            src_s[k], src_b[k])
                gains.append(2.0 * n * (nll0 - nll1))
                fits.append((s1, b1))
            refit = _accept(gains, n, mode, 2, n_bic)
            for k in refit:
                out_s[k], out_b[k] = fits[k]
        else:
            refit = []
        return dict(scale=out_s, bias=out_b, refit=refit, gain=gains, n=n)

    # ---- high-dimensional readout (rd >= hidden) -------------------------
    psi = u                                            # (n, rd) or (n, K, rd)
    src = model.theta.detach().clone()
    out_theta = src.clone()
    gains, fits = [], []
    if mode != "none":
        for k in range(NUM_ATTR):
            pk = psi[:, k, :] if psi.dim() == 3 else psi
            nll0 = float(F.binary_cross_entropy_with_logits(
                pk @ src[k], y[:, k], reduction="mean"))
            nll1, th1 = _fit_theta(pk, y[:, k], src[k])
            gains.append(2.0 * n * (nll0 - nll1))
            fits.append(th1)
        refit = _accept(gains, n, mode, model.rd, n_bic)
        for k in refit:
            out_theta[k] = fits[k]
    else:
        refit = []
    return dict(theta=out_theta, refit=refit, gain=gains, n=n)


@torch.no_grad()
def evaluate_with(model, graphs, scale=None, bias=None, theta=None,
                  batch_size: int = 64):
    model.eval()
    preds, golds = [], []
    for i in range(0, len(graphs), batch_size):
        b = collate_multi(graphs[i:i + batch_size])
        out = model(b)
        if model.rd == 2:
            logits = scale * out["u"] + bias
        elif out["u"].dim() == 3:
            logits = torch.einsum("bkr,kr->bk", out["u"], theta)
        else:
            logits = out["u"] @ theta.t()
        preds.append((logits > 0).float())
        golds.append(b["y"])
    p, g = torch.cat(preds), torch.cat(golds)
    acc = (p == g).float().mean(0)
    return dict(acc=float(acc.mean()), per_attr=acc.tolist(),
                acc_shifted=float(acc[list(SHIFTED_ATTRS)].mean()),
                acc_kept=float(acc[[k for k in range(NUM_ATTR)
                                    if k not in SHIFTED_ATTRS]].mean()))


def finetune_all(model, support, steps: int = 60, lr: float = 5e-4):
    """Naive adaptation: update everything on the labelled support."""
    import copy
    m = copy.deepcopy(model)
    for p in m.parameters():
        p.requires_grad_(True)
    opt = torch.optim.Adam(m.parameters(), lr=lr)
    b = collate_multi(support)
    for _ in range(steps):
        opt.zero_grad()
        out = m(b)
        loss = F.binary_cross_entropy_with_logits(out["logits"], b["y"])
        loss.backward()
        opt.step()
    m.eval()
    return m
