"""Response-model families for R(y|x): MDN (Gaussian / Student-t) and a
conditional autoregressive flow (MAF).  Implements INTERFACES.md Sec.3.

Coordinates are fixed by contract:
    a = (pt_reco - pt_true)/pt_true,  b = eta_reco - eta_true,
    c = wrap(phi_reco - phi_true),    d = q_reco*q_true (binary head)
and the density is conditional on x = (pt_true, eta_true, q_true); phi_true never
enters the density (rotational symmetry) -- it is only used as an offset when a
*physical* reco phi is requested.

All families are joint densities in (a,b,c) (never factorised per component),
so they can express the (a,b,c) correlations required by INTERFACES Sec.3, and
both families carry non-Gaussian tails: mixture components / Student-t base.
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass, asdict, fields
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import special

LOG2PI = math.log(2.0 * math.pi)


# --------------------------------------------------------------------------- #
# config
# --------------------------------------------------------------------------- #
@dataclass
class ModelConfig:
    family: str = "mdn_gauss"       # mdn_gauss | mdn_studentt | flow_maf
    n_components: int = 8
    hidden: int = 128
    n_hidden: int = 2
    embed_dim: int = 96
    n_flow_layers: int = 4
    flow_hidden: int = 64
    df_init: float = 5.0            # Student-t / flow base init
    df_min: float = 2.5
    scale_a: float = 2.0e-2         # fixed standardisation of residuals (provenance: docs)
    scale_b: float = 3.0e-4
    scale_c: float = 4.0e-4
    use_flip_head: bool = True

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ModelConfig":
        known = {f.name for f in fields(cls)}
        return cls(**{k: v for k, v in d.items() if k in known})


def _mlp(n_in: int, n_out: int, hidden: int, n_hidden: int) -> nn.Sequential:
    layers, d = [], n_in
    for _ in range(n_hidden):
        layers += [nn.Linear(d, hidden), nn.SiLU()]
        d = hidden
    layers += [nn.Linear(d, n_out)]
    net = nn.Sequential(*layers)
    for mod in net:
        if isinstance(mod, nn.Linear):
            nn.init.orthogonal_(mod.weight, gain=1.0)
            nn.init.zeros_(mod.bias)
    with torch.no_grad():
        net[-1].weight.mul_(0.1)   # start near a broad, low-contrast model
    return net


class ConditionEncoder(nn.Module):
    """x = (pt, eta, q) -> embedding. Fourier features on log pt + eta^2 term."""

    FREQS = (1.0, 2.0, 3.0, 4.0)

    def __init__(self, mcfg: ModelConfig, xnorm: dict):
        super().__init__()
        self.register_buffer("mu_logpt", torch.tensor(float(xnorm["mu_logpt"])))
        self.register_buffer("sd_logpt", torch.tensor(float(xnorm["sd_logpt"])))
        self.register_buffer("mu_eta", torch.tensor(float(xnorm["mu_eta"])))
        self.register_buffer("sd_eta", torch.tensor(float(xnorm["sd_eta"])))
        n_feat = 4 + 2 * len(self.FREQS) + 1
        self.net = _mlp(n_feat, mcfg.embed_dim, mcfg.hidden, 2)

    @staticmethod
    def split_x(x):
        """x columns: (pt, eta, q) or (pt, eta, phi, q) -> pt, eta, phi|None, q."""
        if x.dim() != 2:
            raise ValueError(f"x must be 2-D (N,D); got shape {tuple(x.shape)}")
        d = x.shape[1]
        if d == 3:
            return x[:, 0], x[:, 1], None, x[:, 2]
        if d == 4:
            return x[:, 0], x[:, 1], x[:, 2], x[:, 3]
        raise ValueError(f"x must have 3 or 4 columns (pt,eta[,phi],q); got {d}")

    def features(self, pt, eta, q):
        z = (torch.log(torch.clamp(pt, min=1e-6)) - self.mu_logpt) / self.sd_logpt
        w = (eta - self.mu_eta) / self.sd_eta
        feats = [z, w, q, z * z, w * w]
        for f in self.FREQS:
            feats.append(torch.sin(math.pi * f * z))
            feats.append(torch.cos(math.pi * f * z))
        return torch.stack(feats, dim=-1)

    def forward(self, pt, eta, q):
        return self.net(self.features(pt, eta, q))


# --------------------------------------------------------------------------- #
# family 1: mixture density network (joint 3-D, full Cholesky, Gaussian or t)
# --------------------------------------------------------------------------- #
class MDN(nn.Module):
    def __init__(self, mcfg: ModelConfig):
        super().__init__()
        self.cfg = mcfg
        self.K = int(mcfg.n_components)
        self.studentt = mcfg.family == "mdn_studentt"
        self.head = _mlp(mcfg.embed_dim, self.K * 10, mcfg.hidden, 2)
        with torch.no_grad():
            self.head[-1].weight.mul_(0.5)
        # global Student-t dof, trainable
        self.df_raw = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            self.df_raw.fill_(float(np.log(np.exp(mcfg.df_init - mcfg.df_min) - 1.0)))

    def df(self) -> torch.Tensor:
        return self.cfg.df_min + F.softplus(self.df_raw)

    def params(self, xemb: torch.Tensor) -> dict:
        n = xemb.shape[0]
        out = self.head(xemb).view(n, self.K, 10)
        logits = out[..., 0]                                   # (N,K)
        loc = out[..., 1:4]                                    # (N,K,3)
        diag = F.softplus(out[..., 4:7]) + 1e-4
        off = out[..., 7:10]                                   # L10, L20, L21
        return {"logits": logits, "loc": loc, "diag": diag, "off": off,
                "weights": torch.softmax(logits, dim=-1)}

    def _whiten(self, r: torch.Tensor, p: dict):
        # r: (N,3) standardised residuals; returns t1,t2,t3 of shape (N,K)
        m, d, o = p["loc"], p["diag"], p["off"]
        t1 = (r[:, None, 0] - m[..., 0]) / d[..., 0]
        t2 = (r[:, None, 1] - m[..., 1] - o[..., 0] * t1) / d[..., 1]
        t3 = (r[:, None, 2] - m[..., 2] - o[..., 1] * t1 - o[..., 2] * t2) / d[..., 2]
        return t1, t2, t3

    def _logpdf_std(self, t: torch.Tensor) -> torch.Tensor:
        if self.studentt:
            nu = self.df()
            return (torch.lgamma((nu + 1.0) / 2.0) - torch.lgamma(nu / 2.0)
                    - 0.5 * torch.log(nu * math.pi)
                    - ((nu + 1.0) / 2.0) * torch.log1p(t * t / nu))
        return -0.5 * (LOG2PI + t * t)

    def log_prob_std(self, r: torch.Tensor, xemb: torch.Tensor) -> torch.Tensor:
        """log p(r | x) in standardised residual space (r = (a,b,c)/scale)."""
        p = self.params(xemb)
        t1, t2, t3 = self._whiten(r, p)
        q = t1 * t1 + t2 * t2 + t3 * t3
        logdet = torch.log(p["diag"][..., 0]) + torch.log(p["diag"][..., 1]) + torch.log(p["diag"][..., 2])
        if self.studentt:
            nu = self.df()
            lp = (torch.lgamma((nu + 3.0) / 2.0) - torch.lgamma(nu / 2.0)
                  - 1.5 * torch.log(nu * math.pi) - logdet
                  - ((nu + 3.0) / 2.0) * torch.log1p(q / nu))
        else:
            lp = -0.5 * (3.0 * LOG2PI + 2.0 * logdet + q)
        return torch.logsumexp(torch.log(p["weights"]) + lp, dim=-1)

    def sample_std(self, xemb: torch.Tensor, generator=None) -> torch.Tensor:
        p = self.params(xemb)
        n = xemb.shape[0]
        comp = torch.multinomial(p["weights"], 1).squeeze(-1)     # (N,)
        ar = torch.arange(n, device=xemb.device)
        loc = p["loc"][ar, comp]                                  # (N,3)
        d = p["diag"][ar, comp]
        o = p["off"][ar, comp]
        if self.studentt:
            nu = float(self.df().detach())
            z = torch.distributions.StudentT(nu).sample((n, 3)).to(xemb.device)
        else:
            z = torch.randn((n, 3), generator=generator, device=xemb.device)
        t1, t2, t3 = z[:, 0], z[:, 1], z[:, 2]
        r0 = loc[:, 0] + d[:, 0] * t1
        r1 = loc[:, 1] + o[:, 0] * t1 + d[:, 1] * t2
        r2 = loc[:, 2] + o[:, 1] * t1 + o[:, 2] * t2 + d[:, 2] * t3
        return torch.stack([r0, r1, r2], dim=-1)

    # ---- numpy diagnostics: sequential conditional PIT --------------------- #
    def conditional_pit_numpy(self, rt: np.ndarray, xemb: np.ndarray) -> np.ndarray:
        """Exact sequential conditional PIT (u_a, u_b|a, u_c|a,b).

        Statistical model: r = mu + L t, t_i iid standard t_nu (or N(0,1)).
        Because t_i are independent, the conditional distribution of the j-th
        whitened coordinate given the previous ones is again t_nu with unit
        scale; mixture weights are updated by the conditional likelihoods.
        """
        p = self.params(torch.as_tensor(xemb, dtype=torch.float32,
                                        device=next(self.parameters()).device))
        out = {k: v.detach().cpu().numpy().astype(np.float64) for k, v in p.items()}
        w = out["weights"]
        m, d, o = out["loc"], out["diag"], out["off"]
        rt = np.asarray(rt, dtype=np.float64)
        n = rt.shape[0]
        t1 = (rt[:, None, 0] - m[..., 0]) / d[..., 0]
        if self.studentt:
            nu = float(self.df().detach())
            cdf, logpdf = _t_cdf(t1, nu), _t_logpdf(t1, nu)
        else:
            cdf, logpdf = special.ndtr(t1), (-0.5 * LOG2PI - 0.5 * t1 * t1)
        u0 = (w * cdf).sum(-1)
        lw1 = np.log(w) + logpdf
        w1 = np.exp(lw1 - special.logsumexp(lw1, axis=-1, keepdims=True))
        t2 = (rt[:, None, 1] - m[..., 1] - o[..., 0] * t1) / d[..., 1]
        if self.studentt:
            cdf2, logpdf2 = _t_cdf(t2, nu), _t_logpdf(t2, nu)
        else:
            cdf2, logpdf2 = special.ndtr(t2), (-0.5 * LOG2PI - 0.5 * t2 * t2)
        u1 = (w1 * cdf2).sum(-1)
        lw2 = lw1 + logpdf2
        w2 = np.exp(lw2 - special.logsumexp(lw2, axis=-1, keepdims=True))
        t3 = (rt[:, None, 2] - m[..., 2] - o[..., 1] * t1 - o[..., 2] * t2) / d[..., 2]
        cdf3 = _t_cdf(t3, nu) if self.studentt else special.ndtr(t3)
        u2 = (w2 * cdf3).sum(-1)
        return np.stack([u0, u1, u2], axis=-1)


# --------------------------------------------------------------------------- #
# family 2: conditional autoregressive flow (MAF; coupling-based)
# --------------------------------------------------------------------------- #
class _MaskedLinear(nn.Linear):
    def __init__(self, n_in: int, n_out: int):
        super().__init__(n_in, n_out)
        self.register_buffer("mask", torch.ones(n_out, n_in))

    def forward(self, x):
        return F.linear(x, self.weight * self.mask, self.bias)


class _ARBlock(nn.Module):
    """One autoregressive transform: y_j = sigma_j(y_<j, x) * u_j + mu_j(y_<j, x)."""

    def __init__(self, d: int, embed: int, hidden: int):
        super().__init__()
        self.d = d
        self.l1 = _MaskedLinear(d + embed, hidden)
        self.l2 = _MaskedLinear(hidden, hidden)
        self.l3 = _MaskedLinear(hidden, 2 * d)
        self.cond = nn.Linear(embed, 2 * d)
        deg_y = torch.arange(d)
        deg_h = torch.arange(hidden) % d
        m1 = torch.zeros(hidden, d + embed)
        m1[:, :d] = (deg_y[None, :] <= deg_h[:, None]).float()
        m1[:, d:] = 1.0
        m3 = torch.zeros(2 * d, hidden)
        for j in range(d):
            m3[j, :] = (deg_h < j).float()
            m3[d + j, :] = (deg_h < j).float()
        self.l1.mask.copy_(m1)
        self.l3.mask.copy_(m3)
        for lin in (self.l1, self.l2, self.l3, self.cond):
            nn.init.orthogonal_(lin.weight, gain=0.7)
            nn.init.zeros_(lin.bias)
        with torch.no_grad():
            self.cond.weight.mul_(0.1)

    def forward_params(self, u: torch.Tensor, xemb: torch.Tensor):
        h = torch.cat([u, xemb], dim=-1)
        h = F.silu(self.l1(h))
        h = F.silu(self.l2(h))
        out = self.l3(h) + self.cond(xemb)
        return out[:, :self.d], out[:, self.d:]

    def inverse(self, y: torch.Tensor, xemb: torch.Tensor):
        """Solve u from y. Returns u and sum(log scale)."""
        n, d = y.shape
        u = torch.zeros_like(y)
        logdet = torch.zeros(n, device=y.device)
        for j in range(d):
            mean, logscale = self.forward_params(u, xemb)
            ls = torch.clamp(logscale[:, j], -12.0, 12.0)
            uj = (y[:, j] - mean[:, j]) * torch.exp(-ls)
            u = torch.cat([u[:, :j], uj[:, None], u[:, j + 1:]], dim=-1)
            logdet = logdet + ls
        return u, logdet

    def forward(self, u: torch.Tensor, xemb: torch.Tensor):
        mean, logscale = self.forward_params(u, xemb)
        ls = torch.clamp(logscale, -12.0, 12.0)
        return u * torch.exp(ls) + mean, ls.sum(-1)


class FlowMAF(nn.Module):
    def __init__(self, mcfg: ModelConfig):
        super().__init__()
        self.cfg = mcfg
        self.d = 3
        self.blocks = nn.ModuleList(
            [_ARBlock(self.d, mcfg.embed_dim, mcfg.flow_hidden)
             for _ in range(int(mcfg.n_flow_layers))])
        self.df_raw = nn.Parameter(torch.zeros(1))
        with torch.no_grad():
            self.df_raw.fill_(float(np.log(np.exp(mcfg.df_init - mcfg.df_min) - 1.0)))

    def df(self) -> torch.Tensor:
        return self.cfg.df_min + F.softplus(self.df_raw)

    def to_z(self, r: torch.Tensor, xemb: torch.Tensor):
        u, logdet = r, torch.zeros(r.shape[0], device=r.device)
        for blk in reversed(self.blocks):
            u, ld = blk.inverse(u, xemb)
            logdet = logdet + ld
        return u, logdet

    def from_z(self, z: torch.Tensor, xemb: torch.Tensor) -> torch.Tensor:
        y = z
        for blk in self.blocks:
            y, _ = blk.forward(y, xemb)
        return y

    def log_prob_std(self, r: torch.Tensor, xemb: torch.Tensor) -> torch.Tensor:
        z, logdet_inv = self.to_z(r, xemb)
        nu = self.df()
        lp = (torch.lgamma((nu + 1.0) / 2.0) - torch.lgamma(nu / 2.0)
              - 0.5 * torch.log(nu * math.pi)
              - ((nu + 1.0) / 2.0) * torch.log1p(z * z / nu)).sum(-1)
        return lp - logdet_inv

    def sample_std(self, xemb: torch.Tensor, generator=None) -> torch.Tensor:
        n = xemb.shape[0]
        nu = float(self.df().detach())
        z = torch.distributions.StudentT(nu).sample((n, 3)).to(xemb.device)
        return self.from_z(z, xemb)

    def conditional_pit_numpy(self, rt: np.ndarray, xemb: np.ndarray) -> np.ndarray:
        dev = next(self.parameters()).device
        rt_t = torch.as_tensor(rt, dtype=torch.float32, device=dev)
        x_t = torch.as_tensor(xemb, dtype=torch.float32, device=dev)
        with torch.no_grad():
            z, _ = self.to_z(rt_t, x_t)
        nu = float(self.df().detach())
        return _t_cdf(z.cpu().numpy().astype(np.float64), nu)


# --------------------------------------------------------------------------- #
# helpers for t distribution (numpy)
# --------------------------------------------------------------------------- #
def _t_cdf(z: np.ndarray, nu: float) -> np.ndarray:
    z = np.asarray(z, dtype=np.float64)
    x2 = z * z
    w = nu / (nu + x2)
    ib = special.betainc(0.5 * nu, 0.5, w)          # I_w(nu/2, 1/2)
    return np.where(z >= 0.0, 1.0 - 0.5 * ib, 0.5 * ib)


def _t_logpdf(z: np.ndarray, nu: float) -> np.ndarray:
    return (special.gammaln((nu + 1.0) / 2.0) - special.gammaln(nu / 2.0)
            - 0.5 * np.log(nu * np.pi) - ((nu + 1.0) / 2.0) * np.log1p(z * z / nu))


# --------------------------------------------------------------------------- #
# INTERFACES.md Sec.3 wrapper
# --------------------------------------------------------------------------- #
class ResponseModel(nn.Module):
    """Conditional response density R(y|x) in the *mandatory* residual coordinates."""

    def __init__(self, mcfg: ModelConfig, xnorm: dict, meta: dict | None = None):
        super().__init__()
        self.cfg = mcfg
        self.xnorm = dict(xnorm)
        self.meta = dict(meta or {})
        self.encoder = ConditionEncoder(mcfg, xnorm)
        if mcfg.family in ("mdn_gauss", "mdn_studentt"):
            self.body = MDN(mcfg)
        elif mcfg.family == "flow_maf":
            self.body = FlowMAF(mcfg)
        else:
            raise ValueError(f"unknown family {mcfg.family!r}")
        self.flip_head = (_mlp(mcfg.embed_dim, 1, mcfg.hidden, 1)
                          if mcfg.use_flip_head else None)

    # ---- coordinate machinery ------------------------------------------- #
    @property
    def scales(self) -> torch.Tensor:
        return torch.tensor([self.cfg.scale_a, self.cfg.scale_b, self.cfg.scale_c],
                            dtype=torch.float32, device=next(self.parameters()).device)

    def _xemb(self, x: torch.Tensor) -> torch.Tensor:
        pt, eta, _, q = ConditionEncoder.split_x(x)
        return self.encoder(pt, eta, q)

    def resid_from_physical(self, y: torch.Tensor, x: torch.Tensor):
        """y=(pt,eta,phi,q) reco, x=(pt,eta,phi,q) truth -> (a,b,c), phi_true."""
        if x.shape[1] != 4:
            raise ValueError("physical log_prob/sample requires x with 4 columns "
                             "(pt_true, eta_true, phi_true, q_true); phi_true is "
                             "needed only to define the wrapped residual c.")
        pt_t, eta_t, phi_t, q_t = ConditionEncoder.split_x(x)
        pt_r, eta_r, phi_r, q_r = ConditionEncoder.split_x(y)
        a = (pt_r - pt_t) / pt_t
        b = eta_r - eta_t
        c = torch.remainder(phi_r - phi_t + math.pi, 2.0 * math.pi) - math.pi
        return torch.stack([a, b, c], dim=-1), q_t, q_r

    def log_prob_resid(self, r: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """log density in residual coordinates (a,b,c); r=(N,3), x=(N,3|4)."""
        xemb = self._xemb(x)
        rt = r / self.scales
        return self.body.log_prob_std(rt, xemb) - torch.log(
            torch.tensor(self.cfg.scale_a * self.cfg.scale_b * self.cfg.scale_c,
                         dtype=torch.float32, device=r.device))

    def log_flip(self, x: torch.Tensor, q_true: torch.Tensor, q_reco: torch.Tensor) -> torch.Tensor:
        if self.flip_head is None:
            return torch.zeros(x.shape[0], device=x.device)
        logit = self.flip_head(self._xemb(x)).squeeze(-1)
        flipped = (q_true * q_reco < 0).float()
        return -F.binary_cross_entropy_with_logits(logit, flipped, reduction="none")

    def log_prob(self, y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """INTERFACES.md Sec.3: conditional log density of physical reco y given truth x.

        Density is w.r.t. (pt_reco, eta_reco, phi_reco) -- the Jacobian
        |d(a,b,c)/d(pt,eta,phi)| = 1/pt_true is included -- times the charge-flip
        Bernoulli term for q_reco.
        """
        r, q_t, q_r = self.resid_from_physical(y, x)
        return self.log_prob_resid(r, x) - torch.log(x[:, 0]) + self.log_flip(x, q_t, q_r)

    # ---- sampling -------------------------------------------------------- #
    def sample_resid(self, x: torch.Tensor, n: int = 1, generator=None) -> torch.Tensor:
        """(n, N, 3) samples of (a,b,c) for each conditioning point."""
        xemb = self._xemb(x)
        out = []
        for _ in range(int(n)):
            rt = self.body.sample_std(xemb, generator=generator)
            out.append(rt * self.scales)
        return torch.stack(out, dim=0)

    def sample(self, x: torch.Tensor, n: int = 1, generator=None) -> torch.Tensor:
        """(n, N, 4) physical reco (pt, eta, phi, q).

        If x has 4 columns the output phi is absolute (phi_true + c); with 3
        columns the phi column is the residual c (add the truth phi downstream).
        """
        pt, eta, phi_t, q = ConditionEncoder.split_x(x)
        r = self.sample_resid(x, n=n, generator=generator)     # (n,N,3)
        scale = self.scales
        a, b, c = r[..., 0], r[..., 1], r[..., 2]
        pt_r = pt[None, :] * (1.0 + a)
        eta_r = eta[None, :] + b
        if phi_t is not None:
            phi_r = torch.remainder(phi_t[None, :] + c + math.pi, 2.0 * math.pi) - math.pi
        else:
            phi_r = c
        if self.flip_head is not None:
            p_flip = torch.sigmoid(self.flip_head(self._xemb(x)).squeeze(-1))
            u = torch.rand((int(n), x.shape[0]), generator=generator, device=x.device)
            flip = (u < p_flip[None, :]).float()
            q_r = q[None, :] * (1.0 - 2.0 * flip)
        else:
            q_r = q[None, :].expand(int(n), -1)
        out = torch.stack([pt_r, eta_r, phi_r, q_r], dim=-1)
        return out.to(torch.float64).detach()

    # ---- diagnostics ----------------------------------------------------- #
    def conditional_pit(self, r: np.ndarray, x: np.ndarray) -> np.ndarray:
        """Exact sequential conditional PIT (u_a, u_b|a, u_c|a,b); (N,3) in (0,1)."""
        r = np.asarray(r, dtype=np.float64)
        x = np.asarray(x, dtype=np.float64)
        dev = next(self.parameters()).device
        r_t = torch.as_tensor(r / np.array([self.cfg.scale_a, self.cfg.scale_b,
                                            self.cfg.scale_c]), dtype=torch.float32, device=dev)
        x_t = torch.as_tensor(x, dtype=torch.float32, device=dev)
        with torch.no_grad():
            xemb = self._xemb(x_t).cpu().numpy()
        return self.body.conditional_pit_numpy(r_t.cpu().numpy(), xemb)

    # ---- persistence ------------------------------------------------------ #
    def save(self, path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": "otus_response_v1",
                    "model_cfg": self.cfg.to_dict(),
                    "xnorm": self.xnorm,
                    "meta": self.meta,
                    "state_dict": {k: v.cpu() for k, v in self.state_dict().items()}},
                   path)

    @classmethod
    def load(cls, path) -> "ResponseModel":
        blob = torch.load(Path(path), map_location="cpu", weights_only=False)
        obj = cls(ModelConfig.from_dict(blob["model_cfg"]), blob["xnorm"], blob.get("meta", {}))
        obj.load_state_dict(blob["state_dict"])
        obj.eval()
        return obj
