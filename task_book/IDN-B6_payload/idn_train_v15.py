# -*- coding: utf-8 -*-
"""idn_train v1.5 (v1.4 plus the network sym_m; nothing else is changed) -- generators, differentiable losses and the training loop of the IDN experiment.

Needs torch and idn_lib (put the directory of both files at the front of sys.path).
A generator maps the truth of an event (and noise) to the residuals of its two muons,
(r, d_eta, d_phi) for the positive and the negative muon, in units of R_SCALE.
"""
import math

import numpy as np
import torch
import torch.nn as nn

import idn_lib as L

TRAIN_VERSION = "idn_train v1.5 (2026-11-22)"
R_SCALE = (0.02, 1.0e-3, 1.0e-3)
N_NOISE = 6
ARCHS = ("fam5", "fac_m", "sym_m", "mlp_s", "mlp_m", "mlp_l", "flow_s", "flow_m")
MLP_SHAPE = {"mlp_s": (2, 32), "mlp_m": (3, 128), "mlp_l": (4, 512), "fac_m": (3, 128), "sym_m": (3, 128)}
# normalising flow: number of coupling layers, depth and width of the network of each layer
FLOW_SHAPE = {"flow_s": (4, 2, 64), "flow_m": (8, 3, 128)}
# entries of (r, d_eta, d_phi of the positive muon, then of the negative muon) a layer keeps unchanged
FLOW_MASKS = ((1, 0, 1, 0, 1, 0), (0, 1, 0, 1, 0, 1), (1, 1, 1, 0, 0, 0), (0, 0, 0, 1, 1, 1))
FLOW_SMAX = 2.0     # bound of the log of the scale factor of one layer
TERMS = ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_dir", "cost_lnpt", "cost_p4", "anc")
# anchor statistics: soft mass window (GeV), its edge width, and the centre and scale of the moments
ANC_LO, ANC_HI, ANC_TAU, ANC_M0, ANC_S0 = 86.0, 96.0, 0.5, 91.0, 2.0
THETA_ROWS = ("a", "kappa", "c", "s", "d")
THETA_UNIT = (1.0e-3, 0.1, 1.0e-3, 1.0e-3, 1.0e-3)   # the stored parameters are in these units
N_MMD = 1024
DT = torch.float64


# ----------------------------------------------------------------------------- data
def make_data(E, aux=None, device="cpu"):
    """Tensors of a world.  aux (idn_lib.make_aux) is needed only by the five-parameter family."""
    sc = L.feature_scale(E)

    def f32(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float32), device=device)

    def f64(a):
        return torch.as_tensor(np.asarray(a, dtype=np.float64), device=device)

    cond = np.concatenate([np.stack([np.log(E["tpt"][:, k] / L.PT_REF), E["teta"][:, k],
                                     np.sin(E["tphi"][:, k]), np.cos(E["tphi"][:, k])], axis=1)
                           for k in (0, 1)], axis=1)
    dphi = np.mod(E["xphi"] - E["tphi"] + math.pi, 2.0 * math.pi) - math.pi
    res_true = np.stack([E["r"] / R_SCALE[0], (E["xeta"] - E["teta"]) / R_SCALE[1], dphi / R_SCALE[2]], axis=2)
    d = E["part"] == L.PART_D
    x4 = (L.feat_p4(E["xpt"][d], E["xeta"][d], E["xphi"][d]) - sc["p4_mean"]) / sc["p4_std"]
    xh = (L.feat_hl(E["xpt"][d], E["xeta"][d], E["xphi"][d]) - sc["hl_mean"]) / sc["hl_std"]
    data = {"n": int(E["n"]), "device": device, "cond": f32(cond), "tpt": f64(E["tpt"]), "teta": f64(E["teta"]),
            "tphi": f64(E["tphi"]), "res_true": f64(res_true), "X4": f64(x4), "Xh": f64(xh),
            "ip": torch.as_tensor(np.flatnonzero(E["part"] == L.PART_P), device=device),
            "sc": {k: f64(v) for k, v in sc.items()}}
    af = anchor_feats(L.feat_hl(E["xpt"][d], E["xeta"][d], E["xphi"][d])[:, 0], E["xeta"][d], E["xphi"][d])
    data["anc_t"], data["anc_v"] = f64(af.mean(axis=0)), f64(af.var(axis=0))
    if aux is not None:
        ae = np.abs(E["teta"])
        grp = np.where(ae < L.ETA_SPLIT, 0, np.where(ae < L.ETA_MAX, 1, 2))
        qx = np.stack([E["tpt"][:, 0], -E["tpt"][:, 1]], axis=1) / L.PT_REF
        data.update({"kr": f64(aux["kr"]), "kde": f64(aux["kde"]), "kdp": f64(aux["kdp"]),
                     "center": f64(aux["center"]), "qx": f64(qx), "grp": torch.as_tensor(grp, device=device),
                     "cphi": f64(np.cos(E["tphi"])), "sphi": f64(np.sin(E["tphi"]))})
    return data


# ----------------------------------------------------------------------------- generators
class MLP(nn.Module):
    def __init__(self, n_in, n_out, depth, width):
        super().__init__()
        layers, k = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(k, width), nn.SiLU()]
            k = width
        self.body = nn.Sequential(*layers)
        self.head = nn.Linear(k, n_out)
        with torch.no_grad():
            self.head.weight.mul_(0.1)
            self.head.bias.zero_()

    def forward(self, x):
        return self.head(self.body(x))


class CondFlow(nn.Module):
    """Conditional normalising flow of affine coupling layers on the six residuals of an event.
    Layer k leaves the entries with mask 1 unchanged and maps every other entry x to x exp(s) + t; s and t
    are functions of the unchanged entries and of the truth of the event, and |s| < FLOW_SMAX.
    sample: noise -> residuals.  log_prob: log density of given residuals; the noise is standard normal."""

    def __init__(self, n_cond, n_layers, depth, width):
        super().__init__()
        self.nets = nn.ModuleList([MLP(6 + n_cond, 12, depth, width) for _ in range(n_layers)])
        self.register_buffer("masks", torch.tensor([FLOW_MASKS[k % len(FLOW_MASKS)] for k in range(n_layers)],
                                                   dtype=torch.float32))

    def scale_shift(self, k, x, cond):
        o = self.nets[k](torch.cat([x * self.masks[k], cond], dim=1))
        free = 1.0 - self.masks[k]
        return FLOW_SMAX * torch.tanh(o[:, :6] / FLOW_SMAX) * free, o[:, 6:] * free

    def sample(self, cond, z):
        x = z
        for k in range(len(self.nets)):
            s, t = self.scale_shift(k, x, cond)
            x = x * torch.exp(s) + t
        return x

    def inverse(self, cond, x):
        """The noise z that sample maps to x, and log |det dz/dx|."""
        logdet = torch.zeros(x.shape[0], dtype=x.dtype, device=x.device)
        for k in reversed(range(len(self.nets))):
            s, t = self.scale_shift(k, x, cond)
            x = (x - t) * torch.exp(-s)
            logdet = logdet - s.sum(dim=1)
        return x, logdet

    def log_prob(self, cond, x):
        z, logdet = self.inverse(cond, x)
        return -0.5 * (z * z).sum(dim=1) - 3.0 * math.log(2.0 * math.pi) + logdet


class Generator(nn.Module):
    """fam5: the kernel draw moved by the layer's five parameters per |eta| group (ten numbers).
    fac_m: one network applied to each muon separately with its own noise.
    sym_m (v1.5): per muon, residuals = g(own truth, own noise) + charge * h(own truth); g does not see the
    charge, so the random part and with it the width is the same for both charges; h has no noise.
    mlp_s, mlp_m, mlp_l: one network for the whole event.
    flow_s, flow_m: one normalising flow for the whole event (CondFlow)."""

    def __init__(self, arch):
        super().__init__()
        if arch not in ARCHS:
            raise ValueError(arch)
        self.arch = arch
        if arch == "fam5":
            self.theta = nn.Parameter(torch.zeros(5, 2, dtype=DT))
        elif arch in FLOW_SHAPE:
            self.flow = CondFlow(8, *FLOW_SHAPE[arch])
        elif arch == "fac_m":
            self.net = MLP(5 + 3, 3, *MLP_SHAPE[arch])
        elif arch == "sym_m":
            self.net = MLP(4 + 3, 3, *MLP_SHAPE[arch])
            self.odd = MLP(4, 3, *MLP_SHAPE[arch])
        else:
            self.net = MLP(8 + N_NOISE, 6, *MLP_SHAPE[arch])

    def forward(self, data, idx, eps, kcol=0):
        if self.arch == "fam5":
            unit = torch.tensor(THETA_UNIT, dtype=DT, device=self.theta.device)[:, None]
            th = torch.cat([self.theta * unit, torch.zeros(5, 1, dtype=DT, device=self.theta.device)], dim=1)
            g = data["grp"][idx]
            a, kap, c, s, d = (th[i][g] for i in range(5))
            cen, kr = data["center"][idx], data["kr"][idx][:, :, kcol]
            r = (cen + (1.0 + kap) * (kr - cen)
                 + data["qx"][idx] * (c * data["cphi"][idx] + s * data["sphi"][idx] + d) + a)
            return torch.stack([r / R_SCALE[0], data["kde"][idx][:, :, kcol] / R_SCALE[1],
                                data["kdp"][idx][:, :, kcol] / R_SCALE[2]], dim=2)
        cond = data["cond"][idx]
        b = cond.shape[0]
        if self.arch in FLOW_SHAPE:
            return self.flow.sample(cond, eps).view(b, 2, 3).to(DT)
        if self.arch == "sym_m":
            q = torch.tensor([1.0, -1.0], device=cond.device).expand(b, 2).unsqueeze(2)
            c4 = cond.view(b, 2, 4)
            return (self.net(torch.cat([c4, eps.view(b, 2, 3)], dim=2)) + q * self.odd(c4)).to(DT)
        if self.arch == "fac_m":
            q = torch.tensor([1.0, -1.0], device=cond.device).expand(b, 2).unsqueeze(2)
            return self.net(torch.cat([q, cond.view(b, 2, 4), eps.view(b, 2, 3)], dim=2)).to(DT)
        return self.net(torch.cat([cond, eps], dim=1)).view(b, 2, 3).to(DT)

    def log_prob(self, data, idx, res):
        """Log density of the residuals res (B, 2, 3) of the events idx; a flow only."""
        return self.flow.log_prob(data["cond"][idx], res.reshape(res.shape[0], 6).to(torch.float32))


def build(arch, seed):
    torch.manual_seed(seed)
    return Generator(arch)


def n_params(gen):
    return int(sum(p.numel() for p in gen.parameters()))


def reco_from(data, idx, res):
    """Reconstructed pt, eta, phi (B, 2), float64, from residuals in units of R_SCALE."""
    pt = data["tpt"][idx] / (1.0 + res[..., 0] * R_SCALE[0]).clamp_min(0.05)
    return pt, data["teta"][idx] + res[..., 1] * R_SCALE[1], data["tphi"][idx] + res[..., 2] * R_SCALE[2]


# ----------------------------------------------------------------------------- features and losses
def t_p4(pt, eta, phi):
    px, py, pz = pt * torch.cos(phi), pt * torch.sin(phi), pt * torch.sinh(eta)
    return torch.stack([px, py, pz, torch.sqrt(px * px + py * py + pz * pz + L.M_MU ** 2)], dim=-1)


def t_feats(pt, eta, phi, sc):
    """Standardised features (B, 8) and (B, 9); the same definitions as idn_lib.feat_p4 and feat_hl."""
    v = t_p4(pt, eta, phi)
    s = v[:, 0] + v[:, 1]
    m = torch.sqrt((s[:, 3] ** 2 - s[:, 0] ** 2 - s[:, 1] ** 2 - s[:, 2] ** 2).clamp_min(1e-12))
    ptp = torch.sqrt(s[:, 0] ** 2 + s[:, 1] ** 2 + 1e-24)
    y = 0.5 * torch.log((s[:, 3] + s[:, 2]) / (s[:, 3] - s[:, 2]))
    dphi = torch.remainder(phi[:, 0] - phi[:, 1] + math.pi, 2.0 * math.pi) - math.pi
    hl = torch.stack([m, ptp, y, math.pi - dphi.abs(), eta[:, 0] - eta[:, 1],
                      pt[:, 0], pt[:, 1], eta[:, 0], eta[:, 1]], dim=1)
    return (v.reshape(-1, 8) - sc["p4_mean"]) / sc["p4_std"], (hl - sc["hl_mean"]) / sc["hl_std"]


def t_swd_dirs(G, X, dirs):
    return ((torch.sort(G @ dirs.T, dim=0).values - torch.sort(X @ dirs.T, dim=0).values) ** 2).mean()


def t_swd(G, X, n_dirs, rng):
    d = torch.randn(n_dirs, G.shape[1], generator=rng, device=G.device, dtype=G.dtype)
    return t_swd_dirs(G, X, d / d.norm(dim=1, keepdim=True))


def t_sqdist(A, B):
    return ((A * A).sum(dim=1)[:, None] + (B * B).sum(dim=1)[None, :] - 2.0 * (A @ B.T)).clamp_min(0.0)


def t_sqrt0(d):
    """sqrt(d) for d >= 0, with derivative 0 where d is 0.  Two generated rows can be identical (the
    five-parameter family has no noise of its own, so an event drawn twice into a batch gives the same
    row twice); their distance is 0 for every value of the parameters, while the derivative of sqrt at 0
    is infinite and turns the gradient into NaN."""
    pos = d > 0.0
    return torch.where(pos, torch.sqrt(torch.where(pos, d, torch.ones_like(d))), torch.zeros_like(d))


def t_mmd_energy(G, X):
    """Unbiased multi-bandwidth Gaussian MMD^2 and the energy distance, as in idn_lib.eval_block."""
    n, m = G.shape[0], X.shape[0]
    dgg, dxx, dgx = t_sqdist(G, G), t_sqdist(X, X), t_sqdist(G, X)
    iu = torch.triu_indices(m, m, 1, device=X.device)
    bw = torch.sqrt(torch.quantile(dxx[iu[0], iu[1]][:4000000].detach(), 0.5))
    mmd = 0.0
    for f in L.BW_FACTORS:
        h2 = 2.0 * (f * bw) ** 2
        mmd = mmd + ((torch.exp(-dgg / h2).sum() - n) / (n * (n - 1)) + (torch.exp(-dxx / h2).sum() - m) / (m * (m - 1))
                     - 2.0 * torch.exp(-dgx / h2).mean())
    eye_g, eye_x = torch.eye(n, device=G.device, dtype=G.dtype), torch.eye(m, device=G.device, dtype=G.dtype)
    egg = (t_sqrt0(dgg + eye_g) * (1.0 - eye_g)).sum() / (n * (n - 1))
    exx = (torch.sqrt(dxx + eye_x) * (1.0 - eye_x)).sum() / (m * (m - 1))
    return mmd, 2.0 * torch.sqrt(dgx + 1e-30).mean() - egg - exx


def t_w1(Gh, Xh):
    return (torch.sort(Gh, dim=0).values - torch.sort(Xh, dim=0).values).abs().mean(dim=0)


def t_costs(data, idx, pt, eta, phi):
    tpt, teta, tphi = data["tpt"][idx], data["teta"][idx], data["tphi"][idx]
    cosang = (torch.cos(tphi - phi) + torch.sinh(teta) * torch.sinh(eta)) / (torch.cosh(teta) * torch.cosh(eta))
    dv = (t_p4(pt, eta, phi) - t_p4(tpt, teta, tphi)).reshape(-1, 8) / data["sc"]["p4_std"]
    return {"cost_dir": (1.0 - cosang).mean(), "cost_lnpt": (torch.log(pt / tpt) ** 2).mean(),
            "cost_p4": (dv * dv).mean()}


def _sig(x, lib):
    return 0.5 * (1.0 + lib.tanh(0.5 * x))


def anchor_feats(m, eta, phi):
    """Numpy version of t_anchor_feats: (N, 60) from the pair mass (N,) and eta, phi (N, 2)."""
    w = _sig((m - ANC_LO) / ANC_TAU, np) * _sig((ANC_HI - m) / ANC_TAU, np)
    u = (m - ANC_M0) / ANC_S0
    mom = np.stack([w, w * u, w * u * u], axis=1)
    cols = []
    for q in (0, 1):
        ae = np.abs(eta[:, q])
        har = np.stack([np.ones_like(m), np.cos(phi[:, q]), np.sin(phi[:, q]),
                        np.cos(2.0 * phi[:, q]), np.sin(2.0 * phi[:, q])], axis=1)
        for grp in (ae < L.ETA_SPLIT, (ae >= L.ETA_SPLIT) & (ae < L.ETA_MAX)):
            cols.append((grp[:, None, None] * har[:, :, None] * mom[:, None, :]).reshape(m.shape[0], 15))
    return np.concatenate(cols, axis=1)


def t_anchor_feats(m, eta, phi):
    """The anchor statistics, one row per event (B, 60).  For each charge and each |eta| group of that muon:
    the harmonics 1, cos, sin, cos 2, sin 2 of that muon's phi times the moments 0, 1, 2 of the pair mass
    inside a soft window.  Their means are the quantities a fit of the mass anchors uses: how many pairs are
    in the peak, where the peak is and how wide it is, as functions of the muon's direction."""
    w = _sig((m - ANC_LO) / ANC_TAU, torch) * _sig((ANC_HI - m) / ANC_TAU, torch)
    u = (m - ANC_M0) / ANC_S0
    mom = torch.stack([w, w * u, w * u * u], dim=1)
    cols = []
    for q in (0, 1):
        ae = eta[:, q].abs()
        har = torch.stack([torch.ones_like(m), torch.cos(phi[:, q]), torch.sin(phi[:, q]),
                           torch.cos(2.0 * phi[:, q]), torch.sin(2.0 * phi[:, q])], dim=1)
        for grp in (ae < L.ETA_SPLIT, (ae >= L.ETA_SPLIT) & (ae < L.ETA_MAX)):
            cols.append((grp.to(m.dtype)[:, None, None] * har[:, :, None] * mom[:, None, :]).reshape(m.shape[0], 15))
    return torch.cat(cols, dim=1)


def t_anchor(F, target, var):
    """Mean over the statistics of (g1 - t)(g2 - t) h / var.  g1 and g2 are the means of the two halves of
    the batch (h rows each); t and var are the mean and the variance of the statistic over the data rows.
    The halves are independent, so the expectation is (E g - t)^2 h / var.  The square of one batch mean
    would add var(g) / var, a term that is smaller for a narrower generated distribution."""
    h = F.shape[0] // 2
    return ((F[:h].mean(dim=0) - target) * (F[h:2 * h].mean(dim=0) - target) * h / var.clamp_min(1e-30)).mean()


def loss_terms(data, idx, res, jd, names, n_dirs=128, rng=None, dirs=None):
    """The requested terms for generated residuals res of the events idx against the data rows jd."""
    pt, eta, phi = reco_from(data, idx, res)
    g4, gh = t_feats(pt, eta, phi, data["sc"])
    x4, xh = data["X4"][jd], data["Xh"][jd]
    out = {}
    if "swd" in names or "swd1" in names:
        if dirs is None:
            dirs = torch.randn(n_dirs, g4.shape[1], generator=rng, device=g4.device, dtype=g4.dtype)
            dirs = dirs / dirs.norm(dim=1, keepdim=True)
        diff = torch.sort(g4 @ dirs.T, dim=0).values - torch.sort(x4 @ dirs.T, dim=0).values
        out["swd"], out["swd1"] = (diff ** 2).mean(), diff.abs().mean()    # squared 2-Wasserstein, 1-Wasserstein
    if "mmd" in names or "energy" in names:
        k = min(N_MMD, g4.shape[0])
        out["mmd"], out["energy"] = t_mmd_energy(g4[:k], x4[:k])
    if "w1_hl" in names or "w1_m" in names:
        w = t_w1(gh, xh)
        out["w1_hl"], out["w1_m"] = w.sum(), w[0]
    if "anc" in names:
        m = gh[:, 0] * data["sc"]["hl_std"][0] + data["sc"]["hl_mean"][0]
        out["anc"] = t_anchor(t_anchor_feats(m, eta, phi), data["anc_t"], data["anc_v"])
    if any(k.startswith("cost") for k in names):
        out.update(t_costs(data, idx, pt, eta, phi))
    return {k: out[k] for k in names}


def energy_score(g1, g2, x):
    """Proper score of two generated draws against the true residuals (all (B, 2, 3))."""
    def norm(a):
        return torch.sqrt((a.reshape(a.shape[0], -1) ** 2).sum(dim=1) + 1e-12)
    return (0.5 * (norm(g1 - x) + norm(g2 - x)) - 0.5 * norm(g1 - g2)).mean()


# ----------------------------------------------------------------------------- training and generation
def train(gen, data, cfg, log=None):
    """cfg: mode ("paired", "paired_nll" or "unpaired"), terms {name: weight} (unpaired), n_dirs, steps, batch,
    lr, seed, every (history interval).  Returns the history [[step, loss, term values ...], ...].
    paired: energy score of two draws against the true residuals.  paired_nll (a flow only): minus the mean
    log density of the true residuals.  unpaired: the weighted terms against data rows drawn independently."""
    dev = data["device"]
    rng = torch.Generator(device=dev).manual_seed(int(cfg["seed"]))
    gen.to(dev).train()
    opt = torch.optim.Adam(gen.parameters(), lr=float(cfg["lr"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, int(cfg["steps"]))
    ip, n_d, bsz = data["ip"], data["X4"].shape[0], int(cfg["batch"])
    n_k = data["kr"].shape[2] if "kr" in data else 1
    names = [k for k in TERMS if float(cfg.get("terms", {}).get(k, 0.0)) != 0.0]
    hist = []
    for step in range(int(cfg["steps"])):
        idx = ip[torch.randint(0, ip.numel(), (bsz,), generator=rng, device=dev)]
        eps = torch.randn(bsz, N_NOISE, generator=rng, device=dev)
        if cfg["mode"] == "paired_nll":
            loss = -gen.log_prob(data, idx, data["res_true"][idx]).mean()
            parts = {"nll": loss}
        elif cfg["mode"] == "paired":
            res = gen(data, idx, eps, step % n_k)
            eps2 = torch.randn(bsz, N_NOISE, generator=rng, device=dev)
            loss = energy_score(res, gen(data, idx, eps2, (step + 1) % n_k), data["res_true"][idx])
            parts = {"es": loss}
        elif cfg["mode"] == "unpaired":
            res = gen(data, idx, eps, step % n_k)
            jd = torch.randint(0, n_d, (bsz,), generator=rng, device=dev)
            parts = loss_terms(data, idx, res, jd, names, int(cfg.get("n_dirs", 128)), rng)
            loss = sum(float(cfg["terms"][k]) * parts[k] for k in names)
        else:
            raise ValueError("train: unknown mode {}".format(cfg["mode"]))
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(gen.parameters(), 10.0)
        opt.step()
        sched.step()
        if step % int(cfg.get("every", 100)) == 0 or step == int(cfg["steps"]) - 1:
            row = [step, float(loss.detach())] + [float(v.detach()) for v in parts.values()]
            if not all(math.isfinite(v) for v in row):
                raise RuntimeError("train: loss is not finite at step %d" % step)
            hist.append(row)
            if log is not None:
                log("step %d loss %.6g" % (step, row[1]))
    return hist


@torch.no_grad()
def generate(gen, data, E, seed, kcol=0, chunk=65536):
    """One draw of the generator for every event, as a candidate of idn_lib (float64 numpy)."""
    dev = data["device"]
    rng = torch.Generator(device=dev).manual_seed(int(seed))
    gen.to(dev).eval()
    out = [[], [], []]
    for i in range(0, data["n"], chunk):
        idx = torch.arange(i, min(i + chunk, data["n"]), device=dev)
        eps = torch.randn(idx.numel(), N_NOISE, generator=rng, device=dev)
        for k, v in enumerate(reco_from(data, idx, gen(data, idx, eps, kcol))):
            out[k].append(v.cpu().numpy())
    pt, eta, phi = (np.concatenate(v, axis=0) for v in out)
    bad = ~np.isfinite(pt) | ~(pt > 0.0)
    return {"pt": np.where(bad, E["xpt"], pt), "eta": np.where(bad, E["xeta"], eta),
            "phi": np.where(bad, E["xphi"], phi), "n_invalid": int(np.count_nonzero(bad))}


def theta_of(gen):
    """The ten numbers of the five-parameter family: {row: [barrel, endcap]}."""
    t = gen.theta.detach().cpu().numpy()
    return {name: [float(t[i, 0] * THETA_UNIT[i]), float(t[i, 1] * THETA_UNIT[i])] for i, name in enumerate(THETA_ROWS)}


def set_theta(gen, kw):
    """Set the family's parameters from {row: value or [barrel, endcap]} in natural units."""
    with torch.no_grad():
        for i, name in enumerate(THETA_ROWS):
            v = np.broadcast_to(np.asarray(kw.get(name, 0.0), dtype=np.float64), (2,)) / THETA_UNIT[i]
            gen.theta[i] = torch.as_tensor(v.copy(), dtype=DT, device=gen.theta.device)


def score(gen, data, E, seed, kcol=0, full=True):
    """Readings of a trained generator: the response on the paired test part, and (full) every
    reading of idn_lib.evaluate_candidates on the blocks of parts P and D."""
    cand = generate(gen, data, E, seed, kcol)
    out = {"test": L.readout(E, cand, E["part"] == L.PART_T), "n_invalid": cand["n_invalid"]}
    if full:
        ev = L.evaluate_candidates(E, {"model": cand})
        out["blocks"] = ev["cands"]["model"]
        out["floor"] = ev["floor"]
    return out


# ----------------------------------------------------------------------------- known answers
def flow_items(put, data, device):
    """Known answers of the normalising flow.
    (a) Every output layer set to zero: sample returns the noise, log_prob is the standard normal density.
    (b) Random output layers, float64: inverse undoes sample; log_prob equals the normal density of the noise
        minus the log determinant of the Jacobian of sample taken by automatic differentiation.
    (c) Maximum likelihood on residuals that are independent normal numbers of known widths ends at their
        entropy, the smallest value the loss can have.
    (d) A few steps of every training mode leave the parameters finite."""
    rf = torch.Generator().manual_seed(31)
    fl = CondFlow(8, 4, 2, 16).double()
    z = torch.randn(64, 6, generator=rf, dtype=DT)
    cnd = torch.randn(64, 8, generator=rf, dtype=DT)
    normal = -0.5 * (z * z).sum(dim=1) - 3.0 * math.log(2.0 * math.pi)
    with torch.no_grad():
        for net in fl.nets:
            net.head.weight.zero_()
        put("flow_identity", (fl.sample(cnd, z) - z).abs().max(), 0.0, 0.0)
        put("flow_identity_logp", (fl.log_prob(cnd, z) - normal).abs().max(), 0.0, 1e-12)
        for net in fl.nets:
            net.head.weight.copy_(0.3 * torch.randn(net.head.weight.shape, generator=rf, dtype=DT))
            net.head.bias.copy_(0.3 * torch.randn(net.head.bias.shape, generator=rf, dtype=DT))
        x = fl.sample(cnd, z)
        put("flow_moves", float((x - z).abs().mean() > 0.1), 1.0, 0.0)
        put("flow_inverse", (fl.inverse(cnd, x)[0] - z).abs().max(), 0.0, 1e-10)
        logp = fl.log_prob(cnd, x)
    worst = 0.0
    for i in range(8):
        jac = torch.autograd.functional.jacobian(lambda v, i=i: fl.sample(cnd[i:i + 1], v[None])[0], z[i])
        worst = max(worst, abs(float(normal[i] - torch.linalg.slogdet(jac)[1] - logp[i])))
    put("flow_logdet", worst, 0.0, 1e-9)
    mu = torch.tensor([[0.5, -1.0, 0.3], [-0.4, 0.8, 0.0]], dtype=DT, device=device)
    sd = torch.tensor([[2.0, 0.5, 1.0], [1.5, 0.7, 3.0]], dtype=DT, device=device)
    toy = dict(data)
    rt = torch.Generator().manual_seed(37)
    toy["res_true"] = mu + sd * torch.randn(data["n"], 2, 3, generator=rt, dtype=DT).to(device)
    gen = build("flow_s", 5)
    h = train(gen, toy, {"mode": "paired_nll", "steps": 800, "batch": 1024, "lr": 3.0e-3, "seed": 5, "every": 1})
    entropy = 3.0 * math.log(2.0 * math.pi * math.e) + float(torch.log(sd).sum())
    put("flow_nll_entropy", float(np.mean([r[1] for r in h[-40:]])) - entropy, 0.0, 0.08)
    fin = True
    for cfg in ({"mode": "paired"}, {"mode": "paired_nll"}, {"mode": "unpaired", "terms": {"swd": 1.0}},
                {"mode": "unpaired", "terms": {"w1_hl": 1.0, "anc": 0.05}}):
        gen = build("flow_s", 7)
        cfg = dict(cfg, n_dirs=64, steps=6, batch=1024, lr=1.0e-3, seed=7, every=1)
        try:
            train(gen, data, cfg)
            ok = bool(all(bool(torch.isfinite(p).all()) for p in gen.parameters()))
        except RuntimeError:
            ok = False
        fin = fin and ok
    put("train_flow", float(fin), 1.0, 0.0)
    put("n_params_flow_s", n_params(Generator("flow_s")), 4 * ((14 * 64 + 64) + (64 * 64 + 64) + (64 * 12 + 12)), 0.5)


def self_test(E=None, aux=None, device="cpu"):
    """Known answers of this module.  Without arguments a toy world is used.
    Returns {name: [value, expected, tolerance, pass]} and all_pass."""
    out = {}

    def put(name, value, expected, tol):
        out[name] = [float(value), float(expected), float(tol), bool(abs(float(value) - expected) <= tol)]

    if E is None:
        W = L.toy_world(60000, 3)
        E = L.make_events(W)
        aux = L.toy_aux(E, W, 4, 17)
    data = make_data(E, aux, device)
    sc = L.feature_scale(E)
    ip = np.flatnonzero(E["part"] == L.PART_P)[:2000]
    jd_np = np.flatnonzero(E["part"] == L.PART_D)[:2000]
    tip = torch.as_tensor(ip, device=device)
    jd = torch.arange(2000, device=device)
    # features and reconstruction from the true residuals
    pt, eta, phi = reco_from(data, tip, data["res_true"][tip])
    put("reco_pt", (pt.cpu().numpy() / E["xpt"][ip] - 1.0).__abs__().max(), 0.0, 1e-9)
    put("reco_phi", np.abs(np.mod(phi.cpu().numpy() - E["xphi"][ip] + math.pi, 2 * math.pi) - math.pi).max(), 0.0, 1e-9)
    g4, gh = t_feats(pt, eta, phi, data["sc"])
    n4 = (L.feat_p4(E["xpt"][ip], E["xeta"][ip], E["xphi"][ip]) - sc["p4_mean"]) / sc["p4_std"]
    nh = (L.feat_hl(E["xpt"][ip], E["xeta"][ip], E["xphi"][ip]) - sc["hl_mean"]) / sc["hl_std"]
    put("feat_p4", np.abs(g4.cpu().numpy() - n4).max(), 0.0, 1e-7)
    put("feat_hl", np.abs(gh.cpu().numpy() - nh).max(), 0.0, 1e-6)
    # losses against the numpy versions
    x4 = (L.feat_p4(E["xpt"][jd_np], E["xeta"][jd_np], E["xphi"][jd_np]) - sc["p4_mean"]) / sc["p4_std"]
    xh = (L.feat_hl(E["xpt"][jd_np], E["xeta"][jd_np], E["xphi"][jd_np]) - sc["hl_mean"]) / sc["hl_std"]
    put("data_rows", np.abs(data["X4"][jd].cpu().numpy() - x4).max(), 0.0, 1e-12)
    dirs = L.slice_dirs(8, 100)
    ref = L.eval_block(L.prep_block(x4, xh, dirs, 1024), n4, nh)
    tdirs = torch.as_tensor(dirs, device=device)
    terms = loss_terms(data, tip, data["res_true"][tip], jd, list(TERMS), dirs=tdirs)
    put("swd", float(terms["swd"]) / ref["swd100"], 1.0, 1e-6)
    put("mmd", float(terms["mmd"]) - ref["mmd"], 0.0, 1e-6)
    put("energy", float(terms["energy"]) - ref["energy"], 0.0, 1e-6)
    put("w1_hl", float(terms["w1_hl"]) / ref["w1_sum"], 1.0, 1e-6)
    put("w1_m", float(terms["w1_m"]) / ref["w1_m"], 1.0, 1e-6)
    put("swd1", float(terms["swd1"]) / float(np.abs(np.sort(n4 @ dirs.T, axis=0) - L.sorted_proj(x4, dirs)).mean()), 1.0, 1e-9)
    cref = L.cost_terms(E["tpt"][ip], E["teta"][ip], E["tphi"][ip], E["xpt"][ip], E["xeta"][ip], E["xphi"][ip],
                        sc["p4_std"])
    for k in L.COSTS:
        put(k, float(terms[k]) / cref[k], 1.0, 1e-6)
    # the anchor statistics.  (a) torch against numpy.  (b) batches drawn from a pool, target = the mean of
    # that pool: the two-half product has expectation 0, the square of one batch mean has expectation 1.
    xm = L.feat_hl(E["xpt"][ip], E["xeta"][ip], E["xphi"][ip])[:, 0]
    af = anchor_feats(xm, E["xeta"][ip], E["xphi"][ip])
    tm = gh[:, 0] * data["sc"]["hl_std"][0] + data["sc"]["hl_mean"][0]
    put("anc_feats", np.abs(t_anchor_feats(tm, eta, phi).cpu().numpy() - af).max(), 0.0, 1e-6)
    pool = torch.as_tensor(af, device=device)
    tp, vp = pool.mean(dim=0), pool.var(dim=0, unbiased=False)
    live = vp > 0.0
    rga = torch.Generator().manual_seed(23)
    two, one = [], []
    for _ in range(400):
        rows = pool[torch.randint(0, pool.shape[0], (512,), generator=rga).to(device)]
        two.append(float(t_anchor(rows, tp, vp)))
        one.append(float((((rows.mean(dim=0) - tp) ** 2)[live] * 512 / vp[live]).mean()))
    put("anc_unbiased", np.mean(two) / (np.std(two) / 20.0), 0.0, 4.0)
    put("anc_naive", np.mean(one), 1.0, 0.1)
    # the five-parameter family
    fam = Generator("fam5").to(device)
    eps = torch.zeros(2000, N_NOISE, device=device)
    r0 = fam(data, tip, eps, 1)[..., 0] * R_SCALE[0]
    put("fam5_zero", (r0.detach() - data["kr"][tip][:, :, 1]).abs().max(), 0.0, 1e-12)
    kw = {"a": [1.0e-3, -2.0e-3], "kappa": [0.05, -0.1], "c": [1.0e-3, 2.0e-3], "s": [-1.0e-3, 5.0e-4],
          "d": [2.0e-3, -1.0e-3]}
    set_theta(fam, kw)
    r1 = (fam(data, tip, eps, 2)[..., 0] * R_SCALE[0]).detach().cpu().numpy()
    q = np.stack([np.ones(ip.size), -np.ones(ip.size)], axis=1)
    ref_r = L.layer_residual(aux["kr"][ip][:, :, 2].astype(np.float64), aux["center"][ip], q, E["tpt"][ip],
                             E["teta"][ip], E["tphi"][ip], kw)
    put("fam5_formula", np.abs(r1 - ref_r).max(), 0.0, 1e-9)
    put("fam5_theta", theta_of(fam)["kappa"][1], -0.1, 1e-12)
    # the energy score
    x = data["res_true"][tip]
    put("es_zero", float(energy_score(x, x, x)), 0.0, 1e-5)

    def draws(scale):
        c = (data["center"][tip] / R_SCALE[0]).unsqueeze(2)
        out_ = []
        for k in (0, 1):
            g = torch.stack([data["kr"][tip][:, :, k] / R_SCALE[0], data["kde"][tip][:, :, k] / R_SCALE[1],
                             data["kdp"][tip][:, :, k] / R_SCALE[2]], dim=2)
            g[..., :1] = c + scale * (g[..., :1] - c)
            out_.append(g)
        return out_
    es = [float(energy_score(*draws(s), x)) for s in (0.5, 1.0, 2.0)]
    put("es_proper", float(es[1] < es[0] and es[1] < es[2]), 1.0, 0.0)
    # gradients against finite differences
    base = data["res_true"][tip]
    shift = torch.zeros(1, device=device, dtype=DT, requires_grad=True)

    def f(a, name):
        res = torch.cat([base[..., :1] + a / R_SCALE[0], base[..., 1:]], dim=-1)
        return loss_terms(data, tip, res, jd, [name], dirs=tdirs)[name]
    # The Wasserstein terms are piecewise smooth, so a finite difference can straddle a kink;
    # the smallest disagreement over three step sizes is taken.
    worst = 0.0
    for name in ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_lnpt", "cost_p4", "anc"):
        a0 = torch.full((1,), 3.0e-3, device=device, dtype=DT, requires_grad=True)
        g = torch.autograd.grad(f(a0, name), a0)[0].item()
        best = float("inf")
        for h in (1.0e-6, 1.0e-7, 1.0e-8):
            fd = (f(a0.detach() + h, name).item() - f(a0.detach() - h, name).item()) / (2.0 * h)
            best = min(best, abs(g - fd) / max(abs(fd), 1e-12))
        out["grad_fd_" + name] = [float(best), 0.0, 1e-4, bool(best <= 1e-4)]
        worst = max(worst, best)
    put("grad_fd", worst, 0.0, 1e-4)
    # a change of scale of two per cent is seen by the anchor term
    seen = (f(torch.full((1,), 2.0e-2, device=device, dtype=DT), "anc").item()
            - f(torch.zeros(1, device=device, dtype=DT), "anc").item())
    out["anc_sees_scale"] = [float(seen), 3.0, 0.0, bool(seen > 3.0)]
    # one short training of each mode must lower its loss; the start is 20 per cent off in scale.
    # The loss of single batches is noisy on real events, so the first and last ten steps are averaged;
    # the unpaired run uses the one-dimensional distances, which respond to a change of scale.
    for mode, terms_ in (("paired", {}), ("unpaired", {"w1_hl": 1.0})):
        gen = build("mlp_s", 5)
        with torch.no_grad():
            gen.net.head.bias[0], gen.net.head.bias[3] = 10.0, 10.0
        h = train(gen, data, {"mode": mode, "terms": terms_, "n_dirs": 64, "steps": 300, "batch": 1024,
                              "lr": 5.0e-3, "seed": 5, "every": 1})
        put("train_" + mode, float(np.mean([r[1] for r in h[-10:]]) / np.mean([r[1] for r in h[:10]])), 0.0, 0.5)
    # identical generated rows.  The family has no noise of its own, so an event that is drawn twice into
    # a batch gives the same row twice.  (a) rows of small integers, where the squared distance of the
    # two copies is exactly 0 on every machine: the derivatives of both kernel terms must be finite;
    # (b) a batch of the family with 24 events repeated: every term keeps a finite derivative, and the
    # energy distance has the derivative of the same batch with the repeated pairs taken out by hand;
    # (c) a few training steps of the family with every term, and paired: nothing becomes non-finite.
    rg = torch.Generator().manual_seed(11)
    gi = torch.randint(-3, 4, (64, 8), generator=rg).to(DT).to(device)
    gi[1] = gi[0]
    xi = torch.randn(64, 8, generator=rg, dtype=DT).to(device)
    sca = torch.ones(1, dtype=DT, device=device, requires_grad=True)
    gd = [torch.autograd.grad(v, sca, retain_graph=True)[0] for v in t_mmd_energy(gi * sca, xi)]
    put("dup_exact", float(all(bool(torch.isfinite(g).all()) for g in gd)), 1.0, 0.0)
    tdup = torch.cat([tip[:1000], tip[:24]])
    jd2 = torch.arange(1024, device=device)
    fam2 = Generator("fam5").to(device)
    set_theta(fam2, kw)
    fin = True
    for name in TERMS:
        v = loss_terms(data, tdup, fam2(data, tdup, None, 0), jd2, [name], dirs=tdirs)[name]
        g = torch.autograd.grad(v, fam2.theta, allow_unused=True)[0] if v.requires_grad else None
        fin = fin and bool(torch.isfinite(v)) and (g is None or bool(torch.isfinite(g).all()))
        if name == "energy":
            g_en = g
    put("dup_finite", float(fin), 1.0, 0.0)
    g4d = t_feats(*reco_from(data, tdup, fam2(data, tdup, None, 0)), data["sc"])[0]
    same = tdup[:, None] == tdup[None, :]
    dsq = t_sqdist(g4d, g4d)
    dist = torch.sqrt(torch.where(same, torch.ones_like(dsq), dsq)) * (~same)
    ref = 2.0 * torch.sqrt(t_sqdist(g4d, data["X4"][jd2]) + 1e-30).mean() - dist.sum() / (1024 * 1023)
    g_ref = torch.autograd.grad(ref, fam2.theta)[0]
    ok_en = g_en is not None and bool(torch.isfinite(g_en).all())
    put("dup_energy_grad", float((g_en - g_ref).abs().max() / g_ref.abs().max()) if ok_en else 1.0, 0.0, 1e-6)
    fin = True
    for name in ("swd", "swd1", "mmd", "energy", "w1_hl", "w1_m", "cost_lnpt", "cost_p4", "anc", "paired"):
        gen = Generator("fam5")
        set_theta(gen, kw)
        cfg = {"mode": "paired"} if name == "paired" else {"mode": "unpaired", "terms": {name: 1.0}}
        cfg.update({"n_dirs": 64, "steps": 6, "batch": 1024, "lr": 0.02, "seed": 7, "every": 1})
        try:
            train(gen, data, cfg)
            ok = bool(torch.isfinite(gen.theta).all())
        except RuntimeError:
            ok = False
        out["train_fam5_" + name] = [float(ok), 1.0, 0.0, ok]
        fin = fin and ok
    put("train_fam5", float(fin), 1.0, 0.0)
    put("n_params_mlp_m", n_params(Generator("mlp_m")), 35718, 0.5)
    flow_items(put, data, device)
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


def run_line(tag, hist, sc, theta=None):
    """One or two lines of text with the readings of one training run (sc: output of score)."""
    te = sc["test"]
    s = "%s | steps %d loss %.5g -> %.5g | test: width_ratio %.4f med_shift %.4f disp %.3f corr_pm %.4f " \
        "mass_width_ratio %.4f mass_shift %.2e" % (tag, hist[-1][0] + 1, hist[0][1], hist[-1][1], te["width_ratio"],
                                                   te["med_shift"], te["disp"], te["corr_pm"],
                                                   te["mass_width_ratio"], te["mass_shift"])
    s += " | barrel/endcap width_ratio pos %.3f %.3f neg %.3f %.3f" % (
        te["width_ratio_pos_bar"], te["width_ratio_pos_end"], te["width_ratio_neg_bar"], te["width_ratio_neg_end"])
    if "blocks" in sc:
        s += "\n   " + L.cand_line("blocks", sc["blocks"])
    if theta is not None:
        s += "\n   theta " + " ".join("%s %.3e %.3e" % (k, v[0], v[1]) for k, v in theta.items())
    return s
