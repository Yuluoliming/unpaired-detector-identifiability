"""Neural detector response R(residuals | truth kinematics).

WHY A NETWORK, NOT A 5-PARAMETER FAMILY
---------------------------------------
The parameterised `dimuon_anchor.DetectorConfig` family provably cannot fit the
measured anchor table: least-squares residuals reach +23.5% and the per-|eta|
ratios span 0.43-0.75 (docs/anchoring/01_reconciliation.md). That is a capacity
limit of a 5-parameter family, not a physics statement.

WHY A SCALE LADDER, NOT FREE COMPONENT SCALES
---------------------------------------------
An earlier version let every mixture component choose its own absolute scale,
bounded only at 10% relative. Per-bin validation then showed the simulator was
2.7x too wide at high |eta| (ratio/sqrt2 = 1.89 at |eta| 1.8-2.4) while the
core-width objective reported agreement, because a Gaussian-weighted core width
cannot see a 4x-core tail sitting on top of a 2.5% core.

The fix is a change of parameterisation, not a tighter bound: the mixture becomes
a **Gaussian scale mixture**
    sigma_k(x) = sigma_core(x) * r_k ,   r = (1.0, 2.2, 5.0)
so the model must decide the core width and can only express tails as bounded,
interpretable multiples of it. Tails are therefore limited to a stated physical
prior instead of being an unconstrained escape route for the optimiser.

COORDINATES (frozen, matches INTERFACES 3)
-----------------------------------------
  a = (pT_reco - pT_true) / pT_true
  b = eta_reco - eta_true
  c = wrap(phi_reco - phi_true)
conditioned on x = (log pT_true, eta_true, q_true).

WHY WE DO **NOT** TRAIN THIS WITH A HETEROSCEDASTIC NLL
------------------------------------------------------
Our response is heteroscedastic by construction. 2203.09168 p.1 shows
gradient-based heteroscedastic Gaussian NLL yields "very poor but stable"
parameter estimates; 2212.09184 p.1 adds "suboptimal mean and uncalibrated
variance" and proposes two fixes (scale the mean gradient by Sigma; stop-gradient
the variance gradient into shared parameters), plus beta-NLL with beta = 0.5.
We sidestep the hazard: this module is fitted by matching measured resonance
anchor moments (src/dimuon_anchor/fit_anchors.py), not by per-sample NLL. If a likelihood
stage is added later, apply 2212.09184 first.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn

# Ladder chosen from src/dimuon_anchor/estimator_consistency.py: with r <= 1.5 the
# training statistic and the fit-based acceptance statistic agree within
# ~3% for any tail weight up to 0.12. r = (1, 2.2, 5) was OUTSIDE that
# admissible region and biased the two estimators apart by 6-15%.
DEFAULT_LADDER = None   # None means "derive from n_components"


class NeuralResponse(nn.Module):
    """Conditional 3-D Gaussian scale mixture over (a, b, c).

    Parameters
    ----------
    n_components : must equal len(scale_ladder)
    hidden, n_layers : conditioning MLP geometry
    sig_hi : upper bound of the CORE scale per dimension
    """

    def __init__(self, n_components=None, hidden: int = 96, n_layers: int = 3,
                 sig_hi=(0.35, 0.35, 0.35), scale_ladder=DEFAULT_LADDER,
                 common_dim: int = 0, common_hidden: int = 32,
                 common_max=(0.02, 0.01, 0.01)):
        super().__init__()
        self.d = 3
        self.hidden = hidden
        self.common_dim = int(common_dim)
        self.common_hidden = int(common_hidden)
        if scale_ladder is None:
            # derive the ladder from the requested count, so n_components is meaningful
            # everywhere a loader infers it from a checkpoint
            k_req = int(n_components) if n_components else 2
            scale_ladder = tuple(1.0 + 0.5 * i for i in range(max(1, k_req)))
        ladder = torch.as_tensor(scale_ladder, dtype=torch.float32)
        self.k = int(ladder.numel())
        if n_components is not None and int(n_components) != self.k:
            raise ValueError(
                f"n_components={n_components} disagrees with len(scale_ladder)={self.k}")


        layers: list[nn.Module] = []
        in_dim = 4  # [log pT / 5, eta, |eta|, q]
        for _ in range(n_layers):
            layers += [nn.Linear(in_dim, hidden), nn.SiLU()]
            in_dim = hidden
        self.trunk = nn.Sequential(*layers)

        self.head_w = nn.Linear(hidden, self.k)        # tail component weights
        self.head_ftail = nn.Linear(hidden, 1)         # total tail fraction gate
        self.head_mu = nn.Linear(hidden, self.k * self.d)  # component means
        self.head_core = nn.Linear(hidden, self.d)     # ONE core scale per event
        self.head_off = nn.Linear(hidden, 3)           # unit-diag correlation factors

        # Minimal pair-level common mode: a shared additive offset on (a,b,c).
        # The per-muon trunk is deliberately unchanged, so an existing
        # checkpoint can be loaded and only the common-mode head trained.
        if self.common_dim > 0:
            self.common_net = nn.Sequential(
                nn.Linear(10, self.common_hidden), nn.SiLU(),
                nn.Linear(self.common_hidden, 2 * self.common_dim))
            self.register_buffer(
                "common_max",
                torch.tensor(list(common_max)[:self.common_dim], dtype=torch.float32))
            with torch.no_grad():
                self.common_net[-1].weight.zero_()
                self.common_net[-1].bias[: self.common_dim].zero_()
                self.common_net[-1].bias[self.common_dim:].fill_(-4.0)
        else:
            self.common_net = None
            # Plain attribute, not a buffer: old checkpoints have no such key,
            # so keeping it out of state_dict preserves strict loading.
            self.common_max = torch.zeros(0)

        # BOUNDED REPARAMETERISATION: NaN is made unreachable, not just unlikely
        self.register_buffer("mu_max", torch.tensor([1.0, 0.6, 0.6]))
        self.register_buffer("sig_lo", torch.tensor([2e-4, 1e-6, 1e-6]))
        self.register_buffer("sig_hi", torch.tensor(list(sig_hi), dtype=torch.float32))
        self.register_buffer("scale_ladder", ladder)
        self.register_buffer("sig_init", torch.tensor([1.2e-2, 1.0e-4, 1.5e-4]))
        # Total weight allowed in the non-core (tail) components. This is a
        # PRIOR, not a data-derived constraint: the tails are not identifiable
        # from these anchors (see docs/ml/01_simulator_validation.md), so without
        # a cap the optimiser satisfies the core-width objective by moving weight
        # into the tail instead of widening the core -- which is exactly the
        # failure per-bin validation caught (ratio/sqrt2 = 2.25 at high |eta|).
        self.register_buffer("f_tail_max", torch.tensor(0.12))

        nn.init.zeros_(self.head_mu.weight)
        nn.init.zeros_(self.head_mu.bias)
        nn.init.zeros_(self.head_w.weight)
        nn.init.zeros_(self.head_w.bias)
        nn.init.zeros_(self.head_off.weight)
        nn.init.zeros_(self.head_off.bias)
        with torch.no_grad():
            lo, hi = self.sig_lo, self.sig_hi
            frac = ((self.sig_init - lo) / (hi - lo)).clamp(1e-4, 1 - 1e-4)
            raw = torch.log(frac / (1 - frac))
            nn.init.zeros_(self.head_core.weight)
            self.head_core.bias.copy_(raw)

    # ------------------------------------------------------------------ #
    def condition(self, log_pt, eta, q):
        feat = torch.stack([log_pt / 5.0, eta, eta.abs(), q], dim=-1)
        return self.trunk(feat)

    def params(self, log_pt, eta, q):
        h = self.condition(log_pt, eta, q)
        n = h.shape[0]
        # mixture weights: the core component takes 1 - f_tail, and f_tail is
        # capped by the prior so the tail cannot absorb the observed width
        tail_logits = self.head_w(h)[:, : self.k - 1]
        f_tail = self.f_tail_max * torch.sigmoid(self.head_ftail(h))      # (N,1)
        if self.k > 1:
            tail_w = f_tail * torch.softmax(tail_logits, dim=-1)
            w_lin = torch.cat([1.0 - f_tail, tail_w], dim=-1)
        else:
            w_lin = torch.ones(n, 1, dtype=h.dtype, device=h.device)
        w = torch.log(w_lin.clamp_min(1e-12))
        mu_raw = self.head_mu(h).view(n, self.k, self.d)
        mu = self.mu_max * torch.tanh(mu_raw / self.mu_max)           # bounded
        core = self.sig_lo + (self.sig_hi - self.sig_lo) * torch.sigmoid(
            self.head_core(h))                                        # (N,3)
        off = 0.9 * torch.tanh(self.head_off(h))                      # (N,3)
        # correlation factor C: lower triangular with unit diagonal
        C = torch.eye(self.d, dtype=h.dtype, device=h.device).expand(n, self.d, self.d).clone()
        idx = torch.tril_indices(self.d, self.d, offset=-1)
        C[:, idx[0], idx[1]] = off
        # L_k = diag(core * r_k) @ C  -> covariance = D C C^T D (positive definite)
        d = core.unsqueeze(1) * self.scale_ladder.view(1, self.k, 1)  # (N,K,3)
        L = d.unsqueeze(-1) * C.unsqueeze(1)                          # (N,K,3,3)
        return w, mu, L

    # ------------------------------------------------------------------ #
    # Minimal pair-level common mode.  The shared offset is sampled from a
    # small network conditioned on both muons; the per-muon density above is
    # unchanged, so a v26 checkpoint can be loaded and only this head trained.
    def common_features(self, log_pt1, eta1, q1, log_pt2, eta2, q2):
        return torch.stack([
            log_pt1 / 5.0, eta1, eta1.abs(), q1,
            log_pt2 / 5.0, eta2, eta2.abs(), q2,
            eta1 - eta2, log_pt1 - log_pt2,
        ], dim=-1)

    def common_params(self, log_pt1, eta1, q1, log_pt2, eta2, q2):
        if self.common_dim == 0:
            return None, None
        h = self.common_net(self.common_features(
            log_pt1, eta1, q1, log_pt2, eta2, q2))
        mu_raw = h[:, : self.common_dim]
        log_sig = h[:, self.common_dim:].clamp(-8.0, -2.0)
        mu = self.common_max * torch.tanh(mu_raw / self.common_max)
        return mu, log_sig

    def sample_common(self, log_pt1, eta1, q1, log_pt2, eta2, q2,
                      generator=None):
        mu, log_sig = self.common_params(
            log_pt1, eta1, q1, log_pt2, eta2, q2)
        if mu is None:
            return None
        eps = torch.randn(mu.shape, dtype=mu.dtype, device=mu.device,
                          generator=generator)
        c = mu + torch.exp(log_sig) * eps
        return self.common_max * torch.tanh(c / self.common_max)

    def sample_pair(self, log_pt1, eta1, q1, log_pt2, eta2, q2,
                    generator=None):
        """Sample both muons with one shared common-mode offset."""
        abc1, _ = self.sample(log_pt1, eta1, q1, generator=generator)
        abc2, _ = self.sample(log_pt2, eta2, q2, generator=generator)
        if self.common_dim == 0:
            return abc1, abc2, None
        c = self.sample_common(log_pt1, eta1, q1, log_pt2, eta2, q2,
                               generator=generator)
        return abc1 + c, abc2 + c, c

    def sample(self, log_pt, eta, q, generator=None):
        w, mu, L = self.params(log_pt, eta, q)
        n = log_pt.shape[0]
        # torch.distributions.Categorical.sample() ignores the generator and uses
        # the global RNG, which made results vary between identical runs (an
        # Upsilon pass count of 7 vs 6 on the SAME checkpoint). multinomial
        # honours the generator, so the whole pipeline becomes reproducible.
        comp = torch.multinomial(torch.exp(w), 1, generator=generator).squeeze(-1)
        eps = torch.randn(n, self.d, dtype=mu.dtype, device=mu.device, generator=generator)
        sel_mu = mu[torch.arange(n), comp]
        sel_L = L[torch.arange(n), comp]
        return sel_mu + torch.bmm(sel_L, eps.unsqueeze(-1)).squeeze(-1), comp

    def log_prob(self, abc, log_pt, eta, q):
        """log p(abc | log_pt, eta, q) for a mixture of K full Gaussians.

        The RHS of the triangular solve must be batched as (N, K, 3, 1); passing a
        transposed (N, 3, K) fails, which is what the previous version did. It was
        never called by the trainer, so the defect survived until the importance
        sampling needed a likelihood.
        """
        w, mu, L = self.params(log_pt, eta, q)
        d = (abc.unsqueeze(1) - mu).unsqueeze(-1)          # (N, K, 3, 1)
        sol = torch.linalg.solve_triangular(L, d, upper=False).squeeze(-1)
        logdet = torch.log(torch.diagonal(L, dim1=-2, dim2=-1)).sum(-1)   # (N, K)
        log_gauss = -0.5 * (sol ** 2).sum(-1) - logdet - 1.5 * math.log(2 * math.pi)
        return torch.logsumexp(w + log_gauss, dim=-1)

    def core_sigma(self, log_pt, eta, q):
        """The learned core scale per dimension (useful for interpretation)."""
        h = self.condition(log_pt, eta, q)
        return self.sig_lo + (self.sig_hi - self.sig_lo) * torch.sigmoid(
            self.head_core(h))


def wrap_torch(d):
    return (d + math.pi) % (2 * math.pi) - math.pi


def reco_fourvec(pt, eta, phi, a, b, c, mass=0.1056583755):
    """Apply residuals and return the reconstructed four-vector (differentiable)."""
    pt_r = pt * (1.0 + a)
    eta_r = eta + b
    phi_r = wrap_torch(phi + c)
    px = pt_r * torch.cos(phi_r)
    py = pt_r * torch.sin(phi_r)
    pz = pt_r * torch.sinh(eta_r)
    e = torch.sqrt(px * px + py * py + pz * pz + mass * mass)
    return px, py, pz, e


def dimuon_mass(px1, py1, pz1, e1, px2, py2, pz2, e2):
    px = px1 + px2
    py = py1 + py2
    pz = pz1 + pz2
    e = e1 + e2
    m2 = e * e - px * px - py * py - pz * pz
    return torch.sqrt(m2.clamp_min(1e-8))


def soft_core_sigma(m, m0, win_frac=0.03, iters=4, half_width=None):
    """Core width of a peak around m0, consistent with a Gaussian fit.

    BUG HISTORY (important -- read before changing this function)
    ------------------------------------------------------------
    The previous implementation iterated
        w = exp(-(m-mu)^2 / (2 s^2));  s^2 <- weighted variance with weight w
    For a pure Gaussian of width sigma the weighted variance is
        Var_w = sigma^2 s^2 / (sigma^2 + s^2),
    whose only fixed point is s = 0. So the iteration collapses towards zero and
    after 4 steps returns about HALF the true width: a pure N(0, 23.4 MeV)
    sample came out as 11.6 MeV while a Gaussian fit of the same sample returned
    23.3 MeV (src/dimuon_anchor/estimator_consistency.py, f_tail = 0 row).

    Every training run used that broken statistic as the target while the anchor
    was measured with a Gaussian fit, so the optimiser was forced to make the
    model roughly twice as wide as the data -- which is precisely the 1.2-2.4x
    excess that nine validation attempts kept reporting.

    Correct estimator
    -----------------
    A FIXED window h (not iterated), with the analytic de-bias that makes it
    exact for a Gaussian:
        V    = weighted variance with weight exp(-(m-m0)^2 / (2 h^2))
        sigma = sqrt(V * h^2 / (h^2 - V))
    """
    h = float(half_width) if half_width is not None else float(win_frac) * m0
    lo = 1e-4 * m0
    hi = 0.20 * m0
    h = min(max(h, lo * 4.0), hi * 4.0)
    mu0 = torch.as_tensor(float(m0), dtype=m.dtype, device=m.device)
    h_t = torch.as_tensor(h, dtype=m.dtype, device=m.device)
    wgt = torch.exp(-0.5 * ((m - mu0) / h_t) ** 2)
    wsum = wgt.sum()
    if not torch.isfinite(wsum) or wsum <= 0:
        return torch.as_tensor(hi, dtype=m.dtype, device=m.device), mu0
    mu = (wgt * m).sum() / wsum
    var = (wgt * (m - mu) ** 2).sum() / wsum
    # analytic de-bias: V = sigma^2 h^2/(sigma^2+h^2)  =>  sigma^2 = V h^2/(h^2-V)
    denom = (h_t * h_t - var).clamp_min(1e-18)
    sig = torch.sqrt((var * h_t * h_t / denom).clamp_min(1e-18))
    return sig.clamp(lo, hi), mu
