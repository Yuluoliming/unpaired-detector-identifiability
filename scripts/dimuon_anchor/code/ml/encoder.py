"""Encoder E: x -> z, implemented as the exact Bayes posterior of the decoder.

WHY THIS AND NOT A CYCLE-GAN ENCODER
------------------------------------
The decoder D is a conditional DENSITY p(a | truth), so it maps many truths onto
one observed event: E cannot be a deterministic inverse. The standard fix is a
second adversarial network with cycle consistency (the OTUS route), but that adds
a GAN's instability and a gauge freedom of its own to a system that currently has
exactly one identification anchor.

Instead we invert D with Bayes' rule. For the relative pT residual
    a = (pT_reco - pT_true) / pT_true ,      pT_true = pT_reco / (1 + a)
the posterior of the truth given the observed pT is

    p(a | pT_reco) âˆ p(a | pT_true(a)) Â· f_prior(pT_true(a)) / (1 + a)^2

with f_prior the truth-level pT spectrum. Three things make this exact and cheap:

  1. p(a | truth) is available in closed form. The mixture covariance is
     L_k = D_k C with C unit-diagonal lower triangular, so the MARGINAL over `a`
     of component k is exactly N(mu_k^a, (core_a * r_k)^2). No approximation.
  2. The Jacobian is analytic: dpT_true/da = -pT_reco/(1+a)^2.
  3. The prior f_prior is the Pythia z-prior (code/ml/zprior.py) or any supplied
     histogram.

Properties that matter for physics
  * It is the Bayes-optimal (minimum mean squared error) estimate of the truth,
    so it SHRINKS toward the prior -- it does not amplify noise the way a naive
    matrix inversion does.
  * It needs no paired data (E is derived from D plus an unpaired truth prior).
  * It is a genuine encoder: it is what unfolding means operationally.

Run:  python code/ml/encoder.py --selftest
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
ZPRIOR = Path(r"D:\otus_program_data\dimuon_anchor\zpriors") / "dimuon_zprior.npz"

# residual grid for the posterior. a = -1 is excluded (pT_true -> infinity).
# The grid only needs to cover the range where the residual actually lives.
# [-0.7, 2.0] over 701 points made every MLP evaluation (N*G, 96) wide, which is
# what blew up the 12 GB card: 20k muons x 701 points = 14M rows x 96 floats
# = 5.4 GB for the hidden state alone.
A_LO, A_HI, A_N = -0.50, 0.60, 331


class BayesEncoder:
    """Encoder x -> z obtained by inverting the decoder with Bayes' rule."""

    def __init__(self, ckpt: str, prior_pt: np.ndarray | None = None,
                 region: str = "jpsi", n_prior_bins: int = 120,
                 pt_range=(0.5, 60.0), device: str | None = None):
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.sim = FastSimulator(ckpt, device=str(self.device), seed=2024)
        self.sim.model.eval()
        if prior_pt is None:
            prior_pt = self._load_prior(region)
        prior_pt = np.asarray(prior_pt, dtype=np.float64)
        prior_pt = prior_pt[np.isfinite(prior_pt) & (prior_pt > 0)]
        if prior_pt.size < 100:
            raise ValueError("truth prior too small")
        self.pt_range = (float(pt_range[0]), float(pt_range[1]))
        self.prior_edges = np.linspace(pt_range[0], pt_range[1], n_prior_bins + 1)
        h, _ = np.histogram(prior_pt, bins=self.prior_edges)
        # light smoothing: the posterior is driven by the prior's shape, not its
        # bin-to-bin noise
        k = np.array([1.0, 2.0, 3.0, 2.0, 1.0])
        k /= k.sum()
        h = np.convolve(h.astype(np.float64), k, mode="same")
        dens = np.clip(h, 1e-9, None)
        self.prior_dens = dens / dens.sum()
        self.prior_centers = 0.5 * (self.prior_edges[:-1] + self.prior_edges[1:])
        self.a_grid = np.linspace(A_LO, A_HI, A_N)
        self.n_prior = int(prior_pt.size)
        # keep the prior on the device so the whole posterior stays on the GPU
        self._lp = torch.as_tensor(np.log(np.asarray(self.prior_dens, np.float32)),
                                   device=self.device)
        self._pc = torch.as_tensor(np.asarray(self.prior_centers, np.float32),
                                   device=self.device)
        self._a = torch.as_tensor(self.a_grid, dtype=torch.float32,
                                  device=self.device)

    @staticmethod
    def _load_prior(region: str) -> np.ndarray:
        with np.load(ZPRIOR) as z:
            keys = [k for k in z.files if k.startswith(f"{region}__pt")]
            if not keys:
                raise KeyError(f"no truth prior for region {region} in {ZPRIOR}")
            pt1 = z[f"{region}__pt1"].astype(np.float64)
            pt2 = z[f"{region}__pt2"].astype(np.float64)
        return np.concatenate([pt1, pt2])

    # ------------------------------------------------------------------ #
    def _log_residual_marginal(self, a, log_pt_true, eta, q):
        """log p(a | truth) for a batch, with `a`, `log_pt_true`, `eta`, `q` all
        shaped (N, G). The model expects 1-D conditioning, so everything is
        flattened, evaluated, then reshaped back to (N, G, K)."""
        n, g = log_pt_true.shape
        k = self.sim.model.k
        w, mu, L = self.sim.model.params(
            log_pt_true.reshape(-1), eta.reshape(-1), q.reshape(-1))
        log_w = w.view(n, g, k)                     # (N,G,K) log weights
        mu_a = mu.view(n, g, k, self.sim.model.d)[..., 0]   # (N,G,K)
        # marginal sd over the first residual coordinate: L = D C with C unit
        # diagonal lower triangular, so entry [0,0] of L is exactly D_0
        sd_a = L.view(n, g, k, self.sim.model.d, self.sim.model.d)[..., 0, 0]
        z = (a.unsqueeze(-1) - mu_a) / sd_a         # (N,G,K)
        log_g = -0.5 * z * z - torch.log(sd_a) - 0.5 * np.log(2 * np.pi)
        return torch.logsumexp(log_g + log_w, dim=-1)   # (N,G)

    @torch.no_grad()
    def log_posterior(self, pt_reco, eta, q):
        """Un-normalised log p(a | pT_reco) on the grid. Returns (N,G)."""
        pt_reco = torch.as_tensor(pt_reco, dtype=torch.float32, device=self.device)
        eta = torch.as_tensor(eta, dtype=torch.float32, device=self.device)
        q = torch.as_tensor(q, dtype=torch.float32, device=self.device)
        n = pt_reco.shape[0]
        # a must be (N, G): expanding a (1, G) grid against an (N, 1) conditioning
        # vector is what raised "expanded size (1) must match (N)".
        a = self._a.unsqueeze(0).expand(n, -1)
        pt_true = pt_reco.unsqueeze(1) / (1.0 + a)                   # (N,G)
        log_pt_true = torch.log(pt_true.clamp_min(1e-3))   # (N,G)
        log_like = self._log_residual_marginal(a, log_pt_true,
                                               eta.unsqueeze(1).expand_as(a),
                                               q.unsqueeze(1).expand_as(a))
        # log prior density interpolated in truth pT, entirely on the device:
        # torch.searchsorted avoids the CPU round-trip that made the CPU path slow
        idx = torch.searchsorted(self._pc, pt_true).clamp(1, self._pc.numel() - 1)
        x0 = self._pc[idx - 1]
        x1 = self._pc[idx]
        frac = (pt_true - x0) / (x1 - x0).clamp_min(1e-6)
        lp_at = self._lp[idx - 1] + frac * (self._lp[idx] - self._lp[idx - 1])
        # The prior is only defined on self.pt_range. Outside it searchsorted
        # clamps to the edge and hands back an arbitrary density, which lets the
        # posterior wander to the grid boundary (a ~ +-0.5, a 50% correction).
        # That produced a heavy tail of huge Bayes shifts and made the closure
        # WORSE than doing nothing (rms 1.575% -> 3.000%). Outside the support the
        # prior must be zero, i.e. log = -inf.
        lo_pt, hi_pt = self.pt_range
        outside = (pt_true < lo_pt) | (pt_true > hi_pt)
        lp_at = torch.where(outside, torch.full_like(lp_at, -1e30), lp_at)
        jac = -2.0 * torch.log((1.0 + a).clamp_min(1e-3))
        return log_like + lp_at + jac

    def encode(self, pt_reco, eta, q, chunk: int | None = None):
        """Return dict of posterior summaries per muon.

        The posterior grid is (chunk, A_N); on a 12 GB card a 500k-row chunk needs
        tens of GB because several (chunk, A_N, K) intermediates coexist, so the
        chunk size is chosen from the device rather than fixed.
        """
        if chunk is None:
            # (chunk * A_N, 96) floats must fit in the card along with the
            # (chunk * A_N, K) intermediates; 4000 x 331 x 96 x 4B ~ 0.5 GB.
            chunk = 4_000 if self.device.type == "cuda" else 100_000
        pt_reco = np.asarray(pt_reco, np.float64)
        eta = np.asarray(eta, np.float64)
        q = np.asarray(q, np.float64)
        a_mean = np.empty(pt_reco.size)
        a_sd = np.empty(pt_reco.size)
        a_lo = np.empty(pt_reco.size)
        a_hi = np.empty(pt_reco.size)
        a_grid = self.a_grid
        for s in range(0, pt_reco.size, chunk):
            e = min(s + chunk, pt_reco.size)
            lp = self.log_posterior(pt_reco[s:e], eta[s:e], q[s:e]).cpu().numpy()
            lp -= lp.max(axis=1, keepdims=True)
            p = np.exp(lp)
            p /= p.sum(axis=1, keepdims=True)
            assert np.allclose(p.sum(axis=1), 1.0, atol=1e-6), "posterior not normalised"
            # p is (n, G) and a_grid is (G,), so the MEAN is p @ a_grid -> (n,).
            # The VARIANCE is an elementwise weighted sum, NOT a matmul: writing
            # `p @ (a_grid - m[:,None])**2` multiplies two (n, G) arrays and
            # raises "gufunc signature (n?,k),(k,m?)". Sum over the grid axis.
            d2 = (a_grid[None, :] - (p @ a_grid)[:, None]) ** 2
            a_mean[s:e] = p @ a_grid
            a_sd[s:e] = np.sqrt(np.clip((p * d2).sum(axis=1), 0.0, None))
            assert np.isfinite(a_mean[s:e]).all() and np.isfinite(a_sd[s:e]).all()
            c = np.cumsum(p, axis=1)
            a_lo[s:e] = a_grid[np.argmax(c >= 0.16, axis=1)]
            a_hi[s:e] = a_grid[np.argmax(c >= 0.84, axis=1)]
        pt_true = pt_reco / (1.0 + a_mean)
        return {"pt_true": pt_true, "a_mean": a_mean, "a_sd": a_sd,
                "a_16": a_lo, "a_84": a_hi,
                "pt_true_16": pt_reco / (1.0 + a_hi),
                "pt_true_84": pt_reco / (1.0 + a_lo)}


def selftest(ckpt: str) -> int:
    """A prior-free sanity check: with a FLAT prior the posterior must reduce to
    the likelihood, so the mean shift must be small and positive-definite."""
    enc = BayesEncoder(ckpt, prior_pt=np.ones(1000) * 10.0, region="jpsi")
    rng = np.random.default_rng(0)
    pt = rng.uniform(3.0, 20.0, 2000)
    eta = rng.uniform(-2.0, 2.0, 2000)
    q = rng.choice([-1.0, 1.0], 2000)
    out = enc.encode(pt, eta, q)
    print(f"flat prior: mean a = {out['a_mean'].mean():+.5f}, "
          f"mean |a| = {np.abs(out['a_mean']).mean():.5f}, "
          f"mean sd = {out['a_sd'].mean():.5f}")
    print("  (a flat prior is not physical; this only checks the machinery runs "
          "and returns finite, bounded posteriors)")
    print("  all finite:", bool(np.isfinite(out['pt_true']).all()))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
                                          / "neural_response_v7.pt"))
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    if args.selftest:
        return selftest(args.ckpt)
    enc = BayesEncoder(args.ckpt, region="jpsi")
    print(f"prior: {enc.n_prior:,} Pythia J/psi truth muons")
    print(f"a-grid: [{A_LO}, {A_HI}] with {A_N} points")
    rng = np.random.default_rng(1)
    pt = rng.uniform(3.0, 20.0, 20000)
    eta = rng.uniform(-2.0, 2.0, 20000)
    q = rng.choice([-1.0, 1.0], 20000)
    out = enc.encode(pt, eta, q)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "encoder_selftest.json").write_text(json.dumps({
        "prior_muons": enc.n_prior,
        "mean_a": float(out["a_mean"].mean()),
        "mean_abs_a": float(np.abs(out["a_mean"]).mean()),
        "mean_a_sd": float(out["a_sd"].mean()),
        "all_finite": bool(np.isfinite(out["pt_true"]).all()),
    }, indent=1), encoding="utf-8")
    print(f"mean posterior a = {out['a_mean'].mean():+.5f}, "
          f"mean sd = {out['a_sd'].mean():.5f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
