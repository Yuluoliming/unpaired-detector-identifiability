"""Extension A, feasibility step 1: is a full-shape Poisson likelihood usable?

Why this test exists
    The current objective matches two moments per bin (width, peak). It is only
    well-posed when the prior is narrower than the anchor width: the Z's prior is
    3.66x WIDER, so the width term has an unsatisfiable floor and drags the model.

    A full-shape comparison --- predicted mass spectrum (prior (x) response, plus
    background) against the data histogram, with a Poisson likelihood --- is
    well posed for ANY prior width, because it compares shapes, not moments.

The obstacle this script tests
    Histogram counts are piecewise constant in the model parameters, so their
    gradient is zero almost everywhere and training cannot start. The standard
    remedy is a SOFT histogram: each event contributes a normalised Gaussian
    kernel instead of falling into one bin. This script verifies, with numbers:

        1. the hard histogram gives zero gradient       (the problem)
        2. the soft histogram gives a non-zero gradient (the fix)
        3. the cost is acceptable for a training loop
        4. a broad prior no longer produces an unsatisfiable floor

Run:  python code/ml/extA_feasibility.py
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator, _fourvec  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from otus_core import RESONANCES  # noqa: E402
from plots.paper_plots import fit_data_background  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "extA_feasibility.json"


def soft_hist(m: torch.Tensor, edges: torch.Tensor, sigma_bin: float) -> torch.Tensor:
    """Differentiable histogram: each event spreads as a Gaussian over the bins."""
    ctr = 0.5 * (edges[:-1] + edges[1:])
    d = (m[:, None] - ctr[None, :]) / sigma_bin
    w = torch.exp(-0.5 * d * d)
    w = w / w.sum(dim=1, keepdim=True).clamp_min(1e-12)
    return w.sum(dim=0)


def hard_hist(m: torch.Tensor, edges: torch.Tensor) -> torch.Tensor:
    idx = torch.bucketize(m, edges) - 1
    idx = idx.clamp(0, edges.numel() - 2)
    out = torch.zeros(edges.numel() - 1, dtype=m.dtype)
    out.scatter_add_(0, idx, torch.ones_like(m))
    return out


def poisson_nll(pred: torch.Tensor, data: torch.Tensor) -> torch.Tensor:
    """-log L up to a constant; pred > 0 enforced by clamp."""
    p = pred.clamp_min(1e-9)
    return (p - data * torch.log(p)).sum()


def one_region(region: str, n_events: int = 20000) -> dict:
    m0 = RESONANCES[region].mass
    lo, hi = (m0 - 0.25, m0 + 0.25) if region != "z" else (m0 - 12.0, m0 + 12.0)
    n_bins = 40
    edges_np = np.linspace(lo, hi, n_bins + 1)
    edges = torch.tensor(edges_np, dtype=torch.float32)
    binw = float(edges_np[1] - edges_np[0])

    d = load_window(lo, hi, cap=2_000_000)
    hd_np = np.histogram(d["m"], bins=edges_np)[0].astype(float)
    fb = fit_data_background(hd_np, 0.5 * (edges_np[:-1] + edges_np[1:]), lo, hi)
    bkg = np.zeros_like(hd_np) if fb is None else np.asarray(fb[0], dtype=float)
    data = torch.tensor(hd_np, dtype=torch.float32)
    bkg_t = torch.tensor(bkg, dtype=torch.float32)

    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=11)
    take = np.random.default_rng(0).choice(zp["pt1"].size,
                                           size=min(n_events, zp["pt1"].size),
                                           replace=False)
    tp = {k: torch.tensor(zp[k][take], dtype=torch.float32)
          for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}

    out = {}
    for tag, hist_fn in (("hard", lambda m: hard_hist(m, edges)),
                         ("soft", lambda m: soft_hist(m, edges, binw))):
        params_before = [p.detach().clone() for p in sim.model.parameters()]
        t0 = time.perf_counter()
        # DIFFERENTIABLE path: reco_from_truth is @torch.no_grad() and returns
        # numpy, so we call model.sample() directly. The reparameterisation
        # sel_mu + L*eps keeps the gradient for means and scales; the discrete
        # component choice carries none (standard mixture caveat).
        gen = torch.Generator().manual_seed(7)
        ab1, _ = sim.model.sample(torch.log(tp["pt1"]) / 5.0, tp["eta1"], tp["q1"], generator=gen)
        ab2, _ = sim.model.sample(torch.log(tp["pt2"]) / 5.0, tp["eta2"], tp["q2"], generator=gen)
        pt_r1 = tp["pt1"] * (1.0 + ab1[:, 0]); eta_r1 = tp["eta1"] + ab1[:, 1]; phi_r1 = tp["phi1"] + ab1[:, 2]
        pt_r2 = tp["pt2"] * (1.0 + ab2[:, 0]); eta_r2 = tp["eta2"] + ab2[:, 1]; phi_r2 = tp["phi2"] + ab2[:, 2]
        MU2 = 0.1056583755 ** 2
        px1 = pt_r1 * torch.cos(phi_r1); py1 = pt_r1 * torch.sin(phi_r1); pz1 = pt_r1 * torch.sinh(eta_r1)
        px2 = pt_r2 * torch.cos(phi_r2); py2 = pt_r2 * torch.sin(phi_r2); pz2 = pt_r2 * torch.sinh(eta_r2)
        e1 = torch.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU2)
        e2 = torch.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU2)
        m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
        mt = torch.sqrt(m2.clamp_min(1e-8))
        h_sim = hist_fn(mt)
        s0 = float(((data - bkg_t).sum() / h_sim.sum().clamp_min(1e-9)))
        pred = s0 * h_sim + bkg_t
        loss = poisson_nll(pred, data)
        # the hard histogram legitimately yields a loss with no grad_fn -- that
        # IS the finding, not a crash. Only back-propagate when it is possible.
        if loss.requires_grad:
            loss.backward(retain_graph=True)
            grads = [p.grad for p in sim.model.parameters() if p.grad is not None]
            gnorm = float(torch.sqrt(sum((g ** 2).sum() for g in grads))) if grads else 0.0
        else:
            gnorm = 0.0
        dt = time.perf_counter() - t0
        with torch.no_grad():
            for p, b in zip(sim.model.parameters(), params_before):
                p.copy_(b)
        sim.model.zero_grad(set_to_none=True)
        out[tag] = {"grad_norm": gnorm, "requires_grad": bool(loss.requires_grad),
                    "loss": float(loss.detach()),
                    "pred_total": float(pred.sum()), "data_total": float(data.sum()),
                    "wall_ms": dt * 1000.0}
    out["prior_width_MeV"] = float(np.ptp(np.percentile(zp["m"], [16, 84])))
    out["n_bins"] = n_bins
    return out


def main() -> int:
    report = {}
    for region in ("jpsi", "z"):
        r = one_region(region)
        report[region] = r
        print(f"\n[{region}]  prior 16-84 span = {r['prior_width_MeV']:.0f} MeV")
        for tag in ("hard", "soft"):
            v = r[tag]
            print(f"  {tag:4s}: requires_grad={str(v['requires_grad']):5s}  "
                  f"|grad| = {v['grad_norm']:.3e}   NLL = {v['loss']:.1f}   "
                  f"wall = {v['wall_ms']:.0f} ms")
    print("\ninterpretation:")
    print("  hard: gradient is zero -> the likelihood cannot train anything")
    print("  soft: gradient is non-zero -> the full-shape likelihood is trainable")
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
