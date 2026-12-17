"""Does capacity help when the observable is the line SHAPE, not its width?

The benchmark in the paper compares models on the per-cell core width. That summary
throws away shape, and the shape is not noise: the excess kurtosis ranges from -1.25
to +1.85 across cells and correlates with |eta|. This trains both models on a
shape-sensitive objective and asks whether the ordering survives.

The objective is a moment match, not a binned likelihood, because a hard histogram
is not differentiable in the sample positions. Both models minimise the same

    L = (log sigma_sim/sigma_data)^2
      + W_mu ((mu_sim - mu_data)/sigma_data)^2
      + W_s (skew_sim - skew_data)^2
      + W_k (kurt_sim - kurt_data)^2

The five-parameter family can only produce a Gaussian, so its shape terms are a
fixed floor; the network can in principle match them. The question this answers is
therefore sharp: CAN the network fit the shape, and does that make it win?

Run:  python code/ml/fit_shape_loss.py --tag v16_shape
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES, REGIONS  # noqa: E402
from ml.fit_anchors_v2 import (  # noqa: E402
    N_ETA, N_PT, PriorReweightedTruth, TruthMixture, enforce_hygiene,
    sample_bins_v2,
)
from ml.neural_response import NeuralResponse  # noqa: E402
from ml.shape_objective import load_shape_targets  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
W_MU, W_S, W_K = 1.0, 1.0, 1.0


def cell_moments(counts, edges, sigma_fit, mu_fit, n_sig=3.0):
    """Skewness and excess kurtosis inside the FITTED core window.

    The window comes from the anchor fit, which models the background; estimating
    it from raw moments is biased wide (37.1 vs 23.4 MeV on one cell) because the
    background inflates the first scale estimate.
    """
    c = counts.astype(float)
    centres = 0.5 * (edges[:-1] + edges[1:])
    lo, hi = edges[0], edges[-1]
    outer = (centres < lo + 0.25 * (hi - lo)) | (centres > hi - 0.25 * (hi - lo))
    if outer.sum() < 10:
        return None
    bg = np.polyval(np.polyfit(centres[outer], c[outer], 2), centres)
    sig = c - bg                     # negative bins are legitimate
    core = np.abs(centres - mu_fit) < n_sig * sigma_fit
    if core.sum() < 20:
        return None
    w = sig[core]
    z = (centres[core] - mu_fit) / sigma_fit
    sw = w.sum()
    if not np.isfinite(sw) or abs(sw) < 50:
        return None
    m1 = float(np.sum(z * w) / sw)
    m2 = float(np.sum((z - m1) ** 2 * w) / sw)
    if m2 <= 0:
        return None
    m3 = float(np.sum((z - m1) ** 3 * w) / sw)
    m4 = float(np.sum((z - m1) ** 4 * w) / sw)
    return {"mu": float(mu_fit), "sigma": float(sigma_fit),
            "skew": m3 / m2 ** 1.5, "kurt": m4 / m2 ** 2 - 3.0}


def load_moment_targets():
    """Shape targets keyed by (region, ieta, ipt), windowed on the anchor fit."""
    z = np.load(HISTS)
    shaped = load_shape_targets()          # {(region, ie, ip): {sigma, mu, ...}}
    out = {}
    for (region, ie, ip), t in shaped.items():
        key = f"h_{region}"
        if key not in z:
            continue
        r = cell_moments(z[key][:, ie, ip], z[f"m_edges_{region}"],
                         t["sigma"], t["mu"])
        if r:
            out[(region, ie, ip)] = r
    return out


def batch_moments(m, mass):
    """Moments inside a robust core window, mirroring soft_core_sigma.

    A plain std is dominated by the model's own tail component (6% of events with
    pT errors up to 35%), which makes a working model look 5x too wide. The window
    is set by the 16-84 interquantile range and held constant under autograd, which
    is the usual soft-window treatment.
    """
    d = m - mass
    n = d.numel()
    k = min(max(int(0.02 * n), 64), n // 4)
    lo = torch.kthvalue(d, k).values
    hi = torch.kthvalue(d, n - k + 1).values
    # robust scale from the interquantile range of the bulk
    qs = torch.quantile(d, torch.tensor([0.16, 0.50, 0.84], device=d.device))
    sd0 = ((qs[2] - qs[0]) / 2).clamp_min(1e-9)
    sel = (d > -3.0 * sd0) & (d < 3.0 * sd0)
    if int(sel.sum()) < 200:
        return None
    dd = d[sel]
    mu = dd.mean()
    sd = dd.std().clamp_min(1e-9)
    z = (dd / sd).clamp(-5, 5)
    skew = (z ** 3).mean()
    kurt = (z ** 4).mean() - 3.0
    return mu, sd, skew, kurt


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--n-pairs", type=int, default=200_000)
    ap.add_argument("--sig-hi-a", type=float, default=0.06)
    ap.add_argument("--ftail", type=float, default=0.06)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v16_shape")
    ap.add_argument("--truth-source", default="data")
    ap.add_argument("--init-from", action="store_true", default=True)
    ap.add_argument("--no-init-from", dest="init_from", action="store_false")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    enforce_hygiene(["jpsi"], False)

    moments = load_moment_targets()
    fit_bins = {(r, ie, ip) for r in [args.truth_source and "jpsi"]
                for (rr, ie, ip) in moments if rr == r}
    shape = load_shape_targets()
    # the network is fitted on the same 12 J/psi anchor bins as the width model
    fit_bins = {(r, ie, ip) for (r, ie, ip) in shape if r == "jpsi"}
    print(f"fitting on {len(fit_bins)} J/psi cells; "
          f"{sum(1 for r, _, _ in moments if r != 'jpsi')} held-out cells")

    _MAKE = {"data": TruthMixture, "prior_rw": PriorReweightedTruth}
    tm = _MAKE[args.truth_source]("jpsi", args.n_pairs, seed=1000, device=device)
    print(f"truth: {args.n_pairs:,} pairs, mass dev {tm.truth_mass_dev:.2e} GeV")
    mass = tm.mass

    model = NeuralResponse(n_components=3, sig_hi=(args.sig_hi_a, 0.35, 0.35)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)
    init = OUT / "neural_response_v10_fixedboost.pt"
    if args.init_from and init.exists():
        ck = torch.load(init, map_location=device)
        model.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        print(f"  initialised from {init.name}")
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    def loss_fn():
        m, flat = sample_bins_v2(model, tm)
        total = torch.zeros((), device=device)
        used = 0
        for (region, ie, ip) in fit_bins:
            tgt = moments.get((region, ie, ip))
            if tgt is None:
                continue
            sel = flat == ie * N_PT + ip
            if int(sel.sum()) < 1500:
                continue
            mm = batch_moments(m[sel], mass)
            if mm is None:
                continue
            mu, sd, sk, ku = mm
            l = torch.log(sd / tgt["sigma"]).clamp(-3.0, 3.0) ** 2
            l = l + W_MU * ((mu - tgt["mu"]) / tgt["sigma"]) ** 2
            l = l + W_S * (sk - tgt["skew"]) ** 2
            l = l + W_K * (ku - tgt["kurt"]) ** 2
            if used == 0:
                print(f"    [first bin {region}{ie}{ip}] sigma {float(sd)*1000:.1f} vs "
                      f"{tgt['sigma']*1000:.1f} MeV | skew {float(sk):+.2f} vs "
                      f"{tgt['skew']:+.2f} | kurt {float(ku):+.2f} vs {tgt['kurt']:+.2f}")
            total = total + l
            used += 1
        return total, used

    t0 = time.time()
    best = (1e9, None)
    for step in range(1, args.steps + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        loss, used = loss_fn()
        if used == 0:
            print("no bins", file=sys.stderr); return 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        f = float(loss.detach())
        if not np.isfinite(f):
            print(f"non-finite at {step}"); break
        if f < best[0]:
            best = (f, {k: v.clone() for k, v in model.state_dict().items()})
        if step % 150 == 0:
            print(f"  step {step:4d} loss={f:.4f} bins={used} t={time.time()-t0:.0f}s",
                  flush=True)
    if best[1]:
        model.load_state_dict(best[1])
    torch.save({"state_dict": model.state_dict(),
                "arch": {"n_components": 3, "hidden": model.hidden,
                         "n_layers": 3, "sig_hi": [args.sig_hi_a, 0.35, 0.35]}},
               OUT / f"neural_response_{args.tag}.pt")
    print(f"\ntrained {args.steps} steps, best loss {best[0]:.4f}")
    print(f"wrote {OUT / f'neural_response_{args.tag}.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
