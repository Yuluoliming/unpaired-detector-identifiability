"""Extension A, feasibility step 3 (the fair version).

Step 2 found the Poisson likelihood uninformative, with the minimum at the edge
of the scan. Before concluding that A fails, this step removes the obvious
methodological flaw in step 2: the background was fitted ON THE SAME DATA that
was then used to judge the model, so the polynomial could absorb any mismatch.

Here the background is fitted on sidebands only and extrapolated into the
signal window, which is what a real analysis does. If the minimum then sits at
k = 1, A works and step 2 was simply mis-specified. If it still sits at the
boundary, A fails for a deeper reason.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.extA_feasibility import soft_hist, poisson_nll  # noqa: E402
from ml.extA_information import masses_for  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "extA_sideband.json"
KS = (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)


def sideband_background(centers, counts, m0, sigma):
    """Fit a quadratic to the sidebands and extrapolate into +-2 sigma."""
    inside = np.abs(centers - m0) <= 2.0 * sigma
    sb = (~inside) & (np.abs(centers - m0) <= 6.0 * sigma) if sigma < 5 else (~inside)
    if sb.sum() < 4:
        return None
    coef = np.polyfit(centers[sb] - m0, counts[sb], 2)
    return np.clip(np.polyval(coef, centers - m0), 0.0, None)


def scan(region, n_events=30000):
    m0 = RESONANCES[region].mass
    sigma0 = {"jpsi": 0.031, "z": 0.807}[region]
    lo, hi = m0 - 6 * sigma0, m0 + 6 * sigma0
    n_bins = 60
    en = np.linspace(lo, hi, n_bins + 1)
    ctr = 0.5 * (en[:-1] + en[1:])
    edges = torch.tensor(en, dtype=torch.float32)
    binw = float(en[1] - en[0])

    d = load_window(lo, hi, cap=2_000_000)
    hd = np.histogram(d["m"], bins=en)[0].astype(float)
    bkg = sideband_background(ctr, hd, m0, sigma0)
    if bkg is None:
        return {"region": region, "error": "sideband fit failed"}
    signal_band = np.abs(ctr - m0) <= 2.0 * sigma0

    data = torch.tensor(hd[signal_band], dtype=torch.float32)
    bkg_t = torch.tensor(bkg[signal_band], dtype=torch.float32)

    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=11)
    # ACCEPTANCE REWEIGHTING (the same idea as PriorReweightedTruth): the prior's
    # muons are far softer than the data's, and the response depends on pT, so an
    # unweighted template is systematically too wide. Without this the likelihood
    # simply asks for a narrower kernel and reports k at the scan boundary.
    grid = np.linspace(0.0, 60.0, 61)
    hp, _ = np.histogram(zp["pt"], bins=grid)
    hd_pt, _ = np.histogram(d["pt"], bins=grid)
    ratio = (hd_pt + 1.0) / (hp + 1.0)
    idx = np.clip(np.searchsorted(grid, zp["pt"], side="right") - 1, 0, grid.size - 2)
    w = ratio[idx]
    w = w / w.sum()
    take = np.random.default_rng(0).choice(zp["pt1"].size,
                                           size=min(n_events, zp["pt1"].size),
                                           replace=False, p=w)
    tp = {k: torch.tensor(zp[k][take], dtype=torch.float32)
          for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        ab1, _ = sim.model.sample(torch.log(tp["pt1"]) / 5.0, tp["eta1"], tp["q1"], generator=g)
        ab2, _ = sim.model.sample(torch.log(tp["pt2"]) / 5.0, tp["eta2"], tp["q2"], generator=g)

    rows = []
    with torch.no_grad():
        for k in KS:
            mt = masses_for(region, ab1, ab2, tp, k)
            h = soft_hist(mt, edges, binw)[torch.tensor(signal_band)]
            s0 = float(((data - bkg_t).sum() / h.sum().clamp_min(1e-9)))
            pred = s0 * h + bkg_t
            rows.append({"k": k, "nll": float(poisson_nll(pred, data))})
    best = min(rows, key=lambda r: r["nll"])
    spread = max(r["nll"] for r in rows) - min(r["nll"] for r in rows)
    return {"region": region, "scan": rows, "k_at_min": best["k"],
            "nll_spread": spread,
            "informative": bool(0 < best["k"] < KS[-1] and spread > 20)}


def main() -> int:
    report = {}
    for region in ("jpsi", "z"):
        r = scan(region)
        report[region] = r
        if "error" in r:
            print(f"[{region}] {r['error']}")
            continue
        print(f"\n[{region}] sideband background, signal band = +-2 sigma")
        for row in r["scan"]:
            mark = "  <== trained model" if row["k"] == 1.0 else ""
            print(f"   k={row['k']:.2f}   NLL = {row['nll']:.1f}{mark}")
        print(f"   minimum at k = {r['k_at_min']}   spread = {r['nll_spread']:.1f}"
              f"   informative = {r['informative']}")
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
