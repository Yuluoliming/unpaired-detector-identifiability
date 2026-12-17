"""Extension A, feasibility step 2: is the full-shape likelihood INFORMATIVE?

Step 1 established that a soft histogram makes the Poisson likelihood
differentiable. That only proves it can be optimised, not that the optimum is
where it should be.

This step asks the question that decides whether A is worth building: if we
rescale the response by a factor k (k = 1 is the trained model), does the
likelihood have a minimum at k = 1? A flat curve means the data carries no
information about the resolution; a clean minimum at k = 1 means the objective
does, and therefore that the Z can be included without the unsatisfiable floor
of the two-moment loss.

Method
    The response is sampled once per region (fixed random seed) and then the
    sampled residuals are multiplied by k, which is exactly a scaling of the
    resolution. The mass spectrum is rebuilt, soft-binned, and compared to the
    data with a profiled Poisson likelihood. The scan is over k.

Run:  python code/ml/extA_information.py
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
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from otus_core import RESONANCES  # noqa: E402
from plots.paper_plots import fit_data_background  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "extA_information.json"
KS = (0.6, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)


def masses_for(region, ab1, ab2, tp, k):
    a1 = k * ab1[:, 0]; b1 = k * ab1[:, 1]; c1 = k * ab1[:, 2]
    a2 = k * ab2[:, 0]; b2 = k * ab2[:, 1]; c2 = k * ab2[:, 2]
    pt1 = tp["pt1"] * (1.0 + a1); eta1 = tp["eta1"] + b1; phi1 = tp["phi1"] + c1
    pt2 = tp["pt2"] * (1.0 + a2); eta2 = tp["eta2"] + b2; phi2 = tp["phi2"] + c2
    MU2 = 0.1056583755 ** 2
    px1 = pt1 * torch.cos(phi1); py1 = pt1 * torch.sin(phi1); pz1 = pt1 * torch.sinh(eta1)
    px2 = pt2 * torch.cos(phi2); py2 = pt2 * torch.sin(phi2); pz2 = pt2 * torch.sinh(eta2)
    e1 = torch.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU2)
    e2 = torch.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU2)
    m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return torch.sqrt(m2.clamp_min(1e-8))


def scan(region, n_events=30000):
    m0 = RESONANCES[region].mass
    lo, hi = (m0 - 0.20, m0 + 0.20) if region != "z" else (m0 - 12.0, m0 + 12.0)
    n_bins = 40
    en = np.linspace(lo, hi, n_bins + 1)
    edges = torch.tensor(en, dtype=torch.float32)
    binw = float(en[1] - en[0])

    d = load_window(lo, hi, cap=2_000_000)
    hd = np.histogram(d["m"], bins=en)[0].astype(float)
    fb = fit_data_background(hd, 0.5 * (en[:-1] + en[1:]), lo, hi)
    bkg = np.zeros_like(hd) if fb is None else np.asarray(fb[0], dtype=float)
    data = torch.tensor(hd, dtype=torch.float32)
    bkg_t = torch.tensor(bkg, dtype=torch.float32)

    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=11)
    take = np.random.default_rng(0).choice(zp["pt1"].size,
                                           size=min(n_events, zp["pt1"].size),
                                           replace=False)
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
            h = soft_hist(mt, edges, binw)
            s0 = float(((data - bkg_t).sum() / h.sum().clamp_min(1e-9)))
            pred = s0 * h + bkg_t
            rows.append({"k": k, "nll": float(poisson_nll(pred, data)),
                         "signal_total": float(s0 * h.sum())})
    best = min(rows, key=lambda r: r["nll"])
    spread = max(r["nll"] for r in rows) - min(r["nll"] for r in rows)
    return {"region": region, "scan": rows, "k_at_min": best["k"],
            "nll_spread": spread,
            "informative": bool(best["k"] != KS[0] and best["k"] != KS[-1]
                                and spread > 100)}


def main() -> int:
    report = {}
    for region in ("jpsi", "z"):
        r = scan(region)
        report[region] = r
        print(f"\n[{region}]  minimum at k = {r['k_at_min']}   "
              f"NLL spread = {r['nll_spread']:.0f}  informative = {r['informative']}")
        for row in r["scan"]:
            print(f"   k={row['k']:.2f}   NLL = {row['nll']:.1f}")
    print("\ninterpretation:")
    print("  k=1 is the trained model. A minimum at k~1 means the data prefer the")
    print("  model's own resolution, i.e. the full-shape likelihood carries real")
    print("  information about the response -- which the two-moment loss cannot")
    print("  supply for a broad prior.")
    OUT.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
