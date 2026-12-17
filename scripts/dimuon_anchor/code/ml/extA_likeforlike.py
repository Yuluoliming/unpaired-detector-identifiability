"""Extension A, feasibility step 5: the like-for-like version.

Steps 2-4 were not apples-to-apples: the data residual was sideband-subtracted
(over-subtracting, core 24.8 MeV against the anchor's 31.2) while the template
mixed every (eta, pT) slice (core 36.3 MeV). The likelihood then asked for a
1.46x narrower response, which is what k ~ 0.6 means.

This version removes both artefacts:

    * the data AND the template are restricted to the SAME anchor cell
      (|eta| range, pair-pT range), so the kinematics match;
    * the background is fitted SIMULTANEOUSLY with the signal instead of being
      subtracted first -- pred = s*h_sim + (b0 + b1*x), Poisson, three free
      parameters per scan point.

If the minimum then lands at k = 1, extension A works and the earlier scans were
simply mis-specified. If it lands on the boundary again, A fails for a real
reason and that should be recorded as such.

Run:  python code/ml/extA_likeforlike.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import optimize

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "extA_likeforlike.json"
KS = (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.5)
MU2 = 0.1056583755 ** 2


def pair_obs(pt1, eta1, phi1, pt2, eta2, phi2):
    """The anchor's OWN cell coordinates (measure_anchor.py lines 203-204):

        abseta = 0.5 * (|eta1| + |eta2|)
        apt    = 0.5 * (pt1 + pt2)

    i.e. the mean muon |eta| and the mean muon pT. Not the pair pT -- using the
    pair pT selected cells that are empty, which is what the previous run did.
    """
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    return abseta, apt


def torch_mass(ab1, ab2, tp, k):
    pt1 = tp["pt1"] * (1.0 + k * ab1[:, 0]); eta1 = tp["eta1"] + k * ab1[:, 1]
    phi1 = tp["phi1"] + k * ab1[:, 2]
    pt2 = tp["pt2"] * (1.0 + k * ab2[:, 0]); eta2 = tp["eta2"] + k * ab2[:, 1]
    phi2 = tp["phi2"] + k * ab2[:, 2]
    px1 = pt1 * torch.cos(phi1); py1 = pt1 * torch.sin(phi1); pz1 = pt1 * torch.sinh(eta1)
    px2 = pt2 * torch.cos(phi2); py2 = pt2 * torch.sin(phi2); pz2 = pt2 * torch.sinh(eta2)
    e1 = torch.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + MU2)
    e2 = torch.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + MU2)
    m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return torch.sqrt(m2.clamp_min(1e-8))


def nll_profiled(h_sim, d, x):
    """min over (s, b0, b1) of the Poisson NLL for pred = s*h + b0 + b1*x."""
    def f(p):
        s, b0, b1 = p
        pred = np.clip(s * h_sim + b0 + b1 * x, 1e-9, None)
        return float((pred - d * np.log(pred)).sum())
    s0 = max(d.sum() / max(h_sim.sum(), 1e-9), 1.0)
    best = None
    for st in (0.5 * s0, s0, 2.0 * s0):
        r = optimize.minimize(f, [st, 0.1 * d.mean(), 0.0], method="Nelder-Mead",
                              options={"maxiter": 4000, "xatol": 1e-4, "fatol": 1e-6})
        if best is None or r.fun < best.fun:
            best = r
    return float(best.fun), best.x


def one(region, ieta, ipt, eta_range, pt_range, n_events=60000):
    m0 = RESONANCES[region].mass
    sigma0 = {"jpsi": 0.031, "z": 0.807}[region]
    lo, hi = m0 - 4 * sigma0, m0 + 4 * sigma0
    nb = 50
    en = np.linspace(lo, hi, nb + 1)
    ctr = 0.5 * (en[:-1] + en[1:])
    x = (ctr - m0) / (hi - m0)

    d = load_window(lo, hi, cap=3_000_000)
    aeta, apt = pair_obs(d["pt1"], d["eta1"], d["phi1"], d["pt2"], d["eta2"], d["phi2"])
    sel = (aeta >= eta_range[0]) & (aeta < eta_range[1]) & (apt >= pt_range[0]) & (apt < pt_range[1])
    if sel.sum() < 2000:
        return {"region": region, "error": f"only {int(sel.sum())} data events in the cell"}
    hd = np.histogram(d["m"][sel], bins=en)[0].astype(float)

    zp = load_prior(region)
    sim = FastSimulator(str(CKPT), device="cpu", seed=11)
    take = np.random.default_rng(0).choice(zp["pt1"].size,
                                           size=min(n_events, zp["pt1"].size),
                                           replace=False)
    tp = {k: torch.tensor(zp[k][take], dtype=torch.float32)
          for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
    zaeta, zapt = pair_obs(zp["pt1"][take], zp["eta1"][take], zp["phi1"][take],
                           zp["pt2"][take], zp["eta2"][take], zp["phi2"][take])
    zsel = ((zaeta >= eta_range[0]) & (zaeta < eta_range[1])
            & (zapt >= pt_range[0]) & (zapt < pt_range[1]))
    if zsel.sum() < 500:
        return {"region": region, "error": f"only {int(zsel.sum())} prior events in the cell"}

    with torch.no_grad():
        g = torch.Generator().manual_seed(7)
        ab1, _ = sim.model.sample(torch.log(tp["pt1"]) / 5.0, tp["eta1"], tp["q1"], generator=g)
        ab2, _ = sim.model.sample(torch.log(tp["pt2"]) / 5.0, tp["eta2"], tp["q2"], generator=g)

    rows = []
    for k in KS:
        with torch.no_grad():
            mt = torch_mass(ab1, ab2, tp, k).numpy()
        mt = mt[zsel]
        hs = np.histogram(mt, bins=en)[0].astype(float)
        nll, p = nll_profiled(hs, hd, x)
        rows.append({"k": k, "nll": nll, "s": float(p[0]), "b0": float(p[1]),
                     "b1": float(p[2])})
    best = min(rows, key=lambda r: r["nll"])
    return {"region": region, "cell": {"ieta": ieta, "ipt": ipt,
                                       "eta": eta_range, "pt": pt_range},
            "n_data": int(sel.sum()), "n_prior_in_cell": int(zsel.sum()),
            "scan": rows, "k_at_min": best["k"],
            "nll_spread": max(r["nll"] for r in rows) - min(r["nll"] for r in rows),
            "interior_minimum": bool(KS[0] < best["k"] < KS[-1])}


CELLS = {
    "jpsi_pT8_15":  ("jpsi", 0, 2, (0.0, 0.6), (8.0, 15.0)),
    "jpsi_pT15_40": ("jpsi", 0, 3, (0.0, 0.6), (15.0, 40.0)),
    "z_pT15_40":    ("z", 0, 1, (0.0, 0.6), (15.0, 40.0)),
    "z_pT40_200":   ("z", 0, 2, (0.0, 0.6), (40.0, 200.0)),
}


def main() -> int:
    rep = {}
    for name, (region, ieta, ipt, er, pr) in CELLS.items():
        r = one(region, ieta, ipt, er, pr)
        rep[name] = r
        print(f"\n[{name}]  {r.get('error', '')}")
        if "error" in r:
            continue
        print(f"  cell |eta| {er}  pT {pr}   n_data={r['n_data']:,}  "
              f"n_prior={r['n_prior_in_cell']:,}")
        for row in r["scan"]:
            mark = "  <== trained" if row["k"] == 1.0 else ""
            print(f"    k={row['k']:.2f}  NLL={row['nll']:12.1f}{mark}")
        print(f"  minimum at k = {r['k_at_min']}   interior = {r['interior_minimum']}")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
