"""Extension A, feasibility step 4: is the likelihood reacting to the TAILS?

Steps 2-3 found the full-shape Poisson likelihood wanting a response 1.7x
narrower than the trained model, in both J/psi and Z. That cannot be a core
effect: the per-slice closure says sigma_sim/sigma_data = 1.02 for J/psi.

The candidate explanation is that the likelihood is tail-sensitive, and the
tails are the one part of the response the model did NOT learn from data (they
come from the prior). The anchor's fitted Gaussian sigma trims the tails, while
a raw residual core width and a binned Poisson likelihood do not.

This script measures, on the same sideband-subtracted data band:
    * the core width of the data residual and of the model template
    * the fraction of each beyond 2 and 3 core sigmas
If the cores agree but the template carries more tail, the diagnosis holds and
extension A is blocked by the tail problem rather than by the broad prior.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.extA_information import masses_for  # noqa: E402
from ml.extA_sideband import sideband_background  # noqa: E402
from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from ml.zprior import load as load_prior  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v7.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "extA_tails.json"


def core_sigma(x):
    return float(0.5 * (np.percentile(x, 84) - np.percentile(x, 16)))


def one(region, n_events=40000):
    m0 = RESONANCES[region].mass
    sigma0 = {"jpsi": 0.031, "z": 0.807}[region]
    lo, hi = m0 - 6 * sigma0, m0 + 6 * sigma0
    en = np.linspace(lo, hi, 60 + 1)
    ctr = 0.5 * (en[:-1] + en[1:])
    band = np.abs(ctr - m0) <= 2 * sigma0

    d = load_window(lo, hi, cap=2_000_000)
    hd = np.histogram(d["m"], bins=en)[0].astype(float)
    bkg = sideband_background(ctr, hd, m0, sigma0)
    resid = hd[band] - bkg[band]
    # the data residual as a sample: repeat each bin centre by its net count
    w = np.clip(resid, 0, None)
    data_samp = np.repeat(ctr[band], np.round(w).astype(int))
    if data_samp.size < 1000:
        return {"region": region, "error": "too few residual counts"}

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
        mt = masses_for(region, ab1, ab2, tp, 1.0).numpy()
    tmpl = mt[np.abs(mt - m0) <= 2 * sigma0]

    sc_d, sc_t = core_sigma(data_samp - m0), core_sigma(tmpl - m0)
    def frac(x, s, c):
        return float(np.mean(np.abs(x - m0) > c * s))
    return {"region": region,
            "core_sigma_data_MeV": sc_d * 1000,
            "core_sigma_template_MeV": sc_t * 1000,
            "core_ratio_template_over_data": sc_t / sc_d,
            "tail_frac_beyond_2s": {"data": frac(data_samp, sc_d, 2.0),
                                    "template": frac(tmpl, sc_t, 2.0)},
            "tail_frac_beyond_3s": {"data": frac(data_samp, sc_d, 3.0),
                                    "template": frac(tmpl, sc_t, 3.0)},
            "n_data": int(data_samp.size), "n_template": int(tmpl.size)}


def main() -> int:
    rep = {}
    for region in ("jpsi", "z"):
        r = one(region)
        rep[region] = r
        if "error" in r:
            print(f"[{region}] {r['error']}")
            continue
        print(f"\n[{region}]  (sideband background, +-2 sigma band)")
        print(f"  core sigma : data {r['core_sigma_data_MeV']:.1f} MeV   "
              f"template {r['core_sigma_template_MeV']:.1f} MeV   "
              f"ratio {r['core_ratio_template_over_data']:.3f}")
        for k in ("tail_frac_beyond_2s", "tail_frac_beyond_3s"):
            print(f"  {k:20s} data {r[k]['data']:.4f}   template {r[k]['template']:.4f}")
    print("\ninterpretation:")
    print("  if the core ratio is ~1 but the template has more tail, then the")
    print("  likelihood at k<1 is compensating for tails, not for the core --")
    print("  i.e. A is blocked by the unlearned tails, not by the broad prior.")
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
