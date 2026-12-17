"""Recompute the three gauges on BACKGROUND-SUBTRACTED data.

The first attempt compared the simulator, which produces signal only, against the raw
data, which contains a combinatoric background. The data's global IQR came out 45.6 MeV
against the simulator's 34.5 MeV for that reason, and the Wasserstein gauge of 2.05
follows from it. That is a comparison artefact, not a model defect.

This estimates the background from the sidebands with a quadratic, converts the
subtracted histogram into an unweighted sample by rejection sampling, and recomputes
floor / identity / model / gauge on the same footing.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_background_subtracted.json"
from ml.fastsim import DELIVERED  # noqa: E402
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 400_000
NB = 400


def kin(mu):
    px = np.asarray(mu["px"], float)
    py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float)
    pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def mass(m1, m2):
    e = (np.sqrt(m1["px"] ** 2 + m1["py"] ** 2 + m1["pz"] ** 2 + MU ** 2)
         + np.sqrt(m2["px"] ** 2 + m2["py"] ** 2 + m2["pz"] ** 2 + MU ** 2))
    px, py, pz = m1["px"] + m2["px"], m1["py"] + m2["py"], m1["pz"] + m2["pz"]
    return np.sqrt(np.clip(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 1e-9, None))


def subtract_background(x, lo, hi, side=0.06, seed=7):
    """Quadratic sideband fit, then rejection sampling to an unweighted signal sample."""
    edges = np.linspace(lo, hi, NB + 1)
    h, _ = np.histogram(x, bins=edges)
    c = 0.5 * (edges[:-1] + edges[1:])
    sideband = (np.abs(c - M0) > side)
    coef = np.polyfit(c[sideband], h[sideband], 2)
    bg = np.maximum(np.polyval(coef, c), 0.0)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, NB - 1)
    keep_p = np.clip(1.0 - bg[idx] / np.maximum(h[idx], 1.0), 0.0, 1.0)
    rng = np.random.default_rng(seed)
    return x[rng.random(x.size) < keep_p]


def core_width(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2.0)


def metrics(a, b):
    return {"mass_ks": float(stats.ks_2samp(a, b).statistic),
            "mass_w1_gev": float(stats.wasserstein_distance(a, b)),
            "mass_width_rel_error": float(abs(core_width(a) - core_width(b)) / core_width(a))}


def gauge(m, i, f):
    d = i - f
    return float("inf") if d <= 0 else max(0.0, (m - f) / d)


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    lo, hi = M0 - 0.15, M0 + 0.15
    rawA, rawB = mass(*obs(iA)), mass(*obs(iB))
    mA = subtract_background(rawA, lo, hi)
    mB = subtract_background(rawB, lo, hi)
    print(f"background subtracted: A {rawA.size} -> {mA.size}, "
          f"B {rawB.size} -> {mB.size}")

    tA1, tA2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                    d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    mT = mass(tA1, tA2)

    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    sims = []
    for mu, seed in ((tA1, 11), (tA2, 12)):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.zeros(pt.size, dtype=torch.float32), generator=g)
        a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c))
    mS = mass(*sims)
    print(f"core width: data {core_width(mA)*1000:.1f} MeV, "
          f"truth {core_width(mT)*1000:.1f} MeV, sim {core_width(mS)*1000:.1f} MeV")

    floor, ident, model = metrics(mA, mB), metrics(mA, mT), metrics(mA, mS)
    rows = {}
    print(f"\n{'metric':22s} {'floor':>10s} {'identity':>10s} {'model':>10s} "
          f"{'gauge':>8s}")
    for k in floor:
        g = gauge(model[k], ident[k], floor[k])
        rows[k] = {"floor": floor[k], "identity": ident[k], "model": model[k], "gauge": g}
        print(f"{k:22s} {floor[k]:10.5f} {ident[k]:10.5f} {model[k]:10.5f} {g:8.3f}")

    rep = {"background_subtracted": True, "n_half_A": int(iA.size),
           "n_after_subtraction": int(mA.size),
           "core_width_MeV": {"data": core_width(mA) * 1000,
                              "truth": core_width(mT) * 1000,
                              "sim": core_width(mS) * 1000},
           "metrics": rows,
           "supersedes": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_three_metrics.json",
           "supersedes_because": (
               "that computation compared the signal-only simulator against raw data "
               "containing a combinatoric background, which inflated the data's width "
               "(45.6 vs 34.5 MeV) and pushed the W1 gauge to 2.05.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
