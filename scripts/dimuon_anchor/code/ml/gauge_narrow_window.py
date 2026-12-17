"""Gauges in a narrow signal window, with no subtraction.

Sideband subtraction cannot tell a real signal tail from a combinatoric background: it
removes both, which shrinks the data's interquantile width to 26.7 MeV and makes the
simulator look 29% too wide. That is an artefact of the estimator, not a model defect.

The clean alternative is to compare inside a narrow window around the peak, where the
background is small enough that no subtraction is needed and both samples are pure
signal.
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_narrow_window.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 200_000
HALFWIDTHS = (0.03, 0.05, 0.08, 0.15)


def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def mass(m1, m2):
    e = (np.sqrt(m1["px"] ** 2 + m1["py"] ** 2 + m1["pz"] ** 2 + MU ** 2)
         + np.sqrt(m2["px"] ** 2 + m2["py"] ** 2 + m2["pz"] ** 2 + MU ** 2))
    px, py, pz = m1["px"] + m2["px"], m1["py"] + m2["py"], m1["pz"] + m2["pz"]
    return np.sqrt(np.clip(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 1e-9, None))


def cw(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    mA, mB = mass(*obs(iA)), mass(*obs(iB))
    tA1, tA2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                    d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    mT = mass(tA1, tA2)
    from ml.fastsim import DELIVERED  # noqa: E402
    ck = torch.load(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / DELIVERED, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    sims = []
    for mu, seed, q in ((tA1, 11, d["q1"][iA]), (tA2, 12, d["q2"][iA])):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.as_tensor(q, dtype=torch.float32), generator=g)
        a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c))
    mS = mass(*sims)

    rows = {}
    print(f"{'window':>8s} {'n_data':>8s} {'core data':>10s} {'core sim':>9s} "
          f"{'KS gauge':>9s} {'W1 gauge':>9s} {'width gauge':>12s}")
    for hw in HALFWIDTHS:
        sel = np.abs(mA - M0) < hw
        a = mA[sel]
        b = mB[np.abs(mB - M0) < hw]
        s = mS[np.abs(mS - M0) < hw]
        if a.size < 500 or s.size < 500:
            continue
        floor = {"ks": float(stats.ks_2samp(a, b).statistic),
                 "w1": float(stats.wasserstein_distance(a, b)),
                 "w": abs(cw(a) - cw(b)) / cw(a)}
        ident = {"ks": float(stats.ks_2samp(a, mT[np.abs(mT - M0) < hw]).statistic),
                 "w1": float(stats.wasserstein_distance(a, mT[np.abs(mT - M0) < hw])),
                 "w": abs(cw(a) - cw(mT[np.abs(mT - M0) < hw])) / cw(a)}
        mod = {"ks": float(stats.ks_2samp(a, s).statistic),
               "w1": float(stats.wasserstein_distance(a, s)),
               "w": abs(cw(a) - cw(s)) / cw(a)}
        g = {k: max(0.0, (mod[k] - floor[k]) / (ident[k] - floor[k]))
             if ident[k] > floor[k] else float("inf") for k in mod}
        rows[f"{hw:.2f}"] = {"n_data": int(a.size), "core_data_MeV": cw(a) * 1000,
                             "core_sim_MeV": cw(s) * 1000, "model": mod,
                             "floor": floor, "identity": ident, "gauge": g}
        print(f"{hw:8.2f} {a.size:8d} {cw(a)*1000:10.1f} {cw(s)*1000:9.1f} "
              f"{g['ks']:9.3f} {g['w1']:9.3f} {g['w']:12.3f}")

    rep = {"note": ("no subtraction and no sideband model: inside these windows the "
                    "samples are compared raw, so a real signal tail is not removed as "
                    "background"),
           "windows": rows,
           "delivered_checkpoint": DELIVERED}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
