"""Selftest for the delivered fast simulator.

A deliverable is only trustworthy if the buyer can re-derive the numbers it claims.
This reproduces, from the shipped checkpoint and the open data:

  * the domain guard firing on a pair outside the calibrated cells;
  * the core mass width against the data in a +-50 MeV window;
  * the width gauge (0 = at the noise floor);
  * that every entry in FastSimulator.accuracy() cites an artifact that exists.

Exits non-zero if any of them drift. Run it after any environment change.

Run:  python code/ml/fastsim_selftest.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

M0 = RESONANCES["jpsi"].mass
CAP = 400_000   # match the gauge scripts, or the samples differ
WINDOW = 0.05
TOL_MEV = 3.0
TOL_GAUGE = 0.10


def core_width(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)


def pair_mass(m1, m2):
    mu = 0.1056583755
    e = (np.sqrt(m1["px"] ** 2 + m1["py"] ** 2 + m1["pz"] ** 2 + mu ** 2)
         + np.sqrt(m2["px"] ** 2 + m2["py"] ** 2 + m2["pz"] ** 2 + mu ** 2))
    px, py, pz = m1["px"] + m2["px"], m1["py"] + m2["py"], m1["pz"] + m2["pz"]
    return np.sqrt(np.clip(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 1e-9, None))


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def main() -> int:
    fs = FastSimulator.delivered()
    print(f"checkpoint {fs.ckpt.name}")
    print(f"sha256     {fs.ckpt_sha256[:16]}")
    fails = []

    # ---- 1. the pair-level domain guard must fire
    try:
        fs.pair(np.array([300.0]), np.array([0.1]), np.array([0.0]), np.array([1.0]),
                np.array([300.0]), np.array([0.1]), np.array([0.0]), np.array([-1.0]))
        fails.append("domain guard accepted a pair at mean pT 300 GeV")
        print("  domain guard      FAIL")
    except ValueError:
        print("  domain guard      ok  (refuses mean pT outside [3.5, 200])")

    # ---- 2. core width against the data
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    data = pair_mass(build(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA]),
                     build(d["pt2"][iA], d["eta2"][iA], d["phi2"][iA]))
    dataB = pair_mass(build(d["pt1"][iB], d["eta1"][iB], d["phi1"][iB]),
                      build(d["pt2"][iB], d["eta2"][iB], d["phi2"][iB]))
    tA1, tA2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                    d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    truth = pair_mass(tA1, tA2)
    # the response is applied to the REBUILT truth, as the closure does -- not to the
    # observed kinematics, which differ by the mass constraint
    def kin_of(mu):
        px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
        pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
        return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)

    k1, k2 = kin_of(tA1), kin_of(tA2)
    rec = fs.pair(k1[0], k1[1], k1[2], d["q1"][iA],
                  k2[0], k2[1], k2[2], d["q2"][iA])
    sim = rec["m"]

    sel = lambda x: np.abs(x - M0) < WINDOW
    wd, ws = core_width(data[sel(data)]), core_width(sim[sel(sim)])
    print(f"  core width        data {wd*1000:6.1f} MeV   sim {ws*1000:6.1f} MeV   "
          f"diff {abs(wd-ws)*1000:4.2f} MeV")
    if abs(wd - ws) * 1000 > TOL_MEV:
        fails.append(f"core width disagrees by {abs(wd-ws)*1000:.2f} MeV")

    # ---- 3. the width gauge
    a, b = data[sel(data)], dataB[sel(dataB)]
    t, s = truth[sel(truth)], sim[sel(sim)]
    floor = abs(core_width(a) - core_width(b)) / core_width(a)
    ident = abs(core_width(a) - core_width(t)) / core_width(a)
    model = abs(core_width(a) - core_width(s)) / core_width(a)
    g = max(0.0, (model - floor) / (ident - floor)) if ident > floor else float("inf")
    print(f"  width gauge       floor {floor:.4f}  identity {ident:.4f}  "
          f"model {model:.4f}  gauge {g:.3f}")
    if g > TOL_GAUGE:
        fails.append(f"width gauge {g:.3f} exceeds {TOL_GAUGE}")

    # ---- 4. every claimed accuracy must cite an artifact that exists
    acc = FastSimulator.accuracy()
    missing = [k for k, v in acc.items()
               if isinstance(v, dict) and "artifact" in v
               and not (ROOT / v["artifact"]).exists()]
    print(f"  accuracy table    {len(acc)} entries, "
          f"{len(missing)} missing artifacts")
    if missing:
        fails += [f"{k} cites a missing artifact" for k in missing]

    print()
    if fails:
        for f in fails:
            print("  FAIL:", f)
        return 1
    print("selftest PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
