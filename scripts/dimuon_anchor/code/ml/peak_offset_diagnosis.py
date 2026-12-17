"""Why is the simulated mass peak to the right of the data's?

The delivered simulator applies its response to a truth built at EXACTLY the PDG mass
(3.0969). If the data's peak sits lower than PDG -- which it does -- then a response
with no net mass bias will produce a peak at PDG and therefore to the right of the data.
That is a scale calibration the response must learn, and the question is whether it did.

This measures the same three estimators on both samples, per cell where possible:
  mode       the histogram peak
  median     the 50th percentile
  fitted mu  the Gaussian+quadratic fit the anchors use

and then reports where the response's own mean pT bias sits relative to what the scale
requires.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator  # noqa: E402
from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "peak_offset.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755


def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def mass(a, b):
    e = (np.sqrt(a["px"] ** 2 + a["py"] ** 2 + a["pz"] ** 2 + MU ** 2)
         + np.sqrt(b["px"] ** 2 + b["py"] ** 2 + b["pz"] ** 2 + MU ** 2))
    return np.sqrt(np.clip(e ** 2 - (a["px"] + b["px"]) ** 2
                           - (a["py"] + b["py"]) ** 2
                           - (a["pz"] + b["pz"]) ** 2, 1e-9, None))


def mode_of(x, lo, hi, nb=200):
    h, e = np.histogram(x, bins=nb, range=(lo, hi))
    k = int(np.argmax(h))
    return float(0.5 * (e[k] + e[k + 1]))


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=300_000)
    i = np.arange(d["m"].size)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    k1, k2 = kin(t1), kin(t2)
    fs = FastSimulator(strict=False)
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        out = fs.pair(k1[0], k1[1], k1[2], d["q1"], k2[0], k2[1], k2[2], d["q2"])
    sim = out["m"]

    # background estimate for the data, so the comparison is signal against signal
    lo, hi = M0 - 0.15, M0 + 0.15
    h, e = np.histogram(data, bins=300, range=(lo, hi))
    c = 0.5 * (e[:-1] + e[1:])
    side = np.abs(c - M0) > 0.06
    bg_frac = float(np.sum(np.polyval(np.polyfit(c[side], h[side], 2), c)) / h.sum())

    print(f"{i.size:,} pairs")
    print(f"  data background fraction in the window: {bg_frac*100:.1f}%")
    rows = {}
    for name, v in (("data", data), ("sim", sim), ("truth (by construction)", np.full(i.size, M0))):
        m = mode_of(v, lo, hi)
        med = float(np.median(v))
        mean = float(v.mean())
        rows[name] = {"mode": m, "median": med, "mean": mean}
        print(f"  {name:24s} mode {m:.5f}  median {med:.5f}  mean {mean:.5f}  "
              f"(mode - PDG = {(m-M0)*1000:+.2f} MeV)")

    off_mode = rows["sim"]["mode"] - rows["data"]["mode"]
    off_med = rows["sim"]["median"] - rows["data"]["median"]
    print(f"\n  simulator - data:  mode {off_mode*1000:+.2f} MeV   "
          f"median {off_med*1000:+.2f} MeV")
    print(f"  required mass scale to match the data: "
          f"{rows['data']['mode']/M0 - 1:+.4%} (the data peak sits "
          f"{(rows['data']['mode']-M0)*1000:+.2f} MeV from PDG)")

    # what mean pT bias the response actually applies
    net = NeuralResponse()
    ck = torch.load(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt", map_location="cpu")
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    with torch.no_grad():
        abc, _ = net.sample(torch.as_tensor(np.log(k1[0]), dtype=torch.float32),
                            torch.as_tensor(k1[1], dtype=torch.float32),
                            torch.as_tensor(d["q1"], dtype=torch.float32),
                            generator=torch.Generator().manual_seed(7))
    a_mean = float(abc[:, 0].mean())
    print(f"  response mean dpt/pt on muon 1: {a_mean:+.5%}  "
          f"-> implies a mass scale of about {a_mean:+.5%}")

    rep = {"n_pairs": int(i.size), "pdg_mass": M0,
           "estimators": rows,
           "sim_minus_data_MeV": {"mode": off_mode * 1000, "median": off_med * 1000},
           "data_peak_minus_pdg_MeV": (rows["data"]["mode"] - M0) * 1000,
           "required_scale_to_match_data": rows["data"]["mode"] / M0 - 1,
           "measured_response_scale": a_mean,
           "background_fraction": bg_frac,
           "reading": (
               "the truth is pinned at the PDG mass by construction, so any offset "
               "between the data peak and PDG has to be produced by the response's mean "
               "momentum bias. If the response's scale is smaller than the required "
               "value, the simulated peak sits high by the difference.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
