"""Does clipping the residual restore the data's peak shape?

The diagnosis is: the residual is near-Gaussian at low |eta| but heavy-tailed and skewed
at |eta| ~ 2 (kurtosis 2.8, skew +0.85, 9x a Gaussian beyond 3 sigma). Convolving two
such distributions depletes the pair-mass core, which is the peak the user sees.

If the mechanism is right, rejecting draws beyond k core sigmas should move the core
fraction from 80% towards the data's 93%. If it does not, the shape problem is elsewhere.

This is a MEASUREMENT of the mechanism, not a proposal to clip in production: clipping
removes information the calibration put there, and the right fix is to constrain the fit
at high |eta|, not to truncate its output.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "clip_test.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
from ml.fastsim import DELIVERED  # noqa: E402
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED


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


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=150_000)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()

    edges = np.linspace(M0 - 0.15, M0 + 0.15, 301)
    h, _ = np.histogram(data, bins=edges)
    c = 0.5 * (edges[:-1] + edges[1:])
    side = np.abs(c - M0) > 0.06
    bg = np.maximum(np.polyval(np.polyfit(c[side], h[side], 2), c), 0.0)
    idx = np.clip(np.searchsorted(edges, data, side="right") - 1, 0, 300 - 1)
    keep = np.clip(1 - bg[idx] / np.maximum(h[idx], 1), 0, 1)
    data_sig = data[np.random.default_rng(5).random(data.size) < keep]

    def fracs(x):
        return {"low": float(np.mean(x < M0 - 0.05)),
                "core": float(np.mean(np.abs(x - M0) <= 0.05)),
                "high": float(np.mean(x > M0 + 0.05))}

    ref = fracs(data_sig)
    print(f"data  low {ref['low']*100:.2f}%  core {ref['core']*100:.2f}%  "
          f"high {ref['high']*100:.2f}%")

    print(f"\n{'clip':>8s} {'low%':>7s} {'core%':>7s} {'high%':>7s} "
          f"{'core/data':>10s} {'high/data':>10s}")
    rows = {}
    for nsigma in (None, 4.0, 3.0, 2.5, 2.0):
        draws = []
        n_clipped, n_total = 0, 0
        for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
            pt, eta, phi = kin(mu)
            lpt = torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32)
            et = torch.as_tensor(eta, dtype=torch.float32)
            qt = torch.as_tensor(q, dtype=torch.float32)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                sigma = net.core_sigma(lpt, et, qt).numpy()
                abc, _ = net.sample(lpt, et, qt, generator=g)
            draws.append({"pt": np.asarray(pt), "eta": eta, "phi": phi,
                          "a": abc[:, 0].numpy(), "b": abc[:, 1].numpy(),
                          "c": abc[:, 2].numpy(), "sigma": sigma[:, 0]})
        ok = np.ones(draws[0]["a"].size, bool)
        if nsigma is not None:
            for dd in draws:
                ok &= np.abs(dd["a"]) < nsigma * dd["sigma"]
        n_clipped += int((~ok).sum()); n_total += ok.size
        sims = [build(dd["pt"][ok] * (1 + dd["a"][ok]), dd["eta"][ok] + dd["b"][ok],
                      dd["phi"][ok] + dd["c"][ok]) for dd in draws]
        f = fracs(mass(*sims))
        tag = "none" if nsigma is None else f"{nsigma:.1f}sd"
        rows[tag] = {"fracs": f, "clipped_fraction": (n_clipped / n_total) if n_total else 0.0,
                     "core_over_data": f["core"] / ref["core"],
                     "high_over_data": f["high"] / ref["high"]}
        print(f"{tag:>8s} {f['low']*100:7.2f} {f['core']*100:7.2f} {f['high']*100:7.2f} "
              f"{f['core']/ref['core']:10.2f} {f['high']/ref['high']:10.2f}")
        del sims

    rep = {"data_fracs": ref, "arms": rows,
           "question": "does truncating the residual restore the data's core fraction?",
           "warning": ("this tests the MECHANISM. Truncating in production would discard "
                       "the calibration's own information; the correct fix is to "
                       "constrain the fit where the residual is heavy-tailed, not to clip "
                       "its output.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
