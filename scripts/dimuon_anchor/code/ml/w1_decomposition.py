"""Where does the W1 gauge of 2.05 come from? Decompose it by mass region.

A single Wasserstein number cannot say whether the model is displaced in the core or
bloated in the tails. This splits the mass axis into the core (within 3 sigma of the
peak), the low side and the high side, and reports the W1 contribution of each, for the
model and for the identity baseline.

If the core carries the discrepancy the model's widths are wrong; if the tails do, it is
the tail component. The two have different fixes, so the decomposition decides which
experiment to run.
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "w1_decomposition.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v17_jpsi_only.pt"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 400_000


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


def w1(x, y):
    return float(stats.wasserstein_distance(x, y))


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    n = d["m"].size
    i = np.arange(n)
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    truth = mass(t1, t2)

    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    sims = []
    for mu, seed in ((t1, 11), (t2, 12)):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.zeros(pt.size, dtype=torch.float32), generator=g)
        a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c))
    sim = mass(*sims)

    sd = (np.percentile(data, 84) - np.percentile(data, 16)) / 2
    lo, hi = M0 - 3 * sd, M0 + 3 * sd
    print(f"core window: {lo:.4f} - {hi:.4f} GeV  (sigma_data {sd*1000:.1f} MeV)")
    for name, v in (("data", data), ("truth", truth), ("sim", sim)):
        f_lo = float(np.mean(v < lo))
        f_hi = float(np.mean(v > hi))
        print(f"  {name:6s} below core {f_lo*100:5.2f}%   above core {f_hi*100:5.2f}%")

    # regional Wasserstein: restrict both samples to a region and compare
    def regional(a, b, sel):
        if sel.sum() < 50:
            return float("nan")
        return w1(a[sel], b[sel])

    regions = {
        "all": np.ones_like(data, bool),
        "core": (data > lo) & (data < hi),
        "low_tail": data < lo,
        "high_tail": data > hi,
    }
    rows = {}
    print(f"\n{'region':10s} {'n_data':>7s} {'W1 model':>10s} {'W1 identity':>12s}")
    for name, sel in regions.items():
        wm = regional(sim, data, sel)
        wi = regional(truth, data, sel)
        rows[name] = {"n": int(sel.sum()), "w1_model": wm, "w1_identity": wi}
        print(f"{name:10s} {sel.sum():7d} {wm:10.5f} {wi:12.5f}")

    total_model = w1(sim, data)
    total_identity = w1(truth, data)
    print(f"\n  total W1  model {total_model:.5f}  identity {total_identity:.5f}")

    rep = {"core_window_gev": [float(lo), float(hi)],
           "sigma_data_gev": float(sd),
           "tail_fractions": {
               "data": [float(np.mean(data < lo)), float(np.mean(data > hi))],
               "sim": [float(np.mean(sim < lo)), float(np.mean(sim > hi))],
               "truth": [float(np.mean(truth < lo)), float(np.mean(truth > hi))]},
           "regional": rows,
           "total": {"model": total_model, "identity": total_identity},
           "reading": ("if the model's excess over identity is concentrated in the tail "
                       "regions, the tail component is the defect; if it is in the core, "
                       "the widths are.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
