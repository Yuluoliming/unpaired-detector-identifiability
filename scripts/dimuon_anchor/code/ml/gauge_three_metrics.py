"""Complete the gauge table the way OTUS reports it: KS, W1 and width error.

Our first gauge covered only the mass KS. The OTUS evaluation scores three metrics per
direction, and the reason matters: KS is sensitive to shape anywhere, W1 has units and
is sensitive to bulk displacement, and the relative width error is what a calibration
physicist actually wants. A model can be at the floor on one and not on another, and
reporting one invites cherry-picking.

Run:  python code/ml/gauge_three_metrics.py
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_three_metrics.json"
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


def core_width(x):
    """Interquantile half-range: robust to the tails, unlike a plain std."""
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2.0)


def metrics(a, b):
    return {
        "mass_ks": float(stats.ks_2samp(a, b).statistic),
        "mass_w1_gev": float(stats.wasserstein_distance(a, b)),
        "mass_width_rel_error": float(abs(core_width(a) - core_width(b)) / core_width(a)),
    }


def gauge(model, identity, floor):
    den = identity - floor
    return float("inf") if den <= 0 else max(0.0, (model - floor) / den)


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    print(f"{iA.size:,} pairs in A, {iB.size:,} in B")

    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    tA1, tA2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                    d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    mA = mass(*obs(iA))
    mB = mass(*obs(iB))
    mT = mass(tA1, tA2)

    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    sim = []
    for mu, seed in ((tA1, 11), (tA2, 12)):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.zeros(pt.size, dtype=torch.float32), generator=g)
        a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sim.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c))
    mS = mass(*sim)

    floor = metrics(mA, mB)
    identity = metrics(mA, mT)
    model = metrics(mA, mS)
    rows = {}
    print(f"\n{'metric':22s} {'floor':>10s} {'identity':>10s} {'model':>10s} "
          f"{'gauge':>8s} {'headroom':>9s}")
    for k in floor:
        g = gauge(model[k], identity[k], floor[k])
        h = (identity[k] - floor[k]) / floor[k] if floor[k] > 0 else float("inf")
        rows[k] = {"floor": floor[k], "identity": identity[k], "model": model[k],
                   "gauge": g, "headroom": h,
                   "headroom_closed_pct": 100 * (1 - g)}
        print(f"{k:22s} {floor[k]:10.5f} {identity[k]:10.5f} {model[k]:10.5f} "
              f"{g:8.3f} {h:9.1f}")

    rep = {"region": "jpsi", "n_half_A": int(iA.size), "n_half_B": int(iB.size),
           "metrics": rows,
           "definition": "gauge = (model - floor)/(identity - floor) per metric; "
                         "floor = disjoint halves, identity = data vs truth",
           "borrowed_from": "otus/scripts_joint/identity_reference.py",
           "note": ("three metrics, as the OTUS evaluation reports: KS is sensitive to "
                    "shape anywhere, W1 carries units and tracks bulk displacement, the "
                    "width error is what a calibration wants. A model at the floor on "
                    "one need not be at the floor on another."),
           "width_estimator": "16-84 interquantile half-range (robust to tails)"}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
