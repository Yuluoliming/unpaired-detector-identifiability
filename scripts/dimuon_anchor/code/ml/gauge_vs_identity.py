"""Import the OTUS gauge: floor / identity / model, with the reference cancelled.

Our closure compares the simulated width to an anchor whose own statistical
fluctuation is +/-2%, which is why the pass count moves by 13 slices. The OTUS study
avoids that by scoring every model in units of a *measured floor* and a *measured
identity baseline*:

    floor     two disjoint draws of the same data compared to each other
    identity  no correction at all: the input distribution against the target
    model     the simulator against the target
    gauge     (model - floor) / (identity - floor)      0 = at the floor, 1 = useless

Because the floor and the model are measured against the same target, the reference
fluctuation is common to both and cancels in the gauge. That is the metric our
analysis should have used.

This computes the three numbers and the gauge for the J/psi window, on the same
events the closure uses.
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_vs_identity.json"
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


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    half = ev % 2                      # same predicate as measure_anchor --split
    idxA, idxB = np.flatnonzero(half == 0), np.flatnonzero(half == 1)
    print(f"{idxA.size:,} pairs in half A, {idxB.size:,} in half B")

    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    tA1, tA2 = rebuild_at_mass_4vec(d["pt1"][idxA], d["eta1"][idxA], d["phi1"][idxA],
                                    d["pt2"][idxA], d["eta2"][idxA], d["phi2"][idxA], M0)
    mA_data = mass(*obs(idxA))
    mB_data = mass(*obs(idxB))
    mA_truth = mass(tA1, tA2)

    ck = torch.load(CKPT, map_location="cpu")
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    rng = np.random.default_rng(11)
    sim = []
    for mu, seed, q in ((tA1, 11, d["q1"][iA]), (tA2, 12, d["q2"][iA])):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.as_tensor(q, dtype=torch.float32), generator=g)
        a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sim.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c))
    mA_sim = mass(*sim)

    def ks(x, y):
        return float(stats.ks_2samp(x, y).statistic)

    floor = ks(mA_data, mB_data)
    identity = ks(mA_data, mA_truth)
    model = ks(mA_data, mA_sim)
    gauge = float("inf") if identity <= floor else max(0.0, (model - floor) / (identity - floor))
    headroom = float("inf") if floor <= 0 else (identity - floor) / floor

    print("\nOTUS-style gauge on the J/psi mass distribution")
    print(f"  floor    {floor:.5f}   (half A vs half B: pure statistics)")
    print(f"  identity {identity:.5f}   (data vs truth: no response applied)")
    print(f"  model    {model:.5f}   (data vs simulator)")
    print(f"  headroom {headroom:.1f}   (identity/floor - 1)")
    print(f"  gauge    {gauge:.3f}   (0 = at the floor, 1 = no better than identity)")
    print(f"  -> the simulator closes {100*(1-gauge):.1f}% of the headroom")

    rep = {"region": "jpsi", "metric": "dimuon mass KS",
           "floor": floor, "identity": identity, "model": model,
           "headroom": headroom, "gauge": gauge,
           "headroom_closed_pct": 100 * (1 - gauge),
           "n_half_A": int(idxA.size), "n_half_B": int(idxB.size),
           "definition": "gauge = (model - floor)/(identity - floor), as in "
                         "otus/scripts_joint/identity_reference.py:126",
           "why_it_matters": (
               "the floor and the model are measured against the same target, so the "
               "anchor's own fluctuation is common to both and cancels. This is the "
               "metric that avoids the +/-8 slice ambiguity of the pass count.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
