"""Does the tail budget control the visible peak distortion?

The user's figure shows a simulator peak that is lower and broader than the data's, and
the measurement explains it: 20.4% of simulated pairs sit outside +-50 MeV against 7.4%
of the data, with 3.4x too much on the high side. This sweeps the four trained tail
budgets and measures the same quantities, to establish whether f_tail is the knob.

If reducing f_tail restores the core fraction towards 92.6% while keeping the widths,
the delivered value is simply too large. If it does not, the tail is not coming from
f_tail and the fix has to be somewhere else.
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "tail_budget_vs_shape.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
ARMS = {
    "0.02": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v15_ftail002.pt",
    "0.04": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v15_ftail004.pt",
    "0.06 (delivered)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "0.08": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v15_ftail008.pt",
}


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
    d = load_window(M0 - 0.15, M0 + 0.15, cap=200_000)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    k1, k2 = kin(t1), kin(t2)

    edges = np.linspace(M0 - 0.15, M0 + 0.15, 301)
    h, _ = np.histogram(data, bins=edges)
    c = 0.5 * (edges[:-1] + edges[1:])
    side = np.abs(c - M0) > 0.06
    bg = np.maximum(np.polyval(np.polyfit(c[side], h[side], 2), c), 0.0)
    idx = np.clip(np.searchsorted(edges, data, side="right") - 1, 0, 300 - 1)
    keep = np.clip(1 - bg[idx] / np.maximum(h[idx], 1), 0, 1)
    data_sig = data[np.random.default_rng(5).random(data.size) < keep]

    def side_fracs(x):
        return {"low50": float(np.mean(x < M0 - 0.05)),
                "core": float(np.mean(np.abs(x - M0) <= 0.05)),
                "high50": float(np.mean(x > M0 + 0.05))}

    ref = side_fracs(data_sig)
    print(f"data (subtracted): low {ref['low50']*100:.2f}%  core {ref['core']*100:.2f}%  "
          f"high {ref['high50']*100:.2f}%")

    print(f"\n{'f_tail':18s} {'low%':>7s} {'core%':>7s} {'high%':>7s} "
          f"{'high/data':>10s} {'core/data':>10s}")
    rows = {}
    for name, rel in ARMS.items():
        p = ROOT / rel
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu")
        net = NeuralResponse()
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        net.eval()
        sims = []
        for mu, seed, q in ((t1, 11, d["q1"]), (t2, 12, d["q2"])):
            pt, eta, phi = kin(mu)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                abc, _ = net.sample(
                    torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                    torch.as_tensor(eta, dtype=torch.float32),
                    torch.as_tensor(q, dtype=torch.float32), generator=g)
            a, b, c2 = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
            sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c2))
        f = side_fracs(mass(*sims))
        rows[name] = {"fracs": f,
                      "high_over_data": f["high50"] / ref["high50"],
                      "core_over_data": f["core"] / ref["core"]}
        print(f"{name:18s} {f['low50']*100:7.2f} {f['core']*100:7.2f} {f['high50']*100:7.2f} "
              f"{f['high50']/ref['high50']:10.2f} {f['core']/ref['core']:10.2f}")

    rep = {"data_fracs": ref, "arms": rows,
           "question": "is f_tail the knob that makes the simulated peak broader?",
           "reading": ("if core/data approaches 1.0 as f_tail falls, the delivered tail "
                       "budget is simply too large. If it does not move, the extra "
                       "population is not controlled by f_tail and the response's shape "
                       "is wrong for another reason.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
