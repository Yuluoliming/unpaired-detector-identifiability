"""Compare like with like: add the measured background to the simulation.

Every earlier shape comparison subtracted the background from the DATA, which removes the
data's own tails and makes the simulator look tail-heavy relative to it. That is the same
class of error as the core-width measurement: the subtraction is not neutral.

The correct construction is the other way round. Measure the background from the data
sidebands, add it to the simulated histogram, and compare against the raw data. Nothing
is removed, so nothing is distorted.

    expected data = N_signal * sim_shape + background(m)

with the two normalisations fitted. Only then are the core fractions comparable.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "shape_with_background.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
ARMS = {
    "v17 delivered (old loss)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "v19 K=1": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v19_k1.pt",
    "v20 position fixed": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v20_pos.pt",
    "v21 position + skew": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v21_skew.pt",
    "v22 tight angular cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v22_tight.pt",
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

    lo, hi, nb = M0 - 0.15, M0 + 0.15, 300
    edges = np.linspace(lo, hi, nb + 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    h_data, _ = np.histogram(data, bins=edges)
    side = np.abs(c - M0) > 0.06
    bg = np.maximum(np.polyval(np.polyfit(c[side], h_data[side], 2), c), 0.0)
    print(f"raw data: {data.size:,} pairs, background integral "
          f"{bg.sum()/h_data.sum()*100:.1f}% of the window")

    def fracs_from_hist(h):
        inb = (np.abs(c - M0) <= 0.05)
        return {"low": float(h[c < M0 - 0.05].sum() / h.sum()),
                "core": float(h[inb].sum() / h.sum()),
                "high": float(h[c > M0 + 0.05].sum() / h.sum())}

    ref = fracs_from_hist(h_data)
    print(f"\n{'arm':30s} {'low%':>7s} {'core%':>7s} {'high%':>7s} "
          f"{'core/data':>10s} {'high/data':>10s}")
    print(f"{'RAW data':30s} {ref['low']*100:7.2f} {ref['core']*100:7.2f} "
          f"{ref['high']*100:7.2f} {1.0:10.2f} {1.0:10.2f}")
    rows = {"raw_data": ref}
    for name, rel in ARMS.items():
        p = ROOT / rel
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu")
        state = ck["state_dict"] if "state_dict" in ck else ck
        net = NeuralResponse(n_components=int(state["head_w.weight"].shape[0]),
                             hidden=int(state["trunk.0.weight"].shape[0]),
                             n_layers=sum(1 for x in state if x.startswith("trunk.")
                                          and x.endswith(".weight")),
                             sig_hi=tuple(float(x) for x in state["sig_hi"].tolist()))
        net.load_state_dict(state)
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
            a, b, cc = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
            sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + cc))
        h_sim, _ = np.histogram(mass(*sims), bins=edges)
        # scale the signal to the data's peak region after adding the background
        inb = np.abs(c - M0) <= 0.05
        n_sig = (h_data[inb].sum() - bg[inb].sum()) / max(h_sim[inb].sum(), 1) * h_sim.sum()
        h_exp = h_sim * (n_sig / max(h_sim.sum(), 1)) + bg
        f = fracs_from_hist(h_exp)
        rows[name] = f
        print(f"{name:30s} {f['low']*100:7.2f} {f['core']*100:7.2f} {f['high']*100:7.2f} "
              f"{f['core']/ref['core']:10.2f} {f['high']/ref['high']:10.2f}")

    rep = {"raw_data": ref, "arms": rows,
           "construction": "expected = N_signal * sim_shape + quadratic background(m), "
                           "compared against the raw data histogram",
           "why": ("subtracting the background from the data removes the data's own "
                   "tails and biases every shape comparison against the simulator; "
                   "adding it to the simulation keeps both distributions intact")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
