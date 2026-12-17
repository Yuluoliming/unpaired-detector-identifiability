"""Compare the peak shape across checkpoints: K=3 (delivered) against K=1.

The diagnosis says the depleted core comes from a mixture whose component scales spread
across kinematics. A single Gaussian cannot do that. This measures the same shape
diagnostics on both and reports whether K=1 removes the excess.

Run:  python code/ml/peak_shape_compare.py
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "peak_shape_compare.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
ARMS = {
    "K=3 f_tail 0.06 (delivered)": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "K=1 f_tail 0.02": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v19_k1.pt",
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

    def fracs(x):
        return {"low": float(np.mean(x < M0 - 0.05)),
                "core": float(np.mean(np.abs(x - M0) <= 0.05)),
                "high": float(np.mean(x > M0 + 0.05))}

    ref = fracs(data_sig)
    print(f"{'arm':30s} {'low%':>7s} {'core%':>7s} {'high%':>7s} "
          f"{'core/data':>10s} {'high/data':>10s}")
    print(f"{'data':30s} {ref['low']*100:7.2f} {ref['core']*100:7.2f} "
          f"{ref['high']*100:7.2f} {1.0:10.2f} {1.0:10.2f}")
    rows = {"data": ref}
    for name, rel in ARMS.items():
        p = ROOT / rel
        if not p.exists():
            print(f"{name:30s} missing")
            continue
        ck = torch.load(p, map_location="cpu")
        state = ck["state_dict"] if "state_dict" in ck else ck
        k_comp = int(state["head_w.weight"].shape[0])
        hidden = int(state["trunk.0.weight"].shape[0])
        n_layers = sum(1 for key in state if key.startswith("trunk.")
                       and key.endswith(".weight"))
        sig_hi = tuple(float(x) for x in state["sig_hi"].tolist())
        net = NeuralResponse(n_components=k_comp, hidden=hidden,
                             n_layers=n_layers, sig_hi=sig_hi)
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
        f = fracs(mass(*sims))
        rows[name] = f
        print(f"{name:30s} {f['low']*100:7.2f} {f['core']*100:7.2f} {f['high']*100:7.2f} "
              f"{f['core']/ref['core']:10.2f} {f['high']/ref['high']:10.2f}")

    rep = {"data": ref, "arms": rows,
           "question": "does a single-component response restore the data's peak shape?"}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
