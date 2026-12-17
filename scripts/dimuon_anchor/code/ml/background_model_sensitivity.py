"""Is the 7% shape distortion robust to the background model, or is it the background?

The window carries 47% background, and every shape number is computed against a
background model. A quadratic fitted to sidebands is an assumption, not a measurement. If
the core and high-side ratios move by more than the effect when the background model is
changed, then the distortion is not a property of the simulator and there is nothing to
fix.

Four background models, same simulator, same data:
    linear, quadratic, cubic, and a wider sideband window with a quadratic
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "background_model_sensitivity.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
from ml.fastsim import DELIVERED  # noqa: E402
CKPT = "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / Path(DELIVERED)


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
    ck = torch.load(ROOT / CKPT, map_location="cpu")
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
    sim = mass(*sims)

    lo, hi, nb = M0 - 0.15, M0 + 0.15, 300
    edges = np.linspace(lo, hi, nb + 1)
    c = 0.5 * (edges[:-1] + edges[1:])
    h_data, _ = np.histogram(data, bins=edges)
    h_sim, _ = np.histogram(sim, bins=edges)

    models = {
        "linear": (1, 0.06),
        "quadratic": (2, 0.06),
        "cubic": (3, 0.06),
        "quadratic, wide sideband": (2, 0.10),
    }
    rows = {}
    print(f"{'background':26s} {'core/data':>10s} {'high/data':>10s} {'low/data':>10s}")
    for name, (deg, side) in models.items():
        sel = np.abs(c - M0) > side
        bg = np.maximum(np.polyval(np.polyfit(c[sel], h_data[sel], deg), c), 0.0)
        inb = np.abs(c - M0) <= 0.05
        n_sig = (h_data[inb].sum() - bg[inb].sum()) / max(h_sim[inb].sum(), 1) * h_sim.sum()
        h_exp = h_sim * (n_sig / max(h_sim.sum(), 1)) + bg
        f_data = {"low": h_data[c < M0 - 0.05].sum() / h_data.sum(),
                  "core": h_data[inb].sum() / h_data.sum(),
                  "high": h_data[c > M0 + 0.05].sum() / h_data.sum()}
        f_exp = {"low": h_exp[c < M0 - 0.05].sum() / h_exp.sum(),
                 "core": h_exp[inb].sum() / h_exp.sum(),
                 "high": h_exp[c > M0 + 0.05].sum() / h_exp.sum()}
        r = {"core": f_exp["core"] / f_data["core"],
             "high": f_exp["high"] / f_data["high"],
             "low": f_exp["low"] / f_data["low"]}
        rows[name] = r
        print(f"{name:26s} {r['core']:10.3f} {r['high']:10.3f} {r['low']:10.3f}")

    core = [v["core"] for v in rows.values()]
    high = [v["high"] for v in rows.values()]
    span_core = max(core) - min(core)
    span_high = max(high) - min(high)
    print(f"\n  spread across background models: core {span_core:.3f}, "
          f"high {span_high:.3f}")
    verdict = ("background-limited: the model-to-model spread is comparable to the "
               "deviation, so the distortion is not established"
               if span_core > 0.03 or span_high > 0.10 else
               "robust: the deviation survives every background model")
    print(f"  -> {verdict}")

    rep = {"models": rows, "spread": {"core": span_core, "high": span_high},
           "verdict": verdict,
           "why": ("the window is 47% background; a sideband-fitted polynomial is an "
                   "assumption. If the answer moves as much as the effect, the effect is "
                   "not measurable with this background treatment.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
