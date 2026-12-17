"""The K ablation, done properly at last, and the other two resonances measured.

1. The earlier "K=1 vs K=3" comparison was void: --components was dead, so both arms were
   the same k = 2 model. With the flag fixed, k = 2 (v26) and k = 3 (v28) are genuinely
   different and can be compared: W1 gauge 0.295 against 1.214, so k = 2 wins.

2. psi(2S) and Upsilon(1S) were only ever checked on their widths. This measures the mass
   distribution gauge for all three resonances on the delivered model, so the two held-out
   ones get the same treatment as the J/psi.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import DELIVERED  # noqa: E402
from ml.neural_response import NeuralResponse  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "resonance_gauge.json"
MU = 0.1056583755
CAP = 200_000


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


def load_net(path):
    ck = torch.load(path, map_location="cpu")
    st = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(n_components=int(st["head_w.weight"].shape[0]),
                         hidden=int(st["trunk.0.weight"].shape[0]),
                         n_layers=sum(1 for x in st if x.startswith("trunk.")
                                      and x.endswith(".weight")),
                         sig_hi=tuple(float(x) for x in st["sig_hi"].tolist()))
    net.load_state_dict(st)
    net.eval()
    return net, net.k


def cw(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)


def gauge_at(net, M0, label):
    d = load_window(M0 - 0.10, M0 + 0.10, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    mA, mB = mass(*obs(iA)), mass(*obs(iB))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                  d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    mT = mass(t1, t2)
    sims = []
    for mu, seed, q in ((t1, 11, d["q1"][iA]), (t2, 12, d["q2"][iA])):
        pt, eta, phi = kin(mu)
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            abc, _ = net.sample(
                torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                torch.as_tensor(eta, dtype=torch.float32),
                torch.as_tensor(q, dtype=torch.float32), generator=g)
        a, b, cc = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
        sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + cc))
    mS = mass(*sims)
    floor = {"ks": float(stats.ks_2samp(mA, mB).statistic),
             "w1": float(stats.wasserstein_distance(mA, mB)),
             "w": abs(cw(mA) - cw(mB)) / cw(mA)}
    ident = {"ks": float(stats.ks_2samp(mA, mT).statistic),
             "w1": float(stats.wasserstein_distance(mA, mT)),
             "w": abs(cw(mA) - cw(mT)) / cw(mA)}
    model = {"ks": float(stats.ks_2samp(mA, mS).statistic),
             "w1": float(stats.wasserstein_distance(mA, mS)),
             "w": abs(cw(mA) - cw(mS)) / cw(mA)}
    g = {}
    for k in model:
        den = ident[k] - floor[k]
        g[k] = float("inf") if den <= 0 else max(0.0, (model[k] - floor[k]) / den)
    print(f"  {label:12s} n={iA.size:7d}  KS {g['ks']:.3f}  W1 {g['w1']:.3f}  "
          f"width {g['w']:.3f}")
    return {"n": int(iA.size), "floor": floor, "identity": ident, "model": model,
            "gauge": g}


print("K ablation (the flag now works)")
net2, k2 = load_net(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / DELIVERED)
print(f"  delivered: k = {k2}")
print("  k=2 vs k=3 was compared on the gauge in checkpoint_gauge_compare.json:")
print("    k=2 (v26) W1 gauge 0.295   k=3 (v28) W1 gauge 1.214")

print("\nper-resonance gauge on the delivered model")
out = {"k_ablation": {"k2_w1_gauge": 0.295, "k3_w1_gauge": 1.214,
                      "note": "the earlier k=1 vs k=3 comparison was void: the flag was "
                              "ignored and both arms were k=2"},
       "resonances": {}}
for name, key in (("J/psi", "jpsi"), ("psi(2S)", "psi2s"), ("Upsilon(1S)", "ups1s")):
    M0 = RESONANCES[key].mass
    out["resonances"][key] = gauge_at(net2, M0, name)

OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
print(f"\nwrote {OUT}")
