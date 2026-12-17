"""Does v26 remove the catastrophic tail? Measure mass preservation per checkpoint.

v17's signature defect was 5.3% of pairs landing beyond +-150 MeV from the truth mass,
worst +6 GeV, driven by a component angular scale capped at 0.35. v26 caps it at 0.01 and
adds the mean-residual hinge. If the tail is really gone, the W1 gauge of 2.04 should
have collapsed -- and it did, to 0.30. This confirms it on the observable itself.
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "mass_preservation_compare.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
ARMS = {
    "v17 delivered": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "v26 cap + mean limits": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt",
    "v27 shape loss + cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v27_shapefix.pt",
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
    d = load_window(M0 - 0.15, M0 + 0.15, cap=60_000)
    i = np.arange(min(20_000, d["m"].size))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][i], d["eta1"][i], d["phi1"][i],
                                  d["pt2"][i], d["eta2"][i], d["phi2"][i], M0)
    k1, k2 = kin(t1), kin(t2)

    print(f"{'arm':24s} {'median':>9s} {'68% band':>20s} {'>150MeV':>9s} {'worst':>9s}")
    rows = {}
    for name, rel in ARMS.items():
        p = ROOT / rel
        if not p.exists():
            continue
        ck = torch.load(p, map_location="cpu")
        st = ck["state_dict"] if "state_dict" in ck else ck
        net = NeuralResponse(n_components=int(st["head_w.weight"].shape[0]),
                             hidden=int(st["trunk.0.weight"].shape[0]),
                             n_layers=sum(1 for x in st if x.startswith("trunk.")
                                          and x.endswith(".weight")),
                             sig_hi=tuple(float(x) for x in st["sig_hi"].tolist()))
        net.load_state_dict(st)
        net.eval()
        sims = []
        for mu, seed, q in ((t1, 11, d["q1"][i]), (t2, 12, d["q2"][i])):
            pt, eta, phi = kin(mu)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                abc, _ = net.sample(
                    torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                    torch.as_tensor(eta, dtype=torch.float32),
                    torch.as_tensor(q, dtype=torch.float32), generator=g)
            a, b, cc = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
            sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + cc))
        dm = mass(*sims) - M0
        r = {"median_MeV": float(np.median(dm) * 1000),
             "p16_MeV": float(np.percentile(dm, 16) * 1000),
             "p84_MeV": float(np.percentile(dm, 84) * 1000),
             "beyond_150MeV_pct": float(np.mean(np.abs(dm) > 0.15) * 100),
             "worst_GeV": float(dm[np.argmax(np.abs(dm))])}
        rows[name] = r
        print(f"{name:24s} {r['median_MeV']:+8.2f} "
              f"[{r['p16_MeV']:+8.1f},{r['p84_MeV']:+8.1f}] "
              f"{r['beyond_150MeV_pct']:8.2f}% {r['worst_GeV']:+8.3f}")

    rep = {"arms": rows, "truth_mass_GeV": M0,
           "reading": ("the tail was produced by the 35% angular cap; tightening it and "
                       "bounding the mean residual should collapse both the outlier "
                       "fraction and the worst case")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
