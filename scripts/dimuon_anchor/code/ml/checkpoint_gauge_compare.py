"""Which checkpoint should be delivered? Score all three on the gauge.

The pass count cannot arbitrate: v26 is unbiased in the centre (median ratio 0.999) but
more scattered, and the fixed 10% band punishes scatter. The gauge removes the reference
fluctuation and is the metric the paper argues for, so it decides.

    core width gauge, mass KS gauge and W1 gauge for v17 / v22 / v26
"""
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "checkpoint_gauge_compare.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
ARMS = {
    "v17 delivered": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "v22 tight cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v22_tight.pt",
    "v26 cap + mean limits": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt",
    "v27 shape loss + cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v27_shapefix.pt",
    "v28 K=3 delivered config": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v28_k3.pt",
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
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    mA, mB = mass(*obs(iA)), mass(*obs(iB))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                  d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    mT = mass(t1, t2)
    cw = lambda x: float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)

    def gauge(model, ident, floor):
        den = ident - floor
        return float("inf") if den <= 0 else max(0.0, (model - floor) / den)

    floor = {"ks": float(stats.ks_2samp(mA, mB).statistic),
             "w1": float(stats.wasserstein_distance(mA, mB)),
             "w": abs(cw(mA) - cw(mB)) / cw(mA)}
    ident = {"ks": float(stats.ks_2samp(mA, mT).statistic),
             "w1": float(stats.wasserstein_distance(mA, mT)),
             "w": abs(cw(mA) - cw(mT)) / cw(mA)}
    print(f"{'arm':26s} {'KS gauge':>9s} {'W1 gauge':>9s} {'width gauge':>12s} "
          f"{'sum':>7s}")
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
        mod = {"ks": float(stats.ks_2samp(mA, mS).statistic),
               "w1": float(stats.wasserstein_distance(mA, mS)),
               "w": abs(cw(mA) - cw(mS)) / cw(mA)}
        gg = {k: gauge(mod[k], ident[k], floor[k]) for k in mod}
        rows[name] = {"model": mod, "gauge": gg, "sum": sum(gg.values())}
        print(f"{name:26s} {gg['ks']:9.3f} {gg['w1']:9.3f} {gg['w']:12.3f} "
              f"{sum(gg.values()):7.3f}")

    best = min(rows, key=lambda k: rows[k]["sum"])
    print(f"\n  lowest summed gauge: {best}")
    rep = {"arms": rows, "best_by_summed_gauge": best,
           "note": ("the three gauges are not independent -- they all probe the mass "
                    "distribution -- so the sum is a convenience for ranking, not a "
                    "statistic")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
