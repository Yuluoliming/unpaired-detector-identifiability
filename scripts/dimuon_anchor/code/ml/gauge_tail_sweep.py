"""Sweep the tail fraction against the three gauges instead of the pass count.

The pass count that selected f_tail = 0.06 was shown to move by 15 slices across the
sweep, so it could not choose anything. The gauges can: the simulator's core is 29%
wider than the background-subtracted data, and the tail component is the obvious
suspect. This measures all three gauges for the four trained tail budgets.

A caveat that matters: f_tail was already chosen by looking at results, and choosing it
again against a different metric repeats the same mistake. The sweep is reported as a
sensitivity curve, and the delivered value is left alone.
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

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_tail_sweep.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755
CAP = 250_000
NB = 400
ARMS = {
    "0.02": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v15_ftail002.pt",
    "0.04": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v15_ftail004.pt",
    "0.06": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "0.08": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v15_ftail008.pt",
}


def kin(mu):
    px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
    pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
    return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)


def build(pt, eta, phi):
    return {"px": pt * np.cos(phi), "py": pt * np.sin(phi), "pz": pt * np.sinh(eta)}


def mass(m1, m2):
    e = (np.sqrt(m1["px"] ** 2 + m1["py"] ** 2 + m1["pz"] ** 2 + MU ** 2)
         + np.sqrt(m2["px"] ** 2 + m2["py"] ** 2 + m2["pz"] ** 2 + MU ** 2))
    px, py, pz = m1["px"] + m2["px"], m1["py"] + m2["py"], m1["pz"] + m2["pz"]
    return np.sqrt(np.clip(e ** 2 - px ** 2 - py ** 2 - pz ** 2, 1e-9, None))


def sub_bg(x, lo, hi, side=0.06, seed=7):
    edges = np.linspace(lo, hi, NB + 1)
    h, _ = np.histogram(x, bins=edges)
    c = 0.5 * (edges[:-1] + edges[1:])
    side_sel = np.abs(c - M0) > side
    bg = np.maximum(np.polyval(np.polyfit(c[side_sel], h[side_sel], 2), c), 0.0)
    idx = np.clip(np.searchsorted(edges, x, side="right") - 1, 0, NB - 1)
    keep = np.clip(1 - bg[idx] / np.maximum(h[idx], 1), 0, 1)
    return x[np.random.default_rng(seed).random(x.size) < keep]


def cw(x):
    return float((np.percentile(x, 84) - np.percentile(x, 16)) / 2)


def main() -> int:
    d = load_window(M0 - 0.15, M0 + 0.15, cap=CAP)
    ev = d["event_id"].astype(np.int64)
    iA, iB = np.flatnonzero(ev % 2 == 0), np.flatnonzero(ev % 2 == 1)
    lo, hi = M0 - 0.15, M0 + 0.15
    obs = lambda i: (build(d["pt1"][i], d["eta1"][i], d["phi1"][i]),
                     build(d["pt2"][i], d["eta2"][i], d["phi2"][i]))
    mA = sub_bg(mass(*obs(iA)), lo, hi)
    mB = sub_bg(mass(*obs(iB)), lo, hi)
    tA1, tA2 = rebuild_at_mass_4vec(d["pt1"][iA], d["eta1"][iA], d["phi1"][iA],
                                    d["pt2"][iA], d["eta2"][iA], d["phi2"][iA], M0)
    mT = mass(tA1, tA2)
    floor = {"ks": float(stats.ks_2samp(mA, mB).statistic),
             "w1": float(stats.wasserstein_distance(mA, mB)),
             "w": abs(cw(mA) - cw(mB)) / cw(mA)}
    ident = {"ks": float(stats.ks_2samp(mA, mT).statistic),
             "w1": float(stats.wasserstein_distance(mA, mT)),
             "w": abs(cw(mA) - cw(mT)) / cw(mA)}
    print(f"data core width {cw(mA)*1000:.1f} MeV")
    print(f"floor  ks {floor['ks']:.5f}  w1 {floor['w1']:.5f}  w {floor['w']:.5f}")
    print(f"identity ks {ident['ks']:.5f}  w1 {ident['w1']:.5f}  w {ident['w']:.5f}\n")

    rows = {}
    print(f"{'f_tail':7s} {'core(MeV)':>10s} {'KS gauge':>9s} {'W1 gauge':>10s} {'width gauge':>12s}")
    for ft, ckpt in ARMS.items():
        p = ROOT / ckpt
        if not p.exists():
            print(f"{ft:7s}  missing checkpoint")
            continue
        ck = torch.load(p, map_location="cpu")
        net = NeuralResponse()
        net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
        net.eval()
        sims = []
        for mu, seed in ((tA1, 11), (tA2, 12)):
            pt, eta, phi = kin(mu)
            g = torch.Generator().manual_seed(seed)
            with torch.no_grad():
                abc, _ = net.sample(
                    torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                    torch.as_tensor(eta, dtype=torch.float32),
                    torch.zeros(pt.size, dtype=torch.float32), generator=g)
            a, b, c = (abc[:, 0].numpy(), abc[:, 1].numpy(), abc[:, 2].numpy())
            sims.append(build(np.asarray(pt) * (1 + a), eta + b, phi + c))
        mS = mass(*sims)
        mod = {"ks": float(stats.ks_2samp(mA, mS).statistic),
               "w1": float(stats.wasserstein_distance(mA, mS)),
               "w": abs(cw(mA) - cw(mS)) / cw(mA)}
        g = {k: max(0.0, (mod[k] - floor[k]) / (ident[k] - floor[k]))
             if ident[k] > floor[k] else float("inf") for k in mod}
        rows[ft] = {"core_width_MeV": cw(mS) * 1000, "model": mod, "gauge": g}
        print(f"{ft:7s} {cw(mS)*1000:10.1f} {g['ks']:9.3f} {g['w1']:10.3f} {g['w']:12.3f}")

    rep = {"floor": floor, "identity": ident, "arms": rows,
           "data_core_MeV": cw(mA) * 1000,
           "note": ("a sensitivity curve, not a selection. f_tail was already chosen by "
                    "looking at results once; choosing it again against another metric "
                    "would repeat the mistake."),
           "reading": ("if the gauges improve monotonically as the tail shrinks, the tail "
                       "component is misfitting the data and the fix is to model it "
                       "rather than to widen it.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
