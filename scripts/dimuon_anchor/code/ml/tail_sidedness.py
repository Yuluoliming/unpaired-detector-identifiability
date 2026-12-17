"""Where does the simulated mass distribution put its excess?

The mode sits 7.5 MeV below the data's while the median agrees to 0.5 MeV, which means
the simulator's peak is broader, not displaced. The figure also shows the simulator above
the data on the high-mass side. This measures the population on each side of the peak so
the fix can target the right tail.

Physics expectation: final-state radiation removes energy, so a real resonance tail is on
the LOW side. A symmetric tail in the response therefore manufactures a high-side tail the
data does not have.
"""
import json
import sys
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402
from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "tail_sidedness.json"
M0 = RESONANCES["jpsi"].mass
MU = 0.1056583755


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
    d = load_window(M0 - 0.15, M0 + 0.15, cap=300_000)
    data = mass(build(d["pt1"], d["eta1"], d["phi1"]),
                build(d["pt2"], d["eta2"], d["phi2"]))
    t1, t2 = rebuild_at_mass_4vec(d["pt1"], d["eta1"], d["phi1"],
                                  d["pt2"], d["eta2"], d["phi2"], M0)
    k1, k2 = kin(t1), kin(t2)
    fs = FastSimulator(strict=False)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sim = fs.pair(k1[0], k1[1], k1[2], d["q1"], k2[0], k2[1], k2[2], d["q2"])["m"]

    # sideband-subtracted data, so signal is compared with signal
    lo, hi = M0 - 0.15, M0 + 0.15
    edges = np.linspace(lo, hi, 301)
    h, _ = np.histogram(data, bins=edges)
    c = 0.5 * (edges[:-1] + edges[1:])
    side = np.abs(c - M0) > 0.06
    bg = np.maximum(np.polyval(np.polyfit(c[side], h[side], 2), c), 0.0)
    idx = np.clip(np.searchsorted(edges, data, side="right") - 1, 0, 300 - 1)
    keep = np.clip(1 - bg[idx] / np.maximum(h[idx], 1), 0, 1)
    data_sig = data[np.random.default_rng(5).random(data.size) < keep]
    print(f"data {data.size:,} -> {data_sig.size:,} after sideband subtraction")
    print(f"sim  {sim.size:,}")

    print(f"\n{'region':26s} {'data':>8s} {'sim':>8s} {'sim/data':>9s}")
    rows = {}
    for name, sel in (("below peak -50 MeV", lambda x: x < M0 - 0.05),
                      ("below peak -150 MeV", lambda x: x < M0 - 0.15),
                      ("within +-50 MeV", lambda x: np.abs(x - M0) <= 0.05),
                      ("above peak +50 MeV", lambda x: x > M0 + 0.05),
                      ("above peak +150 MeV", lambda x: x > M0 + 0.15)):
        fd = float(np.mean(sel(data_sig)))
        fs_ = float(np.mean(sel(sim)))
        rows[name] = {"data": fd, "sim": fs_, "ratio": fs_ / fd if fd > 0 else float("inf")}
        print(f"{name:26s} {fd*100:7.3f}% {fs_*100:7.3f}% {fs_/fd if fd>0 else float('inf'):9.2f}")

    hi_ratio = rows["above peak +50 MeV"]["ratio"]
    lo_ratio = rows["below peak -50 MeV"]["ratio"]
    print(f"\n  high-side excess is {hi_ratio:.2f}x the data; low-side is {lo_ratio:.2f}x")
    verdict = ("the excess is on the HIGH side, which final-state radiation cannot "
               "produce: a symmetric response tail manufactures it"
               if hi_ratio > lo_ratio * 1.3 else
               "the excess is not strongly one-sided")
    print(f"  -> {verdict}")

    rep = {"regions": rows, "n_data_signal": int(data_sig.size), "n_sim": int(sim.size),
           "high_side_ratio": hi_ratio, "low_side_ratio": lo_ratio,
           "verdict": verdict,
           "physics": ("final-state radiation removes energy from the pair, so a true "
                       "resonance tail is on the low-mass side. The response's tail "
                       "component is symmetric in (dpt, deta, dphi), so it puts equal "
                       "population on both sides and manufactures a high-side tail."),
           "fix_direction": ("constrain the tail component to a negative pT bias (energy "
                             "loss) instead of a symmetric one; that is the physics the "
                             "tail is standing in for.")}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
