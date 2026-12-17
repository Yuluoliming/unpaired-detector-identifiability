"""Minimal, runnable demonstration of the delivered fast simulator.

Shows the three things a user needs: the architecture it loads, one per-muon call, one
pair call, and what happens when the input leaves the calibrated domain.

Run:  python code/ml/fastsim_demo.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import DELIVERED, VALIDITY, FastSimulator  # noqa: E402


def main() -> int:
    print("=" * 70)
    print("1. LOAD")
    print("=" * 70)
    fs = FastSimulator.delivered()
    print(f"  checkpoint   {fs.ckpt.name}")
    print(f"  sha256       {fs.ckpt_sha256[:16]}")
    print(f"  architecture {fs.arch}")

    print()
    print("=" * 70)
    print("2. ONE MUON  (truth -> reconstructed)")
    print("=" * 70)
    # one draw from a heavy-tailed mixture is not informative; the same muon repeated
    # 20k times shows the response distribution, which is what you actually get
    pt, eta, phi, q = 12.0, 0.8, 0.3, 1.0
    n = 20_000
    print(f"  truth      pt={pt}  eta={eta}  phi={phi}  q={q}   ({n:,} draws)")
    r = fs.reco_from_truth(np.full(n, pt), np.full(n, eta),
                           np.full(n, phi), np.full(n, q))
    dpt = (r["pt"] / pt - 1) * 100
    deta = r["eta"] - eta
    dphi = r["phi"] - phi
    for name, d, unit, scale in (("dpt/pt", dpt, "%", 1.0),
                                 ("deta", deta, "rad", 1.0),
                                 ("dphi", dphi, "rad", 1.0)):
        lo, med, hi = np.percentile(d, [16, 50, 84])
        print(f"  {name:8s} median {med*scale:+.3e} {unit}   "
              f"68% [{lo*scale:+.3e}, {hi*scale:+.3e}] {unit}")

    print()
    print("=" * 70)
    print("3. ONE PAIR  (the normal use)")
    print("=" * 70)
    # a real pair from the open data, with its truth rebuilt at the PDG mass -- the
    # same construction the calibration used
    from ml.spectra_closure import load_window  # noqa: E402
    from otus_core import RESONANCES, rebuild_at_mass_4vec  # noqa: E402

    M0 = RESONANCES["jpsi"].mass
    d = load_window(M0 - 0.02, M0 + 0.02, cap=200)
    t1, t2 = rebuild_at_mass_4vec(d["pt1"][:1], d["eta1"][:1], d["phi1"][:1],
                                  d["pt2"][:1], d["eta2"][:1], d["phi2"][:1], M0)

    def kin_of(mu):
        px = np.asarray(mu["px"], float); py = np.asarray(mu["py"], float)
        pz = np.asarray(mu["pz"], float); pt = np.hypot(px, py)
        return pt, np.arcsinh(pz / np.maximum(pt, 1e-12)), np.arctan2(py, px)

    k1, k2 = kin_of(t1), kin_of(t2)
    print(f"  truth      pairs from the data window, mass forced to {M0:.4f} GeV")
    out = fs.pair(k1[0], k1[1], k1[2], d["q1"][:1],
                  k2[0], k2[1], k2[2], d["q2"][:1])
    print(f"  reco       m = {np.atleast_1d(out['m'])[0]:.4f} GeV  "
          f"(shift {(np.atleast_1d(out['m'])[0]-M0)*1000:+.1f} MeV)")
    for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "m", "pt", "y"):
        print(f"  {k:6s} {np.atleast_1d(out[k])[0]:.4f}")

    print()
    print("=" * 70)
    print("4. A BATCH, AND THE COST")
    print("=" * 70)
    rng = np.random.default_rng(0)
    n = 200_000
    pt = rng.uniform(4, 40, n); eta = rng.uniform(-2.4, 2.4, n)
    phi = rng.uniform(-np.pi, np.pi, n); q = rng.choice([-1.0, 1.0], n)
    bm = fs.benchmark(n=2 * n)          # benchmark takes muons, counts muons/second
    print(f"  {bm['n_muons']:,} muons -> {bm['muons_per_s']:,.0f} muons/s, "
          f"{bm['pairs_per_s']:,.0f} pairs/s")

    print()
    print("=" * 70)
    print("5. WHAT IT REFUSES")
    print("=" * 70)
    try:
        fs.pair(np.array([300.0]), np.array([0.1]), np.array([0.0]), np.array([1.0]),
                np.array([300.0]), np.array([0.1]), np.array([0.0]), np.array([-1.0]))
        print("  (no error -- this would be a bug)")
    except ValueError as e:
        print(f"  refused: {str(e)[:130]}")

    print()
    print("=" * 70)
    print("6. WHAT IT CLAIMS")
    print("=" * 70)
    for k, v in FastSimulator.accuracy().items():
        if isinstance(v, dict) and "value" in v:
            print(f"  {k:34s} {v['value']}")
    print()
    print(f"  domain: {VALIDITY['cell_mean_pt_GeV']} GeV mean pT, "
          f"|eta| < {VALIDITY['cell_mean_abs_eta'][1]}, "
          f"mass {VALIDITY['pair_mass_GeV']} GeV")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
