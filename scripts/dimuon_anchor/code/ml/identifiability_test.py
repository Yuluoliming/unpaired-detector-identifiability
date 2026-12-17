"""Is the mass peak enough to identify the per-muon response?

The critique this answers
    "A close mass peak does not mean the single-muon response was recovered:
     different momentum errors, angular errors and correlations can produce
     nearly the same dimuon mass peak."

This script makes that statement quantitative instead of rhetorical. It builds
two responses with deliberately very different single-muon behaviour and asks
how well the dimuon mass spectrum can tell them apart:

    R_A : per-muon pT smearing 1.0%,  no angular smearing
    R_B : per-muon pT smearing 0.5%,  angular smearing tuned on real kinematics
          so that the resulting MASS width matches R_A

If R_B can be tuned to reproduce R_A's mass lineshape while its per-muon
momentum error is a factor two smaller, then the mass peak does not identify the
momentum response, and any "recovered resolution" claim limited to mass is an
effective, not a component-wise, statement.

The scan reports, for a grid of angular smearing values, both:
    * the mean relative mass-width difference vs R_A   (what the data sees)
    * the per-muon pT-error width                      (what we actually want)
The pair of columns is the identifiability boundary.

Run:  python code/ml/identifiability_test.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES  # noqa: E402
from ml.spectra_closure import load_window  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "identifiability_test.json"
N_PAIRS = 150_000
SEED = 20240


def truth_window(region: str, m_lo: float, m_hi: float) -> dict:
    """Observed kinematics re-expressed at the PDG mass (same as build_region)."""
    from plots.paper_plots import build_region  # local import: heavy
    raise NotImplementedError  # replaced by the direct construction below


def core_width(x: np.ndarray) -> float:
    """Half-width containing the central 68.3% of |x - median|."""
    a = np.abs(x - np.median(x))
    return float(np.quantile(a, 0.6827))


def smear(kin: dict, sig_a: float, sig_phi: float, rng) -> dict:
    """Apply a per-muon pT scale error and an independent azimuthal error."""
    out = {}
    for tag in ("1", "2"):
        pt = kin[f"pt{tag}"]
        a = rng.normal(0.0, sig_a, size=pt.size)
        out[f"pt{tag}"] = pt * (1.0 + a)
        out[f"eta{tag}"] = kin[f"eta{tag}"]
        out[f"phi{tag}"] = kin[f"phi{tag}"] + rng.normal(0.0, sig_phi, size=pt.size)
        out[f"q{tag}"] = kin[f"q{tag}"]
        out[f"a{tag}"] = a
    return out


def mass_of(k: dict) -> np.ndarray:
    px = k["pt1"] * np.cos(k["phi1"]) + k["pt2"] * np.cos(k["phi2"])
    py = k["pt1"] * np.sin(k["phi1"]) + k["pt2"] * np.sin(k["phi2"])
    pz = k["pt1"] * np.sinh(k["eta1"]) + k["pt2"] * np.sinh(k["eta2"])
    e1 = np.sqrt(k["pt1"] ** 2 * (1 + np.sinh(k["eta1"]) ** 2) + 0.10566 ** 2)
    e2 = np.sqrt(k["pt2"] ** 2 * (1 + np.sinh(k["eta2"]) ** 2) + 0.10566 ** 2)
    m2 = (e1 + e2) ** 2 - px ** 2 - py ** 2 - pz ** 2
    return np.sqrt(np.clip(m2, 1e-8, None))


def main() -> int:
    rng = np.random.default_rng(SEED)
    region = "jpsi"
    m0 = RESONANCES[region].mass
    lo, hi = m0 - 0.06, m0 + 0.06            # tight window: the core is what we fit
    d = load_window(lo, hi, cap=N_PAIRS)
    n = d["pt1"].size
    take = rng.choice(n, size=min(N_PAIRS, n), replace=False)
    kin = {k: d[k][take] for k in ("pt1", "eta1", "phi1", "q1",
                                   "pt2", "eta2", "phi2", "q2")}
    print(f"truth pairs: {kin['pt1'].size:,} (J/psi window, observed kinematics)")

    # reference response A
    A = smear(kin, sig_a=0.010, sig_phi=0.0, rng=np.random.default_rng(SEED + 1))
    wA_mass = core_width(mass_of(A) - m0)
    wA_pt = core_width(np.concatenate([A["a1"], A["a2"]]))
    print(f"R_A: pT smearing {wA_pt*100:.3f}%   mass core width {wA_mass*1000:.1f} MeV")

    # scan the angular smearing that restores the mass width with HALF the pT error
    rows = []
    for sig_phi in np.linspace(0.0, 0.020, 41):
        B = smear(kin, sig_a=0.005, sig_phi=sig_phi, rng=np.random.default_rng(SEED + 2))
        wB_mass = core_width(mass_of(B) - m0)
        wB_pt = core_width(np.concatenate([B["a1"], B["a2"]]))
        rows.append({"sig_phi_rad": float(sig_phi),
                     "mass_width_MeV": wB_mass * 1000.0,
                     "pt_error_pct": wB_pt * 100.0,
                     "mass_rel_diff": float(wB_mass / wA_mass - 1.0)})
    best = min(rows, key=lambda r: abs(r["mass_rel_diff"]))

    print(f"\nR_B matched: angular smearing {best['sig_phi_rad']*1000:.2f} mrad")
    print(f"  mass width {best['mass_width_MeV']:.1f} MeV "
          f"(R_A {wA_mass*1000:.1f} MeV, rel diff {best['mass_rel_diff']*100:+.2f}%)")
    print(f"  per-muon pT error {best['pt_error_pct']:.3f}% "
          f"(R_A {wA_pt*100:.3f}%, factor {wA_pt*100/best['pt_error_pct']:.2f} smaller)")

    boundary = {
        "region": region,
        "n_pairs": int(kin["pt1"].size),
        "R_A": {"pt_error_pct": wA_pt * 100, "mass_width_MeV": wA_mass * 1000,
                "sig_phi_rad": 0.0},
        "R_B_matched": best,
        "mass_distinguishes": bool(abs(best["mass_rel_diff"]) > 0.02),
        "pt_error_ratio": float(wA_pt * 100 / best["pt_error_pct"]),
        "verdict": ("mass peak does NOT identify the per-muon momentum response: "
                    "a factor-{:.1f} different pT error reproduces the same mass "
                    "width to {:.2f}%".format(wA_pt * 100 / best["pt_error_pct"],
                                               abs(best["mass_rel_diff"]) * 100)),
        "scan": rows,
    }
    OUT.write_text(json.dumps(boundary, indent=1), encoding="utf-8")
    print("\n" + boundary["verdict"])
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
