"""Re-derive the Z anchor with the Lorentzian width fixed to the PDG value.

WHY THIS EXISTS
---------------
The anchor table quoted sigma = 806.7 MeV for the Z, obtained from a Voigt fit
in which the Lorentzian width gamma was a FREE parameter. That fit returned
gamma = 1.9976 GeV, 20% below the PDG width 2.4952 GeV. In a Voigt the Gaussian
and Lorentzian widths are partially degenerate, so the quoted "Gaussian part"
was not the detector resolution.

Cross-check performed before changing anything: the model-independent FWHM of
the background-subtracted Z peak is 4.48 GeV, while Voigt(0.807, 1.998) predicts
3.18 GeV (23% too narrow) and a prior-based deconvolution predicts 4.70 GeV
(5% too wide). The fixed-gamma fit moves sigma to ~1477 MeV.

This script redoes the Z anchor per |eta| slice with gamma fixed, reports both
definitions side by side, and re-tests the "sigma_m/mu is mass independent"
statement now that the Z entry has moved.

Run:  python code/anchor_z_fixed.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy import optimize
from scipy.special import voigt_profile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from plots.style import (C, apply_style, note, ratio_panels, savefig,  # noqa: E402
                         FIGSIZE_WIDE)

HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring"
GAMMA_PDG = 2.4952          # PDG Z total width [GeV]
ETA_EDGES = [0.0, 0.6, 1.2, 1.8, 2.4]
FIT_LO, FIT_HI = 75.0, 108.0


def load_z():
    with np.load(HISTS) as z:
        edges = z["m_edges_z"].astype(np.float64)
        h = np.asarray(z["h_z"], dtype=np.float64)
    return edges, h


def fit_voigt(centers, counts, gamma_fixed: float | None):
    """Voigt (+quadratic background) fit.

    When gamma_fixed is given the Lorentzian width is REMOVED from the parameter
    vector instead of being pinned by a zero-width bound: scipy requires the
    lower bound to be strictly below the upper one, and lo == hi raises
    "Each lower bound must be strictly less than each upper bound".
    """
    m = (centers >= FIT_LO) & (centers <= FIT_HI)
    x, y = centers[m], counts[m]
    if y.sum() < 2000:
        return None
    x0 = float(x.mean())
    base = float(np.percentile(y, 20))
    peak = float(max(y.max() - base, 1.0))

    if gamma_fixed is None:
        def model(xx, A, mu, sig, gam, b0, b1, b2):
            d = xx - x0
            return (A * voigt_profile(xx - mu, np.abs(sig), gam / 2.0)
                    + b0 + b1 * d + b2 * d * d)
        p0 = [peak, 91.0, 0.8, GAMMA_PDG, base, 0.0, 0.0]
        lo = [0.0, 88.0, 0.02, 0.2, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 94.0, 3.0, 8.0, np.inf, np.inf, np.inf]
        npar = 7
    else:
        def model(xx, A, mu, sig, b0, b1, b2):
            d = xx - x0
            return (A * voigt_profile(xx - mu, np.abs(sig), gamma_fixed / 2.0)
                    + b0 + b1 * d + b2 * d * d)
        p0 = [peak, 91.0, 0.8, base, 0.0, 0.0]
        lo = [0.0, 88.0, 0.02, 0.0, -np.inf, -np.inf]
        hi = [np.inf, 94.0, 3.0, np.inf, np.inf, np.inf]
        npar = 6
    try:
        popt, pcov = optimize.curve_fit(
            model, x, y, p0=p0, bounds=(lo, hi), maxfev=400000,
            sigma=np.sqrt(np.maximum(y, 1.0)), absolute_sigma=True)
    except Exception as exc:  # noqa: BLE001
        print(f"    fit failed: {exc}")
        return None
    err = np.sqrt(np.diag(pcov))
    chi2 = float(np.sum(((model(x, *popt) - y) / np.sqrt(np.maximum(y, 1.0))) ** 2))
    if gamma_fixed is None:
        A, mu, sig, gam, b0, b1, b2 = popt
        mu_err, sig_err, gam_err = err[1], err[2], err[3]
    else:
        A, mu, sig, b0, b1, b2 = popt
        gam, gam_err = gamma_fixed, 0.0
        mu_err, sig_err = err[1], err[2]
    return {"mu": float(mu), "mu_err": float(mu_err),
            "sigma": float(abs(sig)), "sigma_err": float(sig_err),
            "gamma": float(gam), "gamma_err": float(gam_err),
            "chi2_ndf": chi2 / max(len(x) - npar, 1), "n_counts": float(y.sum())}


def main() -> int:
    apply_style()
    OUT.mkdir(parents=True, exist_ok=True)
    edges, h = load_z()
    centers = 0.5 * (edges[:-1] + edges[1:])
    # h is (mass, |eta|, pT): sum over pT for the per-|eta| inclusive spectrum
    per_eta = h.sum(axis=2)
    inclusive = per_eta.sum(axis=1)

    rows = []
    for i in range(per_eta.shape[1]):
        free = fit_voigt(centers, per_eta[:, i], None)
        fixed = fit_voigt(centers, per_eta[:, i], GAMMA_PDG)
        rows.append({"eta_bin": [ETA_EDGES[i], ETA_EDGES[i + 1]],
                     "free_gamma": free, "fixed_gamma": fixed})
        if free and fixed:
            print(f"  |eta| {ETA_EDGES[i]:.1f}-{ETA_EDGES[i+1]:.1f}: "
                  f"free sigma {free['sigma']*1000:7.1f} MeV (gamma "
                  f"{free['gamma']:.3f}, chi2/ndf {free['chi2_ndf']:5.2f})  ->  "
                  f"fixed sigma {fixed['sigma']*1000:7.1f} MeV "
                  f"(chi2/ndf {fixed['chi2_ndf']:5.2f})")
    inc_free = fit_voigt(centers, inclusive, None)
    inc_fixed = fit_voigt(centers, inclusive, GAMMA_PDG)
    print(f"\n  inclusive: free sigma {inc_free['sigma']*1000:.1f} MeV "
          f"(gamma {inc_free['gamma']:.4f})  ->  fixed sigma "
          f"{inc_fixed['sigma']*1000:.1f} MeV")

    # ---- mass independence re-test with the corrected Z -------------------
    summ = json.loads(SUMMARY.read_text(encoding="utf-8"))
    mass_curves = {}
    for r in ("jpsi", "psi2s", "ups1s"):
        f = summ["regions"][r]["inclusive"].get("fit")
        if f:
            mass_curves[r] = {"mu": f["mu"], "sigma": f["sigma"],
                              "sigma_over_mu": f["sigma"] / f["mu"]}
    z_old = summ["regions"]["z"]["inclusive"]["fit"]
    result = {
        "gamma_pdg_GeV": GAMMA_PDG,
        "inclusive": {"free_gamma": inc_free, "fixed_gamma": inc_fixed,
                      "old_table_value_MeV": z_old["sigma"] * 1000,
                      "old_fit_gamma": z_old.get("gamma")},
        "per_eta": rows,
        "mass_independence": {
            "old_Z_sigma_over_mu": z_old["sigma"] / z_old["mu"],
            "new_Z_sigma_over_mu": inc_fixed["sigma"] / inc_fixed["mu"],
            "other_resonances_sigma_over_mu": {k: v["sigma_over_mu"]
                                               for k, v in mass_curves.items()},
        },
        "verdict": None,
    }
    vals = list(result["mass_independence"]
                ["other_resonances_sigma_over_mu"].values())
    vals.append(result["mass_independence"]["new_Z_sigma_over_mu"])
    spread = max(vals) / min(vals)
    result["mass_independence"]["spread_factor"] = spread
    result["verdict"] = (
        "PASS: sigma/mu stays within 25% across 3.1-91.2 GeV"
        if spread <= 1.25 else
        f"FAIL: sigma/mu spans a factor {spread:.2f} across 3.1-91.2 GeV; the "
        f"mass-independence statement must be withdrawn for the inclusive "
        f"comparison and re-derived per |eta| with matched acceptance")
    print(f"\n  sigma/mu spread over the five resonances: factor {spread:.2f}")
    print(f"  VERDICT: {result['verdict']}")

    (OUT / "z_anchor_corrected.json").write_text(
        json.dumps(result, indent=1), encoding="utf-8")

    # ---- figure ----------------------------------------------------------
    fig, (ax, axr) = ratio_panels(figsize=FIGSIZE_WIDE, ylim=(0.3, 2.0),
                                  yticks=[0.5, 1.0, 1.5, 2.0])
    xs = [0.5 * (b["eta_bin"][0] + b["eta_bin"][1]) for b in rows
          if b["free_gamma"] and b["fixed_gamma"]]
    sf = [b["free_gamma"]["sigma"] * 1000 for b in rows
          if b["free_gamma"] and b["fixed_gamma"]]
    sx = [b["fixed_gamma"]["sigma"] * 1000 for b in rows
          if b["free_gamma"] and b["fixed_gamma"]]
    ax.plot(xs, sf, "o", color=C["model"], label=r"Voigt, $\gamma$ free")
    ax.plot(xs, sx, "s", color=C["model_alt"],
            label=rf"Voigt, $\gamma$ fixed = {GAMMA_PDG} GeV")
    ax.set_yscale("log")
    ax.set_ylabel(r"$\sigma_Z$ [MeV]")
    ax.set_xlabel(r"$|\eta|$")
    ax.legend(loc="upper left")
    note(ax, "free-$\\gamma$ fit: $\\Gamma=2.00$ GeV (20% below PDG 2.50),\n"
             "giving $\\sigma_Z=828$ MeV; fixed-$\\Gamma$ fit: $\\sigma_Z=1477$ MeV.\n"
             "The two differ by 44% because the width is degenerate\n"
             "with the assumed line shape.",
         where="br")
    axr.plot(xs, np.array(sx) / np.array(sf), "s", color=C["model_alt"])
    axr.set_ylabel(r"fix / free", fontsize=10)
    axr.set_ylim(0.3, 2.0)
    axr.set_yticks([0.5, 1.0, 1.5, 2.0])
    paths = savefig(fig, "z_anchor_gamma_fix", subdir="anchoring")
    print(f"\nwrote {OUT/'z_anchor_corrected.json'}")
    for p in paths:
        print(f"wrote {p}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
