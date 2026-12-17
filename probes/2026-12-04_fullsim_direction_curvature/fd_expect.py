# -*- coding: utf-8 -*-
"""What pivot radius should a tracker like the CMS barrel have?  (probe; CPU; no data, no simulation sample)

Label: probe, sandbox; my check (Fable).  A back-of-envelope track fit, written BEFORE the full simulation is read
(fd_measure.py), so that the reading there has an expectation to be compared with.

Definition.  In the transverse plane a stiff track is  y(r) = d0 + phi0 r + kappa r^2 / 2.  A fit returns (d0, phi0,
kappa) with a covariance C.  The direction at radius r is phi0 + kappa r, and it is uncorrelated with kappa at
    r_p = - C[phi0, kappa] / C[kappa, kappa]                      (the pivot radius)
so the error of the direction at the beam line is  d(phi0) = - r_p d(kappa) + (a part independent of kappa).
With B along +z,  kappa = - q KB / pT,  hence  d(phi0) = + KB r_p d(q / pT):  the slope fd_measure.py reads.

Model (generalised least squares, which is what a Kalman filter with smoothing computes for a linear model):
    hits at the radii below, Gaussian r-phi resolutions;
    multiple scattering in every layer and in two passive layers, thin-scatterer approximation, Highland formula
        theta0 = 13.6 MeV / p * sqrt(x / X0) * (1 + 0.038 ln(x / X0)),
    projected on the transverse plane at pseudorapidity eta:  theta0_phi = 13.6 MeV / pT * sqrt(x cosh(eta)) * (1 + ...);
    V_ij = sigma_i^2 delta_ij + sum_k theta0_k^2 (r_i - rho_k)+ (r_j - rho_k)+ ;   C = (A^T V^-1 A)^-1, A_i = (1, r_i, r_i^2 / 2).
Geometry and material: CMS barrel as built for 2012, numbers from memory of the detector paper (JINST 3 S08004):
    pixel barrel 4.4, 7.3, 10.2 cm; TIB 25.5, 33.9, 41.9, 49.8 cm; TOB 60.8, 69.2, 78.0, 86.8, 96.5, 108.0 cm;
    r-phi resolutions 10 um (pixel), pitch / sqrt(12) for the strips (23, 35, 53 um);
    material about 0.4 X0 in total at eta = 0, shared as below.
They are NOT looked up again here: the variations (material x 0.7 and 1.3, resolutions x 0.7 and 1.3) are the honest
size of what is not known, and the output is a band, not a number.
Not modelled: stereo layers' second coordinate, the endcap (no expectation is given beyond |eta| 0.9), energy loss,
non-Gaussian tails, pattern recognition, alignment.

Sanity checks of the toy itself (known answers, written before the run):
  KE1  no material, equal resolutions, 200 uniformly spaced hits on [0, L]: r_p = L / 2 within 1%.
  KE2  the relative pT resolution at eta = 0 comes out between 0.5% and 1.5% at 10 GeV and between 0.8% and 2.5% at
       100 GeV (CMS quotes about 1% and 1.5% to 2% for the barrel).
  KE3  the impact-parameter resolution at 10 GeV comes out between 10 and 40 um (CMS: about 20 to 30 um).
usage: python -B fd_expect.py -> fd_expect.json
"""
import json
import math
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
KB = 0.011392                                         # GeV / cm at 3.8 T

LAYERS = [  # name, radius [cm], r-phi resolution [cm], x / X0 at normal incidence
    ("PXB1", 4.4, 10e-4, 0.025), ("PXB2", 7.3, 10e-4, 0.025), ("PXB3", 10.2, 10e-4, 0.025),
    ("TIB1", 25.5, 23e-4, 0.035), ("TIB2", 33.9, 23e-4, 0.035), ("TIB3", 41.9, 35e-4, 0.020), ("TIB4", 49.8, 35e-4, 0.020),
    ("TOB1", 60.8, 53e-4, 0.035), ("TOB2", 69.2, 53e-4, 0.035), ("TOB3", 78.0, 53e-4, 0.020), ("TOB4", 86.8, 53e-4, 0.020),
    ("TOB5", 96.5, 35e-4, 0.020), ("TOB6", 108.0, 35e-4, 0.020)]
PASSIVE = [("beam pipe", 2.9, 0.0023), ("pixel support and services", 18.0, 0.020)]
PT = (5.0, 8.0, 10.0, 13.0, 17.0, 22.0, 30.0, 40.0, 50.0, 70.0, 100.0, 200.0, 1000.0)
ETA = (0.0, 0.6, 0.9)


def highland(x, pt):
    return 13.6e-3 / pt * math.sqrt(x) * (1.0 + 0.038 * math.log(x))


def fit_covariance(r, sig, planes, pt, eta=0.0, f_mat=1.0):
    """Covariance of (d0 [cm], phi0 [rad], kappa [1/cm]).  planes: (radius, x / X0) of every scatterer."""
    r = np.asarray(r, dtype=np.float64)
    V = np.diag(np.asarray(sig, dtype=np.float64) ** 2)
    for rho, x in planes:
        if x <= 0.0 or not np.isfinite(pt):
            continue
        t = highland(x * f_mat * math.cosh(eta), pt)
        lever = np.clip(r - rho, 0.0, None)
        V = V + t * t * np.outer(lever, lever)
    A = np.stack([np.ones_like(r), r, 0.5 * r * r], axis=1)
    return np.linalg.inv(A.T @ np.linalg.solve(V, A))


def read(C, pt):
    kappa = KB / pt
    return {"r_p_cm": float(-C[1, 2] / C[2, 2]), "relative_pT_resolution": float(math.sqrt(C[2, 2]) / kappa),
            "sigma_phi0_rad": float(math.sqrt(C[1, 1])), "sigma_d0_um": float(1e4 * math.sqrt(C[0, 0])),
            "correlation_phi0_kappa": float(C[1, 2] / math.sqrt(C[1, 1] * C[2, 2])),
            "sigma_phi0_independent_of_kappa_rad": float(math.sqrt(max(C[1, 1] - C[1, 2] ** 2 / C[2, 2], 0.0)))}


def main():
    out = {"label": "probe, sandbox; a back-of-envelope track fit, not a simulation", "KB_GeV_per_cm": KB,
           "layers": LAYERS, "passive": PASSIVE}
    # ---- KE1: the textbook limit
    L = 110.0
    ru = np.linspace(0.0, L, 200)
    C = fit_covariance(ru, np.full(ru.size, 30e-4), [], float("inf"))
    rp_u = -C[1, 2] / C[2, 2]
    out["KE1"] = {"r_p_cm": float(rp_u), "L_over_2_cm": L / 2, "pass": bool(abs(rp_u / (L / 2) - 1.0) < 0.01)}
    print("KE1  uniform hits, no material: r_p = %.3f cm, L/2 = %.1f cm  -> %s" % (rp_u, L / 2, out["KE1"]["pass"]))

    r = [l[1] for l in LAYERS]
    sig = np.array([l[2] for l in LAYERS])
    planes = [(l[1], l[3]) for l in LAYERS] + [(p[1], p[2]) for p in PASSIVE]
    table = {}
    print("\n pT [GeV] | eta | r_p [cm] (band over material x0.7/1.3 and resolution x0.7/1.3) | dpT/pT | sigma(phi0) [1e-4] | sigma(d0) [um] | corr")
    for eta in ETA:
        for pt in PT:
            c0 = read(fit_covariance(r, sig, planes, pt, eta), pt)
            var = [read(fit_covariance(r, sig * fs, planes, pt, eta, fm), pt)["r_p_cm"] for fm in (0.7, 1.0, 1.3) for fs in (0.7, 1.0, 1.3)]
            c0["r_p_band_cm"] = [float(min(var)), float(max(var))]
            table["eta%.1f_pt%g" % (eta, pt)] = c0
            print(" %7g | %.1f | %6.2f  [%5.2f, %5.2f] | %.4f | %6.3f | %6.1f | %+.3f"
                  % (pt, eta, c0["r_p_cm"], min(var), max(var), c0["relative_pT_resolution"], 1e4 * c0["sigma_phi0_rad"], c0["sigma_d0_um"], c0["correlation_phi0_kappa"]))
    out["table"] = table
    no_ms = read(fit_covariance(r, sig, planes, float("inf")), 1.0)
    out["no_multiple_scattering_r_p_cm"] = no_ms["r_p_cm"]
    print("\nno multiple scattering (the limit of very high pT): r_p = %.2f cm" % no_ms["r_p_cm"])
    a, b = table["eta0.0_pt10"], table["eta0.0_pt100"]
    out["KE2"] = {"at_10_GeV": a["relative_pT_resolution"], "at_100_GeV": b["relative_pT_resolution"],
                  "pass": bool(0.005 < a["relative_pT_resolution"] < 0.015 and 0.008 < b["relative_pT_resolution"] < 0.025)}
    out["KE3"] = {"sigma_d0_um_at_10_GeV": a["sigma_d0_um"], "pass": bool(10.0 < a["sigma_d0_um"] < 40.0)}
    print("KE2  dpT/pT at 10 GeV %.4f, at 100 GeV %.4f -> %s" % (a["relative_pT_resolution"], b["relative_pT_resolution"], out["KE2"]["pass"]))
    print("KE3  sigma(d0) at 10 GeV %.1f um -> %s" % (a["sigma_d0_um"], out["KE3"]["pass"]))
    json.dump(out, open(os.path.join(HERE, "fd_expect.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
