# -*- coding: utf-8 -*-
"""How much of the SIMULATION's own curvature map is a first harmonic per |eta| group?  (probe; no data)

The kernel b0s_contwidth carries the full simulation's phi structure as a map: the residual gets
    q (pT / 45) cmap[eta bin, phi bin],     48 bins of signed eta (0.1 wide) x 96 bins of phi
(src/otus_fastsim/models/b0s_contwidth.py, lines 19-21, 303-309).  The correction layer adds
    q (pT / 45) (c_g cos phi + s_g sin phi + d_g),       g = |eta| < 1.2 or 1.2 <= |eta| < 2.4,
i.e. per |eta| group a constant and one first harmonic.  The layer is meant to carry the DIFFERENCE between the
detector's map and the simulation's.  That difference is not known, but the simulation's map shows what such a map
looks like.  This script asks: if the simulation's map itself had to be described by the layer's form, how much of it
would be left?

Per |eta| group, unweighted over the map's bins:  total variance of cmap about the group's mean, and the share taken
by  (a) one first harmonic for the group  (the layer),  (b) one first harmonic per quarter (|eta| edges 0.6, 1.2, 1.8),
(c) one first harmonic per signed quarter (eight eta ranges),  (d) one first harmonic per eta bin (48),
(e) everything up to the second harmonic per eta bin,  and the phi-mean of each eta bin (no phi dependence).

Written before the run (2026-12-03; probability):
  C1 (0.6)  in the group |eta| >= 1.2 the layer's form (a constant and one first harmonic) leaves more than half of
            the map's variance.
  C2 (0.5)  in the group |eta| < 1.2 it leaves less than half.
usage: python -B sim_map_decomp.py -> sim_map_decomp.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
ART = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz")


def harmonic_fit(vals, phi, orders, groups):
    """Least squares of vals (n_eta, n_phi) on a constant and cos/sin of the given orders, one set of coefficients per
    group of eta rows (groups: list of row-index arrays).  Returns the fitted array."""
    fit = np.zeros_like(vals)
    cols = [np.ones_like(phi)] + [f(n * phi) for n in orders for f in (np.cos, np.sin)]
    A1 = np.stack(cols, axis=1)
    for rows in groups:
        A = np.tile(A1, (len(rows), 1))
        y = vals[rows].reshape(-1)
        co, *_ = np.linalg.lstsq(A, y, rcond=None)
        fit[rows] = (A1 @ co)[None, :]
    return fit


def main():
    cmap = np.load(ART)["cmap"].astype(float)
    n_eta, n_phi = cmap.shape
    eta_c = -2.4 + (np.arange(n_eta) + 0.5) * 0.1
    phi = -np.pi + (np.arange(n_phi) + 0.5) * (2 * np.pi / n_phi)
    out = {"shape": [n_eta, n_phi], "rms_all": float(np.sqrt(np.mean(cmap ** 2))), "groups": {}}
    sel = {"|eta| < 1.2": np.flatnonzero(np.abs(eta_c) < 1.2), "|eta| >= 1.2": np.flatnonzero(np.abs(eta_c) >= 1.2)}
    quarter = lambda a, b: np.flatnonzero((np.abs(eta_c) >= a) & (np.abs(eta_c) < b))
    squarter = lambda a, b: np.flatnonzero((eta_c >= a) & (eta_c < b))
    print("map %d x %d, rms %.3e, largest |value| %.3e" % (n_eta, n_phi, out["rms_all"], np.abs(cmap).max()))
    print("%-14s %9s %9s | share of the variance LEFT after: const+1st harm. per group | per quarter | per signed quarter | per eta bin | up to 2nd per eta bin | phi-mean per eta bin only" % ("group", "rms", "sd"))
    for name, rows in sel.items():
        v = cmap[rows]
        tot = float(np.mean((v - v.mean()) ** 2))
        edges = (0.0, 0.6, 1.2) if name.startswith("|eta| <") else (1.2, 1.8, 2.4)
        qs = [quarter(edges[i], edges[i + 1]) for i in range(2)]
        sgn = [squarter(a, b) for a, b in ((-edges[2], -edges[1]), (-edges[1], -edges[0]), (edges[0], edges[1]), (edges[1], edges[2]))]
        sgn = [s for s in sgn if s.size]
        left = {}
        for key, orders, groups in (("layer", (1,), [rows]), ("per_quarter", (1,), qs), ("per_signed_quarter", (1,), sgn),
                                    ("per_eta_bin", (1,), [np.array([r]) for r in rows]),
                                    ("up_to_2nd_per_eta_bin", (1, 2), [np.array([r]) for r in rows]),
                                    ("phi_mean_per_eta_bin", (), [np.array([r]) for r in rows])):
            f = harmonic_fit(cmap, phi, orders, groups)
            left[key] = float(np.mean((cmap[rows] - f[rows]) ** 2) / tot)
        co = harmonic_fit(cmap, phi, (1,), [rows])[rows[0]]
        A1 = np.stack([np.ones_like(phi), np.cos(phi), np.sin(phi)], axis=1)
        d_c_s, *_ = np.linalg.lstsq(np.tile(A1, (len(rows), 1)), v.reshape(-1), rcond=None)
        # the spectrum by harmonic order inside each eta bin, averaged over the group's eta bins
        F = np.fft.rfft(v, axis=1) / n_phi
        power = np.abs(F) ** 2
        power[:, 1:] *= 2.0
        if n_phi % 2 == 0:
            power[:, -1] /= 2.0
        spec = power.mean(axis=0)
        phi_dep = float(spec[1:].sum())
        out["groups"][name] = {"rms": float(np.sqrt(np.mean(v ** 2))), "sd": float(np.sqrt(tot)), "left": left,
                               "layer_d_c_s": d_c_s.tolist(),
                               "power_by_harmonic": spec[:9].tolist(), "phi_dependent_power": phi_dep,
                               "share_of_phi_power_by_order_1_to_6": (spec[1:7] / phi_dep).tolist(),
                               "share_of_power_in_phi_mean": float(spec[0] / spec.sum())}
        print("%-14s %9.3e %9.3e | %.3f | %.3f | %.3f | %.3f | %.3f | %.3f" % (name, out["groups"][name]["rms"], np.sqrt(tot), left["layer"],
              left["per_quarter"], left["per_signed_quarter"], left["per_eta_bin"], left["up_to_2nd_per_eta_bin"], left["phi_mean_per_eta_bin"]))
        print("      the layer's best (d, c, s) for the simulation's map: %+.2e %+.2e %+.2e ; phi-dependent power by harmonic order 1..6: %s"
              % (d_c_s[0], d_c_s[1], d_c_s[2], " ".join("%.2f" % x for x in spec[1:7] / phi_dep)))
    g = out["groups"]
    out["tests"] = {"C1": bool(g["|eta| >= 1.2"]["left"]["layer"] > 0.5), "C2": bool(g["|eta| < 1.2"]["left"]["layer"] < 0.5)}
    print(out["tests"])
    with open(os.path.join(HERE, "sim_map_decomp.json"), "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
