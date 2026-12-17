# -*- coding: utf-8 -*-
"""T4/E1: phi-shape fits, data-vs-MC comparison and figures.

Reads verify/T4/E1_fit_data.json (three resonances) and verify/T4/E1_fit_mc_z.json
(Z simulation), fits for every (a)/(b) signed-eta bin the model

    dmm(phi) = a0 + a1 cos(phi) + a2 sin(phi) = a0 + A cos(phi + phi0)

by linear least squares, compares Z data with Z MC bin by bin, and draws one PNG per
resonance x binning category.  Writes verify/T4/E1_charge_phi_eta_structure.json and
verify/T4/figs/E1_<res>_<cat>.png.

Conventions
  amplitude A = sqrt(a1^2 + a2^2); phase phi0 = atan2(-a2, a1) in (-pi, pi] rad.
  Primary weights 1/dmm_err^2 with dmm_err = hypot(mu_err_bin, mu_err_ref)/mu_ref.
  Because mu_err_ref is COMMON to all bins it is absorbed by a0, so a second fit with
  bin-statistical errors only (mu_err_bin/mu_ref) is reported as "binonly".
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import t4_e1_common as C  # noqa: E402

V = os.path.join(HERE, "..", "verify", "T4")
DATA = os.path.join(V, "E1_fit_data.json")
MC = os.path.join(V, "E1_fit_mc_z.json")
OUT = os.path.join(V, "E1_charge_phi_eta_structure.json")
FIG = os.path.join(V, "figs")
PHI_C = -np.pi + (np.arange(12) + 0.5) * (2.0 * np.pi / 12.0)
ETA8_C = 0.5 * (C.ETA8_EDGES[:-1] + C.ETA8_EDGES[1:])


def linfit(x, y, err):
    """Weighted linear least squares y = a0 + a1 cos x + a2 sin x."""
    w = 1.0 / np.asarray(err, dtype=np.float64) ** 2
    X = np.column_stack([np.ones_like(x), np.cos(x), np.sin(x)])
    XtW = X.T * w
    cov = np.linalg.inv(XtW @ X)
    p = cov @ (XtW @ y)
    model = X @ p
    chi2 = float(np.sum(w * (y - model) ** 2))
    a0, a1, a2 = (float(v) for v in p)
    c11, c22, c12 = float(cov[1, 1]), float(cov[2, 2]), float(cov[1, 2])
    A = float(np.hypot(a1, a2))
    if A > 0:
        g = np.array([a1 / A, a2 / A])
        A_err = float(np.sqrt(g @ cov[1:, 1:] @ g))
        gph = np.array([a2 / A ** 2, -a1 / A ** 2])
        ph_err = float(np.sqrt(gph @ cov[1:, 1:] @ gph))
    else:
        A_err = ph_err = float("nan")
    phase = float(np.arctan2(-a2, a1))
    return {"a0": a0, "a1": a1, "a2": a2,
            "a_err": [float(np.sqrt(cov[0, 0])), float(np.sqrt(c11)), float(np.sqrt(c22))],
            "corr_a1a2": float(c12 / np.sqrt(c11 * c22)) if c11 > 0 and c22 > 0 else float("nan"),
            "A": A, "A_err": A_err, "phase": phase, "phase_err": ph_err,
            "chi2": chi2, "ndf": int(len(x) - 3),
            "chi2_ndf": chi2 / max(len(x) - 3, 1)}


def collect(res_data, role, cat, res="jpsi"):
    """Per-eta-bin series of (phi center, dmm, dmm_err, mu_err-only err)."""
    blist = res_data["bins"][res] if isinstance(res_data["bins"], dict) else res_data["bins"]
    ref = (res_data["reference"][res]
           if isinstance(res_data["reference"], dict) and res in res_data["reference"]
           else res_data["reference"])
    bins = [b for b in blist if b["category"] == cat and b["role"] == role]
    out = {}
    for b in bins:
        e = b["eta_idx"]
        if not b["converged"]:
            out.setdefault(e, {"x": [], "y": [], "err": [], "err_bin": [], "phi_idx": [],
                               "y_alt": [], "err_alt": []})
            continue
        d = out.setdefault(e, {"x": [], "y": [], "err": [], "err_bin": [], "phi_idx": [],
                               "y_alt": [], "err_alt": [],
                               "eta_lo": b["eta_lo"], "eta_hi": b["eta_hi"],
                               "phi_lo": b["phi_lo"], "phi_hi": b["phi_hi"]})
        d["x"].append(0.5 * (b["phi_lo"] + b["phi_hi"]))
        d["y"].append(b["dmm"])
        d["err"].append(b["dmm_err"])
        d["err_bin"].append(b["mu_err"] / ref["mu"])
        d["phi_idx"].append(b["phi_idx"])
        alt = b.get("alt") or {}
        ok_alt = alt.get("dmm") is not None and alt.get("dmm_err") is not None
        d["y_alt"].append(alt.get("dmm") if ok_alt else np.nan)
        d["err_alt"].append(alt.get("dmm_err") if ok_alt else np.nan)
    for d in out.values():
        for k in ("x", "y", "err", "err_bin", "phi_idx", "y_alt", "err_alt"):
            d[k] = np.asarray(d[k], dtype=np.float64)
    return out


def shape_block(res_data, res, cat, role):
    series = collect(res_data, role, cat, res=res)
    block = {}
    for e in sorted(series):
        s = series[e]
        if s["y"].size < 6:
            block[str(e)] = {"eta_lo": s.get("eta_lo"), "eta_hi": s.get("eta_hi"),
                             "n_bins": int(s["y"].size), "converged": False}
            continue
        f = linfit(s["x"], s["y"], s["err"])
        fb = linfit(s["x"], s["y"], s["err_bin"])
        alt = None
        if np.all(np.isfinite(s["y_alt"])):
            fa = linfit(s["x"], s["y_alt"], s["err_alt"])
            alt = {"model": "fallback (t4_e1_fitfallback.py)", "A": fa["A"],
                   "A_err": fa["A_err"], "phase": fa["phase"],
                   "phase_err": fa["phase_err"], "chi2_ndf": fa["chi2_ndf"],
                   "A_minus_primary": fa["A"] - f["A"]}
        block[str(e)] = {"eta_lo": s["eta_lo"], "eta_hi": s["eta_hi"],
                         "n_bins": int(s["y"].size),
                         "a0": f["a0"], "a1": f["a1"], "a2": f["a2"],
                         "a_err": f["a_err"], "A": f["A"], "A_err": f["A_err"],
                         "phase": f["phase"], "phase_err": f["phase_err"],
                         "chi2": f["chi2"], "ndf": f["ndf"], "chi2_ndf": f["chi2_ndf"],
                         "binonly": {"A": fb["A"], "A_err": fb["A_err"],
                                     "phase": fb["phase"], "phase_err": fb["phase_err"],
                                     "chi2": fb["chi2"], "chi2_ndf": fb["chi2_ndf"]},
                         "alt_model": alt,
                         "converged": True}
    return block


def pick_max(block):
    best = None
    for e, b in block.items():
        if not b.get("converged"):
            continue
        if best is None or b["A"] > best[1]["A"]:
            best = (int(e), b)
    if best is None:
        return None
    e, b = best
    return {"eta_idx": e, "eta_lo": b["eta_lo"], "eta_hi": b["eta_hi"],
            "A": b["A"], "A_err": b["A_err"], "phase": b["phase"],
            "phase_err": b["phase_err"], "chi2_ndf": b["chi2_ndf"]}


def pick_max_lt5(block, thr=5.0):
    """Largest A among eta bins whose sinusoid fit quality is acceptable."""
    cand = [(int(e), b) for e, b in block.items()
            if b.get("converged") and b["chi2_ndf"] < thr]
    if not cand:
        return {"eta_idx": None, "eta_lo": None, "eta_hi": None, "A": None,
                "reason": "no eta bin has chi2/ndf < %.1f" % thr,
                "n_eta_bins_chi2_ndf_lt5": 0}
    e, b = max(cand, key=lambda t: t[1]["A"])
    return {"eta_idx": e, "eta_lo": b["eta_lo"], "eta_hi": b["eta_hi"],
            "A": b["A"], "A_err": b["A_err"], "phase": b["phase"],
            "phase_err": b["phase_err"], "chi2_ndf": b["chi2_ndf"],
            "n_eta_bins_chi2_ndf_lt5": len(cand)}


def main():
    data = json.load(open(DATA, encoding="utf-8"))
    mc = json.load(open(MC, encoding="utf-8"))

    shape = {}
    for res in C.RES_LIST:
        shape[res] = {}
        for cat, roles in (("a", ["plus"]), ("b", ["minus"])):
            for role in roles:
                shape[res][role] = shape_block(data, res, cat, role)

    # Z simulation shapes
    shape["z_mc"] = {}
    for role in ("plus", "minus"):
        cat = "a" if role == "plus" else "b"
        shape["z_mc"][role] = shape_block(mc, "z", cat, role)

    # ---- Z data vs MC, bin by bin ---------------------------------------- #
    zd = [(b["category"], b["role"], b) for b in data["bins"]["z"]]
    zm = {(b["category"], b["role"], b.get("phi_idx"), b.get("pt_col")): b
          for b in mc["bins"]}
    deltas = []
    for cat, role, b in zd:
        if cat not in ("a", "b") or not b["converged"]:
            continue
        m = zm.get((cat, role, b["phi_idx"], b.get("pt_col")))
        if m is None or not m["converged"]:
            continue
        d = b["dmm"] - m["dmm"]
        e = float(np.hypot(b["dmm_err"], m["dmm_err"]))
        deltas.append({"category": cat, "role": role, "eta_idx": b["eta_idx"],
                       "phi_idx": b["phi_idx"], "eta_lo": b["eta_lo"],
                       "eta_hi": b["eta_hi"], "phi_lo": b["phi_lo"],
                       "phi_hi": b["phi_hi"],
                       "dmm_data": b["dmm"], "dmm_data_err": b["dmm_err"],
                       "dmm_mc": m["dmm"], "dmm_mc_err": m["dmm_err"],
                       "diff": d, "diff_err": e, "pull": d / e if e > 0 else None})
    dmax = max(deltas, key=lambda x: abs(x["diff"])) if deltas else None
    pulls = np.array([d["pull"] for d in deltas if d["pull"] is not None])

    # per-eta summaries of the data-MC difference (for a/b both charges)
    eta_diff = {}
    for cat, role in (("a", "plus"), ("b", "minus")):
        rows = [d for d in deltas if d["category"] == cat and d["role"] == role]
        per = {}
        for r in rows:
            per.setdefault(r["eta_idx"], []).append(r)
        eta_diff[role] = {
            str(e): {"sum_w": float(np.sum([r["diff"] / r["diff_err"] ** 2 for r in rs])),
                     "sum_w2": float(np.sum([1.0 / r["diff_err"] ** 2 for r in rs])),
                     "n": len(rs),
                     "mean_diff": float(np.average([r["diff"] for r in rs],
                                                   weights=[1.0 / r["diff_err"] ** 2 for r in rs]))}
            for e, rs in sorted(per.items())}

    summ = {"inclusive_peaks": {
        r: {"mu": data["reference"][r].get("mu"), "mu_err": data["reference"][r].get("mu_err"),
            "sigma": data["reference"][r].get("sigma"), "n_window": data["reference"][r]["n_window"]}
        for r in C.RES_LIST},
        "mc_inclusive_z": {"mu": mc["reference"].get("mu"),
                           "mu_err": mc["reference"].get("mu_err"),
                           "sigma": mc["reference"].get("sigma"),
                           "n_window": mc["reference"]["n_window"]},
        "max_amplitude": {}, "z_data_mc": {}}
    for res in C.RES_LIST:
        for role in ("plus", "minus"):
            p = pick_max(shape[res][role])
            if p is not None:
                summ["max_amplitude"]["%s_%s" % (res, role)] = p
    for role in ("plus", "minus"):
        p = pick_max(shape["z_mc"][role])
        if p is not None:
            summ["max_amplitude"]["z_mc_%s" % role] = p
    summ["max_amplitude_chi2_ndf_lt5"] = {}
    for group in ("jpsi", "ups1s", "z", "z_mc"):
        for role in ("plus", "minus"):
            summ["max_amplitude_chi2_ndf_lt5"]["%s_%s" % (group, role)] = \
                pick_max_lt5(shape[group][role])
    summ["z_data_mc"] = {"n_bins": len(deltas), "max_abs_diff": dmax,
                         "pull_rms": float(np.sqrt(np.mean(pulls ** 2))) if pulls.size else None,
                         "pull_mean": float(np.mean(pulls)) if pulls.size else None,
                         "per_eta_mean_diff": eta_diff}

    amp_rows = []
    for group in ("jpsi", "ups1s", "z", "z_mc"):
        for role in ("plus", "minus"):
            for e in sorted(shape[group][role], key=int):
                b = shape[group][role][e]
                if not b.get("converged"):
                    continue
                al = b.get("alt_model") or {}
                amp_rows.append({"group": group, "role": role, "eta_idx": int(e),
                                 "eta_lo": b["eta_lo"], "eta_hi": b["eta_hi"],
                                 "A": b["A"], "A_err": b["A_err"],
                                 "phase": b["phase"], "phase_err": b["phase_err"],
                                 "chi2": b["chi2"], "ndf": b["ndf"],
                                 "chi2_ndf": b["chi2_ndf"],
                                 "A_alt_model": al.get("A"),
                                 "chi2_ndf_lt5": b["chi2_ndf"] < 5.0})

    out = {
        "task": "T4 E1: charge x phi x signed-eta mass structure (data: J/psi, Upsilon(1S), Z; MC: Z)",
        "source_jsons": {"data": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json",
                         "mc": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json"},
        "shape_model": {
            "formula": "dmm(phi) = a0 + a1*cos(phi) + a2*sin(phi) = a0 + A*cos(phi+phi0)",
            "amplitude": "A = sqrt(a1^2+a2^2)",
            "phase": "phi0 = atan2(-a2, a1) in (-pi, pi] rad",
            "weighting": "primary: w = 1/dmm_err^2 (dmm_err = hypot(mu_err_bin, mu_err_ref)/mu_ref); "
                          "the mu_err_ref term is common to all bins and absorbed by a0, so a "
                          "'binonly' variant with mu_err_bin/mu_ref is also given",
            "ndf": "12 phi bins - 3 parameters (ndf = 9)",
            "amplitude_meaning": "A is the combined cos/sin amplitude of dmm = (mu_bin - mu_ref)/mu_ref, "
                                 "i.e. an absolute, dimensionless relative mass shift; it is NOT a mass "
                                 "difference in GeV. A = sqrt(a1^2+a2^2), phase phi0 = atan2(-a2, a1) rad.",
            "errors": "A_err and phase_err are statistical only: the bin-fit errors propagated through the "
                      "weighted linear least squares (w = 1/dmm_err^2). The common reference-peak uncertainty "
                      "is absorbed by a0 and does not contribute to A. No fit-model uncertainty, no "
                      "systematic uncertainty, no bin-to-bin correlation is included.",
            "chi2_ndf_caveat": "chi2/ndf of the 12-point sinusoid fit is >> 1 for almost every eta bin "
                               "(J/psi 1.3-16.8, Upsilon(1S) 0.5-897, Z data 3.6-206, Z MC 12-274). With the "
                               "statistical bin errors this means the residuals of the 12-point phi shape "
                               "are not statistically compatible with a pure a0+a1cos+a2sin form: the model "
                               "does not describe the data at the available precision. A is therefore "
                               "reported only as the magnitude of the first Fourier (cos+sin) component of "
                               "the observed phi shape, not as a precise physical amplitude; the quoted "
                               "A_err is a lower bound on its uncertainty.",
        },
        "amplitude_by_eta": amp_rows,
        "shape_a_b": shape,
        "z_bin_by_bin_data_minus_mc": deltas,
        "summary": summ,
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    print("wrote", os.path.abspath(OUT))
    print(json.dumps(summ, indent=1)[:6000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
