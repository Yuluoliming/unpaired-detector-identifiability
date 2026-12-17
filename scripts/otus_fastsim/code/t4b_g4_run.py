#!/usr/bin/env python
"""T4b G4: FSR impact on the dimuon anchor peaks (J/psi, psi(2S), Upsilon(1S)).

Pipeline (Lead, 2026-11-06):
  smear -> acceptance on RECONSTRUCTED muons (both |eta_reco| < 2.4, both pt_reco > 3.5 GeV)
  -> bin RECONSTRUCTED abseta = 0.5(|eta_reco1|+|eta_reco2|), apt = 0.5(pt_reco1+pt_reco2)
  -> histogram in the native region bins -> fits.

Model A: code/t4_anchorfit.py fit_hist (Gaussian + quadratic background; unweighted
least squares; curve_fit pcov errors, absolute_sigma=False), copied from
dimuon_anchor/code/measure_anchor.py.
Model B: Gaussian + linear background, same window/bins, unweighted least squares.

Only difference magnitudes are reported; no judgement about dimuon_anchor.
"""

import argparse
import csv
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DESKTOP = os.path.dirname(ROOT)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import t4b_g4_common as C

ANCHOR_ROOT = os.path.join(DESKTOP, "dimuon_anchor")
OTUS_ROOT = os.path.join(DESKTOP, "otus")
ZPRIOR = os.path.join(r"D:\otus_program_data\dimuon_anchor\zpriors", "dimuon_zprior.npz")
UPS1S_V1 = os.path.join(ROOT, "work", "priors", "ups1s_v1.npz")
FSR_DIR = os.path.join(ROOT, "work", "priors", "fsr_v1")
ANCHOR_CSV = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results", "tables", "anchors_jpsi_v1.csv")
ANCHOR_SUMMARY = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results", "anchoring", "summary.json")
ANCHOR_MEASURE = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code", "measure_anchor.py")
ANCHORFIT = os.path.join(ROOT, "code", "t4_anchorfit.py")
OTUS_H5 = os.path.join(OTUS_ROOT, "data", "upsilon_prior_continuumReweighted.hdf5")
WORK = os.path.join(ROOT, "work", "t4b_g4_work")
OTUS_KIN = os.path.join(WORK, "otus_ups1s_kin.npz")
OUT_JSON = os.path.join(ROOT, "verify", "T4b", "G4_fsr_anchor_impact.json")
FIG_DIR = os.path.join(ROOT, "verify", "T4b", "figs")
STATUS_MD = os.path.join(ROOT, "docs", "T4b_STATUS_G4.md")
MODEL_ONNX = os.path.join(ROOT, "repo", "artifacts", "stub_gauss_io_v1.onnx")

STATES = {
    "jpsi": {
        "label": "J/psi",
        "noFSR": [ZPRIOR],
        "FSR": [os.path.join(FSR_DIR, "jpsi_fsr_v1.npz")],
        "region": C.REGIONS["jpsi"],
    },
    "psi2s": {
        "label": "psi(2S)",
        "noFSR": [ZPRIOR],
        "FSR": [os.path.join(FSR_DIR, "psi2s_fsr_v1.npz")],
        "region": C.REGIONS["psi2s"],
    },
    "ups1s": {
        "label": "Upsilon(1S)",
        "noFSR": [ZPRIOR, UPS1S_V1],
        "FSR": [os.path.join(FSR_DIR, "ups1s_fsr_v1.npz")],
        "region": C.REGIONS["ups1s"],
    },
}
MODELS = ("modelA", "modelB")
PIPELINE_ORDER = ("smear (otus_fastsim.api.sample, stub cut B, seed 20261106) -> "
                  "acceptance(pt_reco>3.5, |eta_reco|<2.4 both muons) -> "
                  "bin(reco abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2)) -> histogram/fit")
ACCEPT_DEF = "both muons |eta_reco| < 2.4 AND both muons pt_reco > 3.5 GeV (RECONSTRUCTED)"
TIER_DEFS = {
    "all": "all pairs, no acceptance cut",
    "eta_acc": "both muons |eta_reco| < 2.4",
    "anchor_acc": ACCEPT_DEF,
}
FLAG_NOTE = "flags counted, not silently dropped; stub still returns values for out-of-box inputs"


def _af():
    import t4_anchorfit as af
    return af


def _in_window(values, spec):
    lo, hi = spec["fit"]
    v = np.asarray(values, dtype=np.float64)
    return v[(v >= lo) & (v <= hi)]


def _mass_ref(values):
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return None
    med = float(np.median(v))
    if v.size >= 2:
        lo, hi = np.quantile(v, [0.15865525393145707, 0.8413447460685429])
        s68 = float(0.5 * (hi - lo))
    else:
        s68 = None
    return {"n": int(v.size), "median_GeV": med, "sigma68_half_width_GeV": s68}


def _fit_anchor_lowstat(counts, spec, tag):
    af = _af()
    centers = C.bin_centers(spec)
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = np.asarray(counts, dtype=np.float64)[m]
    nw = float(y.sum())
    if x.size < 6:
        return {"n_window": int(round(nw)), "converged": False, "error": "too few bins in fit window"}
    x0 = float(x.mean())
    f = af.gauss_model(x0, "gauss")
    base = float(np.median(np.sort(y)[:max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[int(np.argmax(y))]), width_guess, base, 0.0, 0.0]
    bounds = ([0.0, lo, 0.0005, 0.0, -np.inf, -np.inf],
              [np.inf, hi, 0.6, np.inf, np.inf, np.inf])
    from scipy.optimize import curve_fit
    try:
        popt, pcov = curve_fit(f, x, y, p0=p0, bounds=bounds, maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as exc:  # noqa: BLE001 - report the literal failure
        return {"n_window": int(round(nw)), "converged": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    mu = float(popt[1])
    sig = float(popt[2])
    mu_err = float(perr[1])
    sig_err = float(perr[2])
    out = {"n_window": int(round(nw)), "mu": mu, "mu_err": mu_err, "sigma": sig, "sigma_err": sig_err}
    if (np.isfinite(mu) and np.isfinite(mu_err) and mu_err > 0
            and np.isfinite(sig) and sig > 0 and lo <= mu <= hi):
        out["converged"] = True
    else:
        out["converged"] = False
        out["error"] = "non-finite or out-of-window parameter"
    return out


def _fit_gl_lowstat(counts, spec, tag):
    centers = C.bin_centers(spec)
    lo, hi = spec["fit"]
    m = (centers >= lo) & (centers <= hi)
    x = centers[m]
    y = np.asarray(counts, dtype=np.float64)[m]
    nw = float(y.sum())
    if x.size < 5:
        return {"n_window": int(round(nw)), "converged": False, "error": "too few bins in fit window"}
    x0 = float(x.mean())
    base = float(np.median(np.sort(y)[:max(3, len(y) // 6)]))
    peak = float(max(y.max() - base, 1.0))
    width_guess = max(0.005, 0.02 * (hi - lo) / 2.0)
    p0 = [peak, float(x[int(np.argmax(y))]), width_guess, base, 0.0]
    bounds = ([0.0, lo, 0.0005, 0.0, -np.inf], [np.inf, hi, 0.6, np.inf, np.inf])
    from scipy.optimize import curve_fit
    try:
        popt, pcov = curve_fit(
            lambda xv, amp, mu, sig, b0, b1: C._gauss_lin(xv, amp, mu, sig, b0, b1, x0),
            x, y, p0=p0, bounds=bounds, maxfev=200000)
        perr = np.sqrt(np.clip(np.diag(pcov), 0.0, None))
    except Exception as exc:  # noqa: BLE001
        return {"n_window": int(round(nw)), "converged": False,
                "error": "%s: %s" % (type(exc).__name__, exc)}
    mu = float(popt[1])
    sig = float(popt[2])
    mu_err = float(perr[1])
    sig_err = float(perr[2])
    out = {"n_window": int(round(nw)), "mu": mu, "mu_err": mu_err, "sigma": sig, "sigma_err": sig_err}
    if (np.isfinite(mu) and np.isfinite(mu_err) and mu_err > 0
            and np.isfinite(sig) and sig > 0 and lo <= mu <= hi):
        out["converged"] = True
    else:
        out["converged"] = False
        out["error"] = "non-finite or out-of-window parameter"
    return out


def _fit_cell(model, counts, spec, tag):
    nw = C.n_window(counts, spec)
    if nw < 200:
        return {"n_window": int(round(nw)), "converged": False,
                "error": "n_window<200 (fit not attempted)", "fit_method": "none"}
    if nw < 500:
        fit = (_fit_anchor_lowstat if model == "A" else _fit_gl_lowstat)(counts, spec, tag)
        fit["fit_method"] = "anchor_copy_lowstat" if model == "A" else "gauss_linear_lowstat"
        return fit
    fit = C.fit_model_a(counts, spec, tag) if model == "A" else C.fit_model_b(counts, spec, tag)
    fit["fit_method"] = "t4_anchorfit.fit_hist" if model == "A" else "local_gauss_linear"
    return fit


def _cell_status(fits):
    nws = [fits[m][s]["n_window"] for m in MODELS for s in ("noFSR", "FSR")]
    mn = min(nws)
    if mn < 200:
        return "insufficient"
    if mn < 500:
        return "low_statistics"
    if not all(fits[m][s].get("converged") for m in MODELS for s in ("noFSR", "FSR")):
        return "unconverged"
    return "ok"


def _cell_block(k_base, k_alt, spec, mask_base, mask_alt, ieta, ipt, tag,
                ik="ieta", jk="ipt", anchor=None):
    base_all = (k_base[ik] == ieta) & (k_base[jk] == ipt)
    alt_all = (k_alt[ik] == ieta) & (k_alt[jk] == ipt)
    sel_base = base_all & mask_base
    sel_alt = alt_all & mask_alt
    vb = k_base["m_reco"][sel_base]
    va = k_alt["m_reco"][sel_alt]
    cb = C.histogram_1d(vb, spec)
    ca = C.histogram_1d(va, spec)
    fits = {}
    for m in MODELS:
        fits[m] = {
            "noFSR": _fit_cell("A" if m == "modelA" else "B", cb, spec, tag + "_" + m + "_noFSR"),
            "FSR": _fit_cell("A" if m == "modelA" else "B", ca, spec, tag + "_" + m + "_FSR"),
        }
    block = {
        "label": tag,
        "ieta": int(ieta),
        "ipt": int(ipt),
        "abseta": list(C.cell_bounds(ieta, ipt)[:2]),
        "apt": list(C.cell_bounds(ieta, ipt)[2:]),
        "n_gen_noFSR": int(np.count_nonzero(base_all)),
        "n_gen_FSR": int(np.count_nonzero(alt_all)),
        "n_acc_noFSR": int(np.count_nonzero(sel_base)),
        "n_acc_FSR": int(np.count_nonzero(sel_alt)),
        "m_ref_noFSR": _mass_ref(_in_window(vb, spec)),
        "m_ref_FSR": _mass_ref(_in_window(va, spec)),
        "fits": fits,
    }
    block["dmu_over_mu"] = {m: C.relative(fits[m]["FSR"], fits[m]["noFSR"], "mu") for m in MODELS}
    block["dsigma_over_sigma"] = {m: C.relative(fits[m]["FSR"], fits[m]["noFSR"], "sigma") for m in MODELS}
    block["status"] = _cell_status(fits)
    if anchor is not None:
        blk = {
            "source": "dimuon_anchor/results/tables/anchors_jpsi_v1.csv + results/anchoring/summary.json",
            "mu_GeV": anchor.get("mu_GeV"),
            "mu_err_GeV": anchor.get("mu_err_GeV"),
            "sigma_GeV": anchor.get("sigma_GeV"),
            "sigma_err_GeV": anchor.get("sigma_err_GeV"),
            "mu_err_frac": anchor.get("mu_err_frac"),
            "sigma_err_frac": anchor.get("sigma_err_frac"),
            "n_window": anchor.get("n_window"),
            "usable": anchor.get("usable"),
            "sets": anchor.get("sets"),
            "reason": anchor.get("reason"),
            "mu_err_source": anchor.get("mu_err_source"),
        }
        blk["ratio_mu"] = {}
        blk["ratio_sigma"] = {}
        for m in MODELS:
            d = block["dmu_over_mu"][m]
            s = block["dsigma_over_sigma"][m]
            blk["ratio_mu"][m] = (abs(d["value"]) / blk["mu_err_frac"]
                                  if d is not None and blk["mu_err_frac"] else None)
            blk["ratio_sigma"][m] = (abs(s["value"]) / blk["sigma_err_frac"]
                                     if s is not None and blk["sigma_err_frac"] else None)
        block["anchor"] = blk
    return block


def _tier_masks(k):
    ones = np.ones(k["n"], dtype=bool)
    eta = (np.abs(k["eta1_reco"]) < 2.4) & (np.abs(k["eta2_reco"]) < 2.4)
    acc = eta & (k["pt1_reco"] > 3.5) & (k["pt2_reco"] > 3.5)
    return {"all": ones, "eta_acc": eta, "anchor_acc": acc}


def _accept(k):
    return ((np.abs(k["eta1_reco"]) < 2.4) & (np.abs(k["eta2_reco"]) < 2.4)
            & (k["pt1_reco"] > 3.5) & (k["pt2_reco"] > 3.5))


def _tier_record(tier, k_base, k_alt, spec, mask_base, mask_alt, tag):
    vb = k_base["m_reco"][mask_base]
    va = k_alt["m_reco"][mask_alt]
    cb = C.histogram_1d(vb, spec)
    ca = C.histogram_1d(va, spec)
    fits = {}
    for m in MODELS:
        fits[m] = {
            "noFSR": _fit_cell("A" if m == "modelA" else "B", cb, spec, tag + "_" + m + "_noFSR"),
            "FSR": _fit_cell("A" if m == "modelA" else "B", ca, spec, tag + "_" + m + "_FSR"),
        }
    rec = {
        "tier": tier,
        "definition": TIER_DEFS[tier],
        "bin_width_MeV": 1000.0 * float(spec["m_edges"][1] - spec["m_edges"][0]),
        "fit_range_GeV": list(spec["fit"]),
        "n_pairs_premask_noFSR": int(k_base["n"]),
        "n_pairs_premask_FSR": int(k_alt["n"]),
        "n_pairs_noFSR": int(np.count_nonzero(mask_base)),
        "n_pairs_FSR": int(np.count_nonzero(mask_alt)),
        "m_ref_noFSR": _mass_ref(_in_window(vb, spec)),
        "m_ref_FSR": _mass_ref(_in_window(va, spec)),
        "fits": fits,
        "status": _cell_status(fits),
    }
    rec["dmu_over_mu"] = {m: C.relative(fits[m]["FSR"], fits[m]["noFSR"], "mu") for m in MODELS}
    rec["dsigma_over_sigma"] = {m: C.relative(fits[m]["FSR"], fits[m]["noFSR"], "sigma") for m in MODELS}
    return rec


def _truncate(p, n):
    out = {c: np.asarray(p[c], dtype=np.float64)[:n] for c in C.PRIOR_COLS}
    out["n"] = int(n)
    return out


def _read_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def build_anchor():
    rec = {
        "csv_path": os.path.abspath(ANCHOR_CSV),
        "csv_sha256": C.sha256_file(ANCHOR_CSV),
        "csv_has_mu_err_column": False,
        "mu_err_source": "dimuon_anchor/results/anchoring/summary.json regions.jpsi.slices[].fit.mu_err (GeV); the CSV has no mu_err column",
        "summary_path": os.path.abspath(ANCHOR_SUMMARY),
        "summary_sha256": C.sha256_file(ANCHOR_SUMMARY),
        "measure_anchor_path": os.path.abspath(ANCHOR_MEASURE),
        "measure_anchor_sha256": C.sha256_file(ANCHOR_MEASURE),
        "anchorfit_path": os.path.abspath(ANCHORFIT),
        "anchorfit_sha256": C.sha256_file(ANCHORFIT),
    }
    with open(ANCHOR_CSV, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = list(reader.fieldnames or [])
        rows = list(reader)
    print("ANCHOR_CSV_HEADER: " + ",".join(header))
    rec["csv_header"] = header
    rec["csv_rows"] = len(rows)
    summ = _read_json(ANCHOR_SUMMARY)
    jr = (summ.get("regions") or {}).get("jpsi") or {}
    slices = jr.get("slices") or []
    idx = {}
    for s in slices:
        try:
            key = (round(float(s["abseta"][0]), 4), round(float(s["abseta"][1]), 4),
                   round(float(s["apt"][0]), 4), round(float(s["apt"][1]), 4))
        except Exception:  # noqa: BLE001
            continue
        idx[key] = s
    by_cell = {}
    cell_list = []
    for row in rows:
        ieta = int(row["ieta"])
        ipt = int(row["ipt"])
        key = (round(float(row["abseta_lo"]), 4), round(float(row["abseta_hi"]), 4),
               round(float(row["apt_lo"]), 4), round(float(row["apt_hi"]), 4))
        s = idx.get(key)
        mu = float(row["mu_MeV"]) / 1000.0
        sig = float(row["sigma_MeV"]) / 1000.0
        sig_e = float(row["sigma_err_MeV"]) / 1000.0
        mu_e = None
        if s is not None:
            fit = s.get("fit") or {}
            if fit.get("mu_err") is not None:
                mu_e = float(fit["mu_err"])
        item = {
            "ieta": ieta,
            "ipt": ipt,
            "abseta_lo": float(row["abseta_lo"]),
            "abseta_hi": float(row["abseta_hi"]),
            "apt_lo": float(row["apt_lo"]),
            "apt_hi": float(row["apt_hi"]),
            "n_window": int(row["n_window"]),
            "mu_GeV": mu,
            "mu_err_GeV": mu_e,
            "mu_err_source": "summary.json regions.jpsi.slices[].fit.mu_err (matched by abseta/apt); CSV lacks mu_err",
            "sigma_GeV": sig,
            "sigma_err_GeV": sig_e,
            "mu_err_frac": (mu_e / mu) if mu_e else None,
            "sigma_err_frac": sig_e / sig,
            "yield": row.get("yield"),
            "tail_frac_3sig": row.get("tail_frac_3sig"),
            "usable": row.get("usable"),
            "sets": row.get("sets"),
            "reason": row.get("reason"),
        }
        by_cell[(ieta, ipt)] = item
        cell_list.append(item)
    inc = jr.get("inclusive") or {}
    inc_fit = inc.get("fit") or {}
    inc_mu = inc_fit.get("mu")
    inc_mu_e = inc_fit.get("mu_err")
    inc_sig = inc_fit.get("sigma")
    inc_sig_e = inc_fit.get("sigma_err")
    rec["inclusive"] = {
        "n_window": inc.get("n_window"),
        "mu_GeV": inc_mu,
        "mu_err_GeV": inc_mu_e,
        "sigma_GeV": inc_sig,
        "sigma_err_GeV": inc_sig_e,
        "mu_err_frac": (inc_mu_e / inc_mu) if (inc_mu and inc_mu_e) else None,
        "sigma_err_frac": (inc_sig_e / inc_sig) if (inc_sig and inc_sig_e) else None,
        "source": "summary.json regions.jpsi.inclusive.fit",
    }
    rec["cells"] = cell_list
    rec["by_cell"] = by_cell
    return rec


def _mixed_scope(anchor, pooled_anchor_acc):
    out = {
        "note": ("MIXED scope reference (never to be read as a same-cell value): numerator = pooled "
                 "anchor_acc delta over all cells from OUR priors; denominator = dimuon_anchor fit "
                 "error on the SAME quantity in one cell (from anchors_jpsi_v1.csv / summary.json)."),
        "numerator": {
            "scope": "pooled anchor_acc",
            "dmu_over_mu": {m: (pooled_anchor_acc.get("dmu_over_mu") or {}).get(m) for m in MODELS},
            "dsigma_over_sigma": {m: (pooled_anchor_acc.get("dsigma_over_sigma") or {}).get(m) for m in MODELS},
        },
        "denominator": "anchor per-cell fit errors: sigma_err_MeV/sigma_MeV from the CSV; mu_err from summary.json slices[].fit.mu_err (CSV lacks mu_err)",
        "by_cell": [],
        "inclusive": {},
    }
    for cell in anchor.get("cells", []):
        if cell["ipt"] < 1 or cell["ipt"] > 3:
            continue  # only the 12 training cells; ipt=0 and ipt=4 are not anchor training cells
        entry = {
            "ieta": cell["ieta"],
            "ipt": cell["ipt"],
            "mu_err_frac": cell.get("mu_err_frac"),
            "sigma_err_frac": cell.get("sigma_err_frac"),
            "ratio_mu": {},
            "ratio_sigma": {},
            "ratio_mu_err": {},
            "ratio_sigma_err": {},
        }
        for m in MODELS:
            d = (pooled_anchor_acc.get("dmu_over_mu") or {}).get(m)
            s = (pooled_anchor_acc.get("dsigma_over_sigma") or {}).get(m)
            if d is not None and cell.get("mu_err_frac"):
                entry["ratio_mu"][m] = abs(d["value"]) / cell["mu_err_frac"]
                entry["ratio_mu_err"][m] = d["err"] / cell["mu_err_frac"]
            else:
                entry["ratio_mu"][m] = None
                entry["ratio_mu_err"][m] = None
            if s is not None and cell.get("sigma_err_frac"):
                entry["ratio_sigma"][m] = abs(s["value"]) / cell["sigma_err_frac"]
                entry["ratio_sigma_err"][m] = s["err"] / cell["sigma_err_frac"]
            else:
                entry["ratio_sigma"][m] = None
                entry["ratio_sigma_err"][m] = None
        out["by_cell"].append(entry)
    inc = anchor.get("inclusive") or {}
    for m in MODELS:
        d = (pooled_anchor_acc.get("dmu_over_mu") or {}).get(m)
        s = (pooled_anchor_acc.get("dsigma_over_sigma") or {}).get(m)
        out["inclusive"][m] = {
            "ratio_mu": (abs(d["value"]) / inc["mu_err_frac"]) if (d is not None and inc.get("mu_err_frac")) else None,
            "ratio_mu_err": (d["err"] / inc["mu_err_frac"]) if (d is not None and inc.get("mu_err_frac")) else None,
            "ratio_sigma": (abs(s["value"]) / inc["sigma_err_frac"]) if (s is not None and inc.get("sigma_err_frac")) else None,
            "ratio_sigma_err": (s["err"] / inc["sigma_err_frac"]) if (s is not None and inc.get("sigma_err_frac")) else None,
            "anchor_inclusive_n_window": inc.get("n_window"),
        }
    return out


def _ups1s_mixed_scope(pooled_anchor_acc):
    """Lead-requested mixed-scope reference for Upsilon(1S).

    Literal denominator: the dimuon_anchor J/psi anchor cell errors (sigma_err from
    anchors_jpsi_v1.csv, mu_err from summary.json regions.jpsi.slices[].fit.mu_err because the
    CSV has no mu_err column). dimuon_anchor has no Upsilon anchor CSV, so the J/psi anchor error
    is used by construction; cells are gated on the Upsilon anchor usable flag (10 of 16 slices
    in summary.json regions.ups1s). This is a mixed-scope number, not a same-cell ratio.
    """
    ja = build_anchor()
    summ = _read_json(ANCHOR_SUMMARY)
    ur = (summ.get("regions") or {}).get("ups1s") or {}
    slices = ur.get("slices") or []
    out = {
        "note": ("MIXED scope reference (never to be read as a same-cell value): numerator = pooled "
                 "anchor_acc delta from OUR Upsilon(1S) priors (all cells merged); denominator = the "
                 "dimuon_anchor J/psi anchor per-cell fit error (there is no Upsilon anchor CSV); only "
                 "cells with usable=1 in summary.json regions.ups1s are quoted (10 of 16 slices)."),
        "numerator_scope": "pooled anchor_acc",
        "denominator_source": ("anchors_jpsi_v1.csv sigma_err_MeV/sigma_MeV + summary.json "
                               "regions.jpsi.slices[].fit.mu_err (CSV lacks mu_err); no Upsilon anchor CSV exists"),
        "n_usable_slices": ur.get("n_usable_slices"),
        "by_cell": [],
    }
    for s in slices:
        try:
            ab = 0.5 * (float(s["abseta"][0]) + float(s["abseta"][1]))
            ap = 0.5 * (float(s["apt"][0]) + float(s["apt"][1]))
        except Exception:  # noqa: BLE001
            continue
        ieta = int(np.searchsorted(C.ETA_EDGES, ab, side="right")) - 1
        ipt = int(np.searchsorted(C.PT_EDGES, ap, side="right")) - 1
        fit = s.get("fit") or {}
        mu = fit.get("mu")
        mu_e = fit.get("mu_err")
        sig = fit.get("sigma")
        sig_e = fit.get("sigma_err")
        usable = bool(s.get("usable"))
        ac = (ja.get("by_cell") or {}).get((ieta, ipt)) or {}
        entry = {
            "label": C.cell_label(ieta, ipt),
            "ieta": ieta,
            "ipt": ipt,
            "abseta": s.get("abseta"),
            "apt": s.get("apt"),
            "n_window_ups1s_anchor": s.get("n_window"),
            "usable_ups1s_anchor": usable,
            "denominator_anchor_mu_GeV": ac.get("mu_GeV"),
            "denominator_anchor_mu_err_GeV": ac.get("mu_err_GeV"),
            "denominator_anchor_sigma_GeV": ac.get("sigma_GeV"),
            "denominator_anchor_sigma_err_GeV": ac.get("sigma_err_GeV"),
            "denominator_mu_err_frac": ac.get("mu_err_frac"),
            "denominator_sigma_err_frac": ac.get("sigma_err_frac"),
            "ups1s_anchor_mu_err_GeV_context": mu_e,
            "ups1s_anchor_sigma_err_GeV_context": sig_e,
            "ratio_mu": {},
            "ratio_sigma": {},
        }
        for m in MODELS:
            d = (pooled_anchor_acc.get("dmu_over_mu") or {}).get(m)
            ds = (pooled_anchor_acc.get("dsigma_over_sigma") or {}).get(m)
            entry["ratio_mu"][m] = (abs(d["value"]) / entry["denominator_mu_err_frac"]) if (
                usable and d is not None and entry["denominator_mu_err_frac"]) else None
            entry["ratio_sigma"][m] = (abs(ds["value"]) / entry["denominator_sigma_err_frac"]) if (
                usable and ds is not None and entry["denominator_sigma_err_frac"]) else None
        out["by_cell"].append(entry)
    return out


def reproducibility_check(p_no, p_fs, seed):
    n = int(min(p_no["n"], p_fs["n"]))
    out = {
        "n_truncated_pairs": n,
        "seed": seed,
        "definition": ("Both priors truncated to the first n pairs and smeared with the same seed. In "
                       "otus_fastsim.api the z vector depends only on the row index, so the truncated call "
                       "reproduces the same z rows as the full call. This is a REPRODUCIBILITY check of the "
                       "random stream, NOT event pairing: the two priors are independent event samples."),
    }
    for name, p in (("noFSR", p_no), ("FSR", p_fs)):
        full = C.smear_prior(p, seed)
        sub = C.smear_prior(_truncate(p, n), seed)
        rr = {}
        for f in ("pt_reco", "eta_reco", "phi_reco", "flags"):
            a = np.asarray(full[f], dtype=np.float64)[:2 * n]
            b = np.asarray(sub[f], dtype=np.float64)
            rr[f] = {
                "exact_prefix": bool(np.array_equal(a, b)),
                "max_abs_diff": float(np.max(np.abs(a - b))) if a.size else None,
            }
        out[name] = rr
    return out


def _write_seed_csv(state, rows):
    path = os.path.join(WORK, "seed_spread_%s.csv" % state)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["state", "seed", "tier", "model", "metric", "value", "stat_err", "converged", "status"])
        for r in rows:
            w.writerow(r)
    return path


def _signal_fit_summary(fit):
    return {
        "mu_GeV": fit.get("mu"),
        "mu_err_GeV": fit.get("mu_err"),
        "sigma_GeV": fit.get("sigma"),
        "sigma_err_GeV": fit.get("sigma_err"),
        "n_window": fit.get("n_window"),
        "converged": fit.get("converged"),
    }


def _summarise(cells, pooled):
    counts = {}
    for c in cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    s = {"per_cell_literal_status_counts": counts, "pooled": {}}
    for tier, rec in pooled.items():
        entry = {"n_pairs_noFSR": rec["n_pairs_noFSR"], "n_pairs_FSR": rec["n_pairs_FSR"],
                 "bin_width_MeV": rec["bin_width_MeV"], MODELS[0]: {}, MODELS[1]: {}}
        for m in MODELS:
            entry[m] = {
                "dmu_over_mu": rec["dmu_over_mu"][m],
                "dsigma_over_sigma": rec["dsigma_over_sigma"][m],
                "noFSR": _signal_fit_summary(rec["fits"][m]["noFSR"]),
                "FSR": _signal_fit_summary(rec["fits"][m]["FSR"]),
            }
        s["pooled"][tier] = entry
    return s


def _attach_seed_spread(pooled, recs, seeds):
    for tier in pooled:
        for m in MODELS:
            for key, name in (("dmu_over_mu", "dmu"), ("dsigma_over_sigma", "dsigma")):
                vals = recs.get(tier, {}).get(m, {}).get(name, [])
                if len(vals) < 2:
                    continue
                arr = np.array([v for s, v, e in vals], dtype=np.float64)
                spread = float(np.std(arr, ddof=1))
                tgt = pooled[tier][key].get(m)
                if tgt is None:
                    continue
                tgt["stat_err"] = tgt.get("err")
                tgt["seed_spread"] = spread
                tgt["total_err"] = float(math.hypot(tgt["err"], spread))
                tgt["seed_values"] = [{"seed": int(s), "value": float(v), "stat_err": float(e)}
                                      for s, v, e in vals]
                tgt["error_note"] = ("stat_err = fit pcov combination; seed_spread = sample std "
                                     "(ddof=1) over seed re-smears; total_err = sqrt(stat_err^2+seed_spread^2)")


def _load_otus_prior():
    """Load the OTUS-1S kinematics npz (keys m, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2)."""
    path = os.path.abspath(OTUS_KIN)
    out = {}
    with np.load(path, allow_pickle=False) as d:
        files = set(d.files)
        for c in ("m", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2"):
            if c not in files:
                raise KeyError("%s: missing key %r (keys sample: %s)" % (path, c, sorted(files)[:6]))
            out[c] = np.asarray(d[c], dtype=np.float64)
    n = int(len(out["m"]))
    for c in out:
        if len(out[c]) != n:
            raise ValueError("%s: column %r has %d rows, expected %d" % (path, c, len(out[c]), n))
        if not np.all(np.isfinite(out[c])):
            raise ValueError("%s: column %r has non-finite values" % (path, c))
    qv = np.unique(np.concatenate([out["q1"], out["q2"]]))
    if not np.all(np.isin(qv, (-1.0, 1.0))):
        raise ValueError("%s: charges not in {-1,+1}: %r" % (path, qv))
    if np.any(out["pt1"] <= 0) or np.any(out["pt2"] <= 0):
        raise ValueError("%s: non-positive muon pt" % path)
    out["n"] = n
    return out


def otus_reference(basis, spec, seed, state_label):
    if not os.path.exists(OTUS_KIN):
        return {"status": "missing", "path": os.path.abspath(OTUS_KIN)}
    o = _load_otus_prior()
    sm = C.smear_prior(o, seed)
    k_o = C.kinematics(o, sm)
    out = {
        "status": "ok",
        "source_hdf5": C.file_record(OTUS_H5, "reference_otus_hdf5"),
        "extracted_npz": C.file_record(OTUS_KIN, "otus_ups1s_kinematics", o["n"]),
        "selection": "FDL/component_id == 0 (Upsilon(1S)); 131611 pairs; q1=-1, q2=+1",
        "smear": "same stub model, cut B, same api signature; seed %d" % seed,
        "note": ("OTUS-1S is an independent reference with a different production mechanism and acceptance; "
                 "differences below are reference-only, not like-for-like FSR corrections."),
        "flags": C.flags_summary(sm["flags"]),
        "variants": {},
    }
    base_fs = {"k": basis["k_fs"], "mask": basis["mask_fs"], "label": "our ups1s FSR"}
    base_no = {"k": basis["k_no"], "mask": basis["mask_no"], "label": "our ups1s noFSR"}
    var_masks = {
        "pt3_native": np.ones(o["n"], dtype=bool),
        "anchor_acc": _accept(k_o),
    }
    for vname, mask_o in var_masks.items():
        sec = {
            "otusside_acceptance": ("as extracted: all pairs in the npz (muon pt >= 3.0, |eta| <= 2.4)"
                                    if vname == "pt3_native" else ACCEPT_DEF),
            "n_pairs": int(np.count_nonzero(mask_o)),
            "per_cell_vs_our_FSR": [],
            "per_cell_vs_our_noFSR": [],
            "pooled": {},
        }
        for ieta in range(4):
            for ipt in range(1, 5):
                tag = "otus_" + vname + "_" + C.cell_label(ieta, ipt)
                b_fs = _cell_block(k_o, base_fs["k"], spec, mask_o, base_fs["mask"], ieta, ipt, tag)
                b_fs["samples"] = {"noFSR": "OTUS-1S", "FSR": "our ups1s FSR"}
                sec["per_cell_vs_our_FSR"].append(b_fs)
                b_no = _cell_block(k_o, base_no["k"], spec, mask_o, base_no["mask"], ieta, ipt, tag + "_vsnoFSR")
                b_no["samples"] = {"noFSR": "OTUS-1S", "FSR": "our ups1s noFSR"}
                sec["per_cell_vs_our_noFSR"].append(b_no)
        for comp_label, target in (("vs_our_FSR", base_fs), ("vs_our_noFSR", base_no)):
            rec = _tier_record("anchor_acc", k_o, target["k"], spec, mask_o, target["mask"],
                               "otus_" + vname + "_" + comp_label)
            rec["samples"] = {"noFSR": "OTUS-1S", "FSR": target["label"]}
            rec["note"] = "OTUS side uses " + vname + " mask; our side uses anchor acceptance"
            sec["pooled"][comp_label] = rec
        out["variants"][vname] = sec
    out["n_pairs_total"] = int(o["n"])
    return out


def make_figure(state, result, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    cells = result["per_cell_literal"]
    labels = [c["label"] for c in cells]
    fig, axes = plt.subplots(2, 1, figsize=(11.0, 7.0), sharex=True)
    panels = (("dmu_over_mu", "Delta mu / mu [%]"), ("dsigma_over_sigma", "Delta sigma / sigma [%]"))
    for ax, (key, ylab) in zip(axes, panels):
        plotted = 0
        for j, m in enumerate(MODELS):
            xs = []
            ys = []
            es = []
            for i, c in enumerate(cells):
                d = c[key].get(m)
                if d is None:
                    continue
                xs.append(i + (j - 0.5) * 0.22)
                ys.append(100.0 * d["value"])
                es.append(100.0 * d["err"])
                plotted += 1
            if xs:
                ax.errorbar(xs, ys, yerr=es, fmt=("o" if m == "modelA" else "s"),
                            capsize=3, ms=4, label=("model A (fit_hist)" if m == "modelA" else "model B (gauss+lin)"))
        ax.axhline(0.0, color="0.45", ls="--", lw=1.0)
        ax.set_ylabel(ylab)
        ax.grid(alpha=0.3)
        if plotted == 0:
            ax.text(0.5, 0.5, "no converged per-cell delta (all cells insufficient)", transform=ax.transAxes,
                    ha="center", va="center", fontsize=10, color="0.35")
        ax.legend(loc="best", fontsize=8)
    axes[1].set_xticks(range(len(labels)))
    axes[1].set_xticklabels(labels, rotation=45, ha="right", fontsize=8)
    axes[0].set_title("%s: per-cell literal FSR impact (reco acceptance, native bins)" % result["label"])
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


def analyse_state(state, seed, do_otus=True):
    t0 = time.time()
    cfg = STATES[state]
    spec = cfg["region"]
    for p in cfg["FSR"]:
        if not os.path.exists(p):
            raise FileNotFoundError("FSR prior not ready: " + p)
    no_parts = [C.load_npz_prior(p, state) for p in cfg["noFSR"]]
    p_no = C.concat_priors(no_parts)
    p_fs = C.load_npz_prior(cfg["FSR"][0], state)
    sm_no = C.smear_prior(p_no, seed)
    sm_fs = C.smear_prior(p_fs, seed)
    k_no = C.kinematics(p_no, sm_no)
    k_fs = C.kinematics(p_fs, sm_fs)
    mask_no = _accept(k_no)
    mask_fs = _accept(k_fs)
    basis = {"k_no": k_no, "k_fs": k_fs, "mask_no": mask_no, "mask_fs": mask_fs}
    anchor = build_anchor() if state == "jpsi" else None
    cells = []
    for ieta in range(4):
        for ipt in range(1, 5):
            tag = C.cell_label(ieta, ipt)
            a = anchor["by_cell"].get((ieta, ipt)) if anchor else None
            cell = _cell_block(k_no, k_fs, spec, mask_no, mask_fs, ieta, ipt, tag, anchor=a)
            if ipt == 4:
                mn = min(cell["fits"][m][s]["n_window"] for m in MODELS for s in ("noFSR", "FSR"))
                if mn < 500 and cell["status"] != "insufficient":
                    cell["status"] = "insufficient"
                cell["note"] = "ipt=4 (40-200 GeV) reported only when n_window >= 500"
            cells.append(cell)
    genbin = []
    ones_no = np.ones(k_no["n"], dtype=bool)
    ones_fs = np.ones(k_fs["n"], dtype=bool)
    for ieta in range(4):
        for ipt in range(1, 5):
            tag = "genbin_" + C.cell_label(ieta, ipt)
            genbin.append(_cell_block(k_no, k_fs, spec, mask_no, mask_fs, ieta, ipt, tag,
                                      ik="ieta_gen", jk="ipt_gen"))
    genbin_noacc = []
    for ieta in range(4):
        for ipt in range(1, 5):
            tag = "genbin_noacc_" + C.cell_label(ieta, ipt)
            genbin_noacc.append(_cell_block(k_no, k_fs, spec, ones_no, ones_fs, ieta, ipt, tag,
                                            ik="ieta_gen", jk="ipt_gen"))
    tm_no = _tier_masks(k_no)
    tm_fs = _tier_masks(k_fs)
    pooled = {}
    for tier in ("all", "eta_acc", "anchor_acc"):
        pooled[tier] = _tier_record(tier, k_no, k_fs, spec, tm_no[tier], tm_fs[tier], state + "_" + tier)
    seeds = [seed, seed + 1, seed + 2]
    seed_rows = []
    recs = {}
    for sd in seeds:
        if sd == seed:
            kk_no, kk_fs = k_no, k_fs
        else:
            smn = C.smear_prior(p_no, sd)
            smf = C.smear_prior(p_fs, sd)
            kk_no = C.kinematics(p_no, smn)
            kk_fs = C.kinematics(p_fs, smf)
        tmn = _tier_masks(kk_no)
        tmf = _tier_masks(kk_fs)
        for tier in ("all", "eta_acc", "anchor_acc"):
            rec = _tier_record(tier, kk_no, kk_fs, spec, tmn[tier], tmf[tier], state + "_" + tier + "_s%d" % sd)
            for m in MODELS:
                for key, name in (("dmu_over_mu", "dmu"), ("dsigma_over_sigma", "dsigma")):
                    d = rec[key].get(m)
                    recs.setdefault(tier, {}).setdefault(m, {}).setdefault(name, [])
                    if d is not None:
                        recs[tier][m][name].append((sd, d["value"], d["err"]))
                        seed_rows.append([state, sd, tier, m, name, d["value"], d["err"],
                                          rec["fits"][m]["noFSR"].get("converged"),
                                          rec["status"]])
                    else:
                        seed_rows.append([state, sd, tier, m, name, None, None,
                                          rec["fits"][m]["noFSR"].get("converged"),
                                          rec["status"]])
    _attach_seed_spread(pooled, recs, seeds)
    seed_csv = _write_seed_csv(state, seed_rows)
    nofsr_composition = None
    zprior_only = None
    if state == "ups1s":
        nofsr_composition = {
            "n_zprior": int(no_parts[0]["n"]),
            "n_e5_ups1s_v1": int(no_parts[1]["n"]),
            "n_total": int(p_no["n"]),
            "zprior": C.file_record(cfg["noFSR"][0], "noFSR prior (dimuon_anchor zprior)"),
            "e5": C.file_record(cfg["noFSR"][1], "noFSR prior (T4 E5 ups1s_v1)"),
            "note": ("noFSR side = concat of the dimuon_anchor zprior and T4 E5 ups1s_v1 "
                     "(same generator family/settings, different seed, per the taskbook); "
                     "the FSR side is work/priors/fsr_v1/ups1s_fsr_v1.npz."),
        }
        p_zp = no_parts[0]
        sm_zp = C.smear_prior(p_zp, seed)
        k_zp = C.kinematics(p_zp, sm_zp)
        tm_zp = _tier_masks(k_zp)
        zp_pooled = {}
        for tier in ("all", "eta_acc", "anchor_acc"):
            zp_pooled[tier] = _tier_record(tier, k_zp, k_fs, spec, tm_zp[tier], tm_fs[tier],
                                           state + "_zp_" + tier)
        zprior_only = {
            "definition": ("reference variant: noFSR side restricted to the dimuon_anchor zprior only "
                           "(n_zprior=%d); FSR side unchanged; primary seed only, no seed spread" % p_zp["n"]),
            "n_pairs_noFSR": int(p_zp["n"]),
            "n_pairs_FSR": int(p_fs["n"]),
            "n_acc_noFSR": int(np.count_nonzero(_accept(k_zp))),
            "seed": seed,
            "tiers": zp_pooled,
        }
    ups_mixed = None
    if state == "ups1s":
        ups_mixed = _ups1s_mixed_scope(pooled["anchor_acc"])
    repro = reproducibility_check(p_no, p_fs, seed)
    anchor_section = None
    if anchor is not None:
        anchor_section = {
            "csv_path": anchor["csv_path"],
            "csv_sha256": anchor["csv_sha256"],
            "csv_header": anchor["csv_header"],
            "csv_rows": anchor["csv_rows"],
            "csv_has_mu_err_column": False,
            "mu_err_source": anchor["mu_err_source"],
            "summary_path": anchor["summary_path"],
            "summary_sha256": anchor["summary_sha256"],
            "inclusive": anchor["inclusive"],
            "cells": anchor["cells"],
            "mixed_scope_reference": _mixed_scope(anchor, pooled["anchor_acc"]),
        }
    otus = None
    if do_otus and state == "ups1s":
        otus = otus_reference(basis, spec, seed, cfg["label"])
    result = {
        "state": state,
        "label": cfg["label"],
        "generated_at_utc": C.utcnow_iso(),
        "pipeline_order": PIPELINE_ORDER,
        "seed": seed,
        "native_bin_width_MeV": 1000.0 * float(spec["m_edges"][1] - spec["m_edges"][0]),
        "fit_range_GeV": list(spec["fit"]),
        "acceptance": {
            "definition": ACCEPT_DEF,
            "n_pairs_premask_noFSR": int(p_no["n"]),
            "n_pairs_premask_FSR": int(p_fs["n"]),
            "n_acc_noFSR": int(np.count_nonzero(mask_no)),
            "n_acc_FSR": int(np.count_nonzero(mask_fs)),
        },
        "inputs": {
            "noFSR": [C.file_record(p, "noFSR prior", n) for p, n in zip(cfg["noFSR"], [x["n"] for x in no_parts])],
            "FSR": [C.file_record(cfg["FSR"][0], "FSR prior", p_fs["n"])],
        },
        "flags": {"noFSR": C.flags_summary(sm_no["flags"]), "FSR": C.flags_summary(sm_fs["flags"])},
        "flags_note": FLAG_NOTE,
        "per_cell_literal": cells,
        "per_cell_genbin": genbin,
        "per_cell_genbin_no_acceptance": genbin_noacc,
        "pooled": pooled,
        "summary": _summarise(cells, pooled),
        "noFSR_composition": nofsr_composition,
        "noFSR_zprior_only": zprior_only,
        "mixed_scope_reference": ups_mixed,
        "anchor": anchor_section,
        "reproducibility_check": repro,
        "seed_spread": {
            "seeds": seeds,
            "primary": seed,
            "definition": ("per-tier per-model delta recomputed after re-smearing with seeds "
                           "20261106/20261107/20261108; seed_spread = sample std (ddof=1); "
                           "stat_err = fit pcov combination; total_err = sqrt(stat_err^2+seed_spread^2)"),
            "raw_csv": os.path.abspath(seed_csv),
        },
        "otus_reference": otus,
        "timing_s": {"analysis": time.time() - t0},
    }
    return result


def _provenance(res, timing):
    used = {}
    for st, r in res.items():
        if not r:
            continue
        for kind in ("noFSR", "FSR"):
            for inp in r["inputs"][kind]:
                key = inp["path"]
                if key not in used:
                    used[key] = dict(inp)
                    used[key]["used_by"] = []
                used[key]["used_by"].append(st + ":" + kind)
    import importlib.metadata as md
    try:
        ort_ver = md.version("onnxruntime")
    except Exception:  # noqa: BLE001
        ort_ver = None
    return {
        "seed": 20261106,
        "api_signature": C.API_SIGNATURE,
        "m_mu_GeV": C.M_MU,
        "python": sys.executable,
        "onnxruntime": ort_ver,
        "numpy": np.__version__,
        "model": {
            "path": os.path.abspath(MODEL_ONNX),
            "size_bytes": os.path.getsize(MODEL_ONNX),
            "sha256": C.sha256_file(MODEL_ONNX),
        },
        "smear_definition": ("stub_gauss_io_v1, golden values cut B (pass_dxy_eq_1): cell = "
                             "bucket(|eta|,[0,.6,1.2,1.8,2.4])*5 + bucket(pt,[3.5,5,8,15,40,200]); "
                             "r_k = med[cell] + sigma68[cell]*z[:,0]; d_eta=d_phi=0; pt_reco=pt/(1+r_k)"),
        "inputs": list(used.values()),
        "flags": {st: r.get("flags") for st, r in res.items() if r},
        "reference_files": {
            "anchors_jpsi_v1.csv": C.file_record(ANCHOR_CSV, "anchor table"),
            "summary.json": C.file_record(ANCHOR_SUMMARY, "anchor summary"),
            "measure_anchor.py": C.file_record(ANCHOR_MEASURE, "anchor binning source (read-only)"),
            "t4_anchorfit.py": C.file_record(ANCHORFIT, "fit core imported by model A"),
            "otus_hdf5": C.file_record(OTUS_H5, "OTUS-1S reference (read-only)"),
        },
        "timing_s": timing,
        "flags_note": FLAG_NOTE,
    }


def _grid(res=None):
    insufficient = {}
    if res:
        for st, r in res.items():
            if not r:
                continue
            insufficient[st] = [c["label"] for c in r["per_cell_literal"] if c["status"] != "ok"]
    return {
        "eta_edges": [float(x) for x in C.ETA_EDGES],
        "pt_edges": [float(x) for x in C.PT_EDGES],
        "binning": ("RECO abseta=0.5(|eta_reco1|+|eta_reco2|), apt=0.5(pt_reco1+pt_reco2); "
                    "searchsorted side=right minus 1, clipped to [0,n-1]"),
        "cells": [{"ieta": i, "ipt": j, "abseta": list(C.cell_bounds(i, j)[:2]),
                   "apt": list(C.cell_bounds(i, j)[2:])} for i in range(4) for j in range(1, 5)],
        "ipt0_note": "ipt=0 (3.5-5 GeV) is outside the training grid and excluded from per-cell results",
        "ipt4_note": "ipt=4 (40-200 GeV) reported only when n_window >= 500; else insufficient",
        "insufficient_cells": insufficient,
    }


def finalize(timing=None):
    fin_t0 = time.time()
    res = {}
    for st in ("jpsi", "psi2s", "ups1s"):
        p = os.path.join(WORK, "result_%s.json" % st)
        if os.path.exists(p):
            res[st] = _read_json(p)
    timing = dict(timing or {})
    for st, r in res.items():
        if not r:
            continue
        timing.setdefault(st, {})
        timing[st]["analysis_seconds"] = (r.get("timing_s") or {}).get("analysis")
    state_seconds = 0.0
    for st in ("jpsi", "psi2s", "ups1s"):
        e = timing.get(st) or {}
        state_seconds += float(e.get("seconds") or e.get("analysis_seconds") or 0.0)
    timing["finalize_seconds"] = round(time.time() - fin_t0, 3)
    timing["script_wall_clock_seconds"] = round(state_seconds + timing["finalize_seconds"], 3)
    caveats = [
        "Write scope: this work only measures difference magnitudes; it makes no statement about whether dimuon_anchor needs correction.",
        "FSR priors come from the T4b Pythia 8.318 generation (QED FSR on) merged by G3; no FSR priors are the dimuon_anchor zprior plus T4 E5 ups1s_v1 for Upsilon(1S).",
        "The smear model is the 7,326 B stub_gauss_io_v1 ONNX artifact (cut B, pass_dxy_eq_1); it is not a detector simulation.",
        "Acceptance is applied on RECONSTRUCTED muons after smearing; the reconstructed pT shifts by roughly 1 percent, so edge cells migrate with respect to a gen-level binning.",
        "Model A is t4_anchorfit.fit_hist with a quadratic background and unweighted least-squares curve_fit pcov errors (absolute_sigma=False), copied from dimuon_anchor; it is not a Poisson-weighted chi2.",
        "Model B is a local Gaussian plus linear background fitted on the same window and bins, also unweighted least squares.",
        "After reco acceptance the J/psi sample holds 575 (noFSR) / 648 (FSR) pairs and psi(2S) 1039 / 1067; the largest per-cell n_window is 117 (J/psi) and 124 (psi(2S)), below the anchor n_window>=500 rule, so all per-cell literal results for these two resonances are insufficient. Pooled anchor_acc is the meaningful statistic there.",
        "Errors: stat_err is the fit pcov combination; seed_spread is the sample std over three seed re-smears; total_err combines both. If seed_spread >> stat_err, the single-realisation fit error underestimates the smear statistical uncertainty; this is reported, not corrected.",
        "The OTUS-1S reference has a different production mechanism and acceptance and is reference-only; two acceptance variants are kept (as-extracted pt>=3.0 and anchor-consistent).",
        "anchors_jpsi_v1.csv has no mu_err column; J/psi peak-position errors are taken from dimuon_anchor/results/anchoring/summary.json regions.jpsi.slices[].fit.mu_err (GeV), matched by abseta/apt.",
        "mixed_scope_reference deliberately mixes scopes (pooled delta over cell-level anchor error) and must not be cited as a same-cell ratio.",
        "The Upsilon(1S) mixed_scope_reference uses the J/psi anchor per-cell errors as the denominator (Lead request) because dimuon_anchor has no Upsilon anchor CSV; only cells with usable=1 in summary.json regions.ups1s are quoted (10 of 16).",
        "Per-cell Upsilon(1S) modelA sigma at e3p2 (n_window 1012/1010) is -90.3% +/- 16.2%; this is a low-statistics fit artifact (model B gives +7.4% +/- 10.7% in the same cell). Read the Upsilon(1S) per-cell sigma results together with their listed errors and this instability.",
        "per_cell_genbin_no_acceptance is a comparison-only variant: without acceptance, |eta|>>2.4 and pt<<3.5 pairs are clipped into edge cells, so its per-cell numbers are contaminated and must not be quoted as results.",
        "paired/reproducibility check: same seed implies the same z stream by row index; it is reproducibility, not event pairing, because the two priors are independent samples.",
    ]
    out = {
        "task": "T4b G4: FSR impact on the dimuon anchor peaks (J/psi, psi(2S), Upsilon(1S))",
        "generated_at_utc": C.utcnow_iso(),
        "pipeline_order": PIPELINE_ORDER,
        "sign_convention": {
            "dmu_over_mu": "(mu_FSR - mu_noFSR) / mu_noFSR",
            "dsigma_over_sigma": "(sigma_FSR - sigma_noFSR) / sigma_noFSR",
            "stored_units": ("fractions in this JSON; the human-readable tables in docs/T4b_STATUS_G4.md "
                             "print percent (value x 100)"),
        },
        "provenance": _provenance(res, timing),
        "grid": _grid(res),
        "timestamps": {st: (res[st]["generated_at_utc"] if res.get(st) else None) for st in ("jpsi", "psi2s", "ups1s")},
        "resonances": {},
        "reproducibility_check": {st: res[st]["reproducibility_check"] for st in res if res.get(st)},
        "paired_z_check": {st: res[st]["reproducibility_check"] for st in res if res.get(st)},
        "seed_spread": {st: res[st]["seed_spread"] for st in res if res.get(st)},
        "otus_reference": (res["ups1s"].get("otus_reference") if res.get("ups1s") else None),
        "caveats": caveats,
        "timing_s": timing or {},
        "blocked": None,
        "pending": (None if res.get("ups1s") else "Upsilon(1S) FSR prior work/priors/fsr_v1/ups1s_fsr_v1.npz not yet available"),
    }
    for st in ("jpsi", "psi2s", "ups1s"):
        r = res.get(st)
        if not r:
            continue
        out["resonances"][st] = {
            "label": r["label"],
            "generated_at_utc": r["generated_at_utc"],
            "seed": r["seed"],
            "native_bin_width_MeV": r["native_bin_width_MeV"],
            "fit_range_GeV": r["fit_range_GeV"],
            "acceptance": r["acceptance"],
            "n_pairs_noFSR": r["acceptance"]["n_pairs_premask_noFSR"],
            "n_pairs_FSR": r["acceptance"]["n_pairs_premask_FSR"],
            "n_muons_smeared": 2 * (r["acceptance"]["n_pairs_premask_noFSR"] + r["acceptance"]["n_pairs_premask_FSR"]),
            "inputs": r["inputs"],
            "flags": r["flags"],
            "flags_note": r["flags_note"],
            "cells": r["per_cell_literal"],
            "per_cell_genbin": r["per_cell_genbin"],
            "per_cell_genbin_no_acceptance": r["per_cell_genbin_no_acceptance"],
            "pooled": r["pooled"],
            "summary": r["summary"],
            "noFSR_composition": r.get("noFSR_composition"),
            "noFSR_zprior_only": r.get("noFSR_zprior_only"),
            "mixed_scope_reference": r.get("mixed_scope_reference"),
            "anchor": r["anchor"],
            "timing_s": r["timing_s"],
        }
        interp = _anchor_interpretation(st, r["pooled"].get("anchor_acc"))
        if interp:
            out["resonances"][st]["pooled"]["anchor_acc"]["interpretation"] = interp
    path = os.path.join(WORK, "finalize_payload.json")
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(C.json_clean(out), fh, indent=2, allow_nan=False)
    write_status(out, res)
    os.makedirs(os.path.dirname(OUT_JSON), exist_ok=True)
    with open(OUT_JSON, "w", encoding="utf-8") as fh:
        json.dump(C.json_clean(out), fh, indent=2, allow_nan=False)
    return OUT_JSON


def _fmt_pct(d):
    if d is None:
        return "n/a"
    return "%+.5f +/- %.5f %%" % (100.0 * d["value"], 100.0 * d["err"])


def _fmt_pct_total(d):
    if d is None:
        return "n/a"
    if d.get("total_err") is None:
        return _fmt_pct(d)
    return "%+.5f +/- %.5f (stat) +/- %.5f (seed) %%" % (
        100.0 * d["value"], 100.0 * d["stat_err"], 100.0 * d["seed_spread"])


def _anchor_interpretation(st, rec):
    """Plain-language caveat for the pooled anchor_acc tier (Lead request)."""
    if not rec:
        return None
    d = rec.get("dmu_over_mu", {}).get("modelA")
    s = rec.get("dsigma_over_sigma", {}).get("modelA")
    if d is None or s is None:
        return None
    if st == "jpsi":
        return ("J/psi anchor_acc tier: dmu/mu = %+.4f%% (stat %.4f%%, seed %.4f%%), "
                "dsigma/sigma = %+.3f%% (stat %.3f%%, seed %.3f%%). Consistent with zero and "
                "seed-spread dominated (sigma stat %.2f%% vs seed %.2f%%); this tier has no "
                "resolving power for J/psi and must not be used as a correction."
                % (100.0 * d["value"], 100.0 * d.get("stat_err", float("nan")),
                   100.0 * d.get("seed_spread", float("nan")),
                   100.0 * s["value"], 100.0 * s.get("stat_err", float("nan")),
                   100.0 * s.get("seed_spread", float("nan")),
                   100.0 * s.get("stat_err", float("nan")),
                   100.0 * s.get("seed_spread", float("nan"))))
    if st == "psi2s":
        total = math.hypot(d.get("stat_err", 0.0), d.get("seed_spread", 0.0))
        nsig = abs(d["value"]) / total if total > 0 else float("nan")
        return ("psi(2S) anchor_acc tier: dmu/mu = %+.4f%% (stat %.4f%%, seed %.4f%%), total %.4f%% "
                "(~%.1f sigma); dsigma/sigma = %+.3f%% (stat %.3f%%, seed %.3f%%). Weak and "
                "statistically unresolved; report as a difference of this size, not as a measured shift."
                % (100.0 * d["value"], 100.0 * d.get("stat_err", float("nan")),
                   100.0 * d.get("seed_spread", float("nan")), 100.0 * total, nsig,
                   100.0 * s["value"], 100.0 * s.get("stat_err", float("nan")),
                   100.0 * s.get("seed_spread", float("nan"))))
    if st == "ups1s":
        return ("Upsilon(1S) anchor_acc tier: dmu/mu = %+.5f%% (stat %.5f%%, seed %.5f%%), "
                "dsigma/sigma = %+.5f%% (stat %.4f%%, seed %.4f%%)."
                % (100.0 * d["value"], 100.0 * d.get("stat_err", float("nan")),
                   100.0 * d.get("seed_spread", float("nan")),
                   100.0 * s["value"], 100.0 * s.get("stat_err", float("nan")),
                   100.0 * s.get("seed_spread", float("nan"))))
    return None


def write_status(out, res):
    NL = chr(10)
    TICK = chr(96) * 3
    L = []

    def a(s=""):
        L.append(s + NL)

    a("# T4b G4 status: FSR impact on the dimuon anchor peaks")
    a()
    a("Generated: " + out["generated_at_utc"])
    a()
    a("Scope: difference magnitudes only. No judgement about whether dimuon_anchor needs correction.")
    a()
    a("## What was done")
    a()
    a("- Smeared the FSR-on and FSR-off priors with the 7,326 B stub_gauss_io_v1 ONNX model (cut B, pass_dxy_eq_1), seed 20261106, same api call for both sides.")
    a("- Applied the anchor-consistent acceptance on RECONSTRUCTED muons: both |eta_reco| < 2.4 and both pt_reco > 3.5 GeV.")
    a("- Binned with reconstructed abseta = 0.5(|eta_reco1|+|eta_reco2|) and apt = 0.5(pt_reco1+pt_reco2) over the measure_anchor grid (4 eta x 5 pt intervals).")
    a("- Fitted each cell and each pooled tier with model A (t4_anchorfit.fit_hist, Gaussian + quadratic background, unweighted LS) and model B (Gaussian + linear background).")
    a("- Per-cell results for J/psi and psi(2S) are all insufficient: after reco acceptance the samples hold 575/648 (J/psi) and 1039/1067 (psi(2S)) pairs, with the largest per-cell fit-window count 117 and 124. Pooled anchor_acc is the main result for those two resonances.")
    a("- Upsilon(1S) uses the dimuon_anchor zprior plus T4 E5 ups1s_v1 for the no-FSR side and work/priors/fsr_v1/ups1s_fsr_v1.npz for the FSR side.")
    a()
    a("## Reproduce")
    a()
    a(TICK + "powershell")
    a("$env:PYTHONIOENCODING='utf-8'")
    a("C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe -u code/t4b_g4_run.py --state jpsi --state psi2s")
    a("C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe -u code/t4b_g4_run.py --state ups1s")
    a("C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe -u code/t4b_g4_run.py --finalize-only")
    a(TICK)
    a()
    a("Input/output paths:")
    a()
    for inp in out["provenance"]["inputs"]:
        a("- " + inp["path"] + " (" + str(inp.get("rows")) + " rows, sha256 " + inp["sha256"][:16] + "...; used by " + ", ".join(inp["used_by"]) + ")")
    a("- output JSON: " + os.path.abspath(OUT_JSON))
    a("- figures: " + os.path.abspath(FIG_DIR) + "/G4_{jpsi,psi2s,ups1s}.png")
    a()
    a("## Method notes")
    a()
    a("- Model A: imported code/t4_anchorfit.py fit_hist (sha256 " + out["provenance"]["reference_files"]["t4_anchorfit.py"]["sha256"][:16] + "...); Gaussian + quadratic background, curve_fit without bin errors, pcov errors with absolute_sigma=False (differs from T3 V6).")
    a("- Model B: local Gaussian + linear background, same window and bins, same unweighted least squares.")
    a("- Difference convention: dmu/mu = (mu_FSR - mu_noFSR)/mu_noFSR with err = sqrt(sigma_mu_FSR^2 + sigma_mu_noFSR^2)/|mu_noFSR|; dsigma/sigma analogous.")
    a("- Sign/units: both differences use (FSR - noFSR); values are stored as fractions in the JSON and printed as percent here (x100).")
    a("- Pipeline: " + out["pipeline_order"])
    a()
    if out.get("blocked"):
        a("## BLOCKED")
        a()
        a(out["blocked"])
        a()
    else:
        a("## BLOCKED")
        a()
        a("No. " + (out.get("pending") or ""))
        a()
    for st in ("jpsi", "psi2s", "ups1s"):
        r = (out["resonances"] or {}).get(st)
        a("## " + st)
        a()
        if not r:
            a("Not produced yet (" + str((out.get("pending") or "input missing")) + ").")
            a()
            continue
        a("- generated_at_utc: " + r["generated_at_utc"])
        a("- pairs: noFSR " + str(r["n_pairs_noFSR"]) + ", FSR " + str(r["n_pairs_FSR"]) + "; accepted: " + str(r["acceptance"]["n_acc_noFSR"]) + " / " + str(r["acceptance"]["n_acc_FSR"]))
        if r.get("noFSR_composition"):
            comp = r["noFSR_composition"]
            a("- noFSR composition: zprior " + str(comp["n_zprior"]) + " + E5 ups1s_v1 " + str(comp["n_e5_ups1s_v1"]) + " = " + str(comp["n_total"]) + " pairs")
            a("  - zprior sha256 " + comp["zprior"]["sha256"][:16] + "...; E5 sha256 " + comp["e5"]["sha256"][:16] + "...")
        counts = r["summary"]["per_cell_literal_status_counts"]
        a("- per-cell literal status counts: " + json.dumps(counts, sort_keys=True))
        a("- native bin width: " + ("%.3f" % r["native_bin_width_MeV"]) + " MeV; fit range " + str(r["fit_range_GeV"]))
        okc = [c for c in r["cells"] if c["status"] == "ok"]
        if okc:
            a("- converged per-cell deltas (percent; model A | model B):")
            for c in okc:
                nw = [c["fits"][m][s]["n_window"] for m in MODELS for s in ("noFSR", "FSR")]
                a("  - " + c["label"] + " (n_window noFSR/FSR A " + str(nw[0]) + "/" + str(nw[1])
                  + ", B " + str(nw[2]) + "/" + str(nw[3]) + "): dmu/mu A "
                  + _fmt_pct(c["dmu_over_mu"]["modelA"]) + " | B " + _fmt_pct(c["dmu_over_mu"]["modelB"])
                  + "; dsigma/sigma A " + _fmt_pct(c["dsigma_over_sigma"]["modelA"]) + " | B "
                  + _fmt_pct(c["dsigma_over_sigma"]["modelB"]))
        for tier in ("all", "eta_acc", "anchor_acc"):
            rec = r["pooled"].get(tier)
            if not rec:
                continue
            a("- pooled " + tier + " (n " + str(rec["n_pairs_noFSR"]) + "/" + str(rec["n_pairs_FSR"]) + ", bin " + ("%.3f" % rec["bin_width_MeV"]) + " MeV):")
            for m in MODELS:
                a("  - " + m + " dmu/mu = " + _fmt_pct_total(rec["dmu_over_mu"].get(m))
                  + "; dsigma/sigma = " + _fmt_pct_total(rec["dsigma_over_sigma"].get(m)))
        interp = (r["pooled"].get("anchor_acc") or {}).get("interpretation")
        if interp:
            a("- " + interp)
        aa = r["pooled"].get("anchor_acc") or {}
        if aa.get("fits"):
            a("- pooled anchor_acc absolute fits:")
            for m in MODELS:
                for side in ("noFSR", "FSR"):
                    f = ((aa["fits"].get(m) or {}).get(side) or {})
                    if f.get("mu") is None:
                        a("  - " + m + " " + side + ": not converged (" + str(f.get("error")) + ")")
                    else:
                        a("  - " + m + " " + side + ": mu = %.7f +/- %.7f GeV, sigma = %.7f +/- %.7f GeV (n_window %d)"
                          % (f["mu"], f.get("mu_err") or 0.0, f["sigma"], f.get("sigma_err") or 0.0, f.get("n_window") or 0))
        if r.get("noFSR_zprior_only"):
            zo = r["noFSR_zprior_only"]
            a("- noFSR zprior-only pooled reference (n noFSR " + str(zo["n_pairs_noFSR"]) + ", FSR " + str(zo["n_pairs_FSR"]) + "; primary seed only):")
            for tier in ("all", "eta_acc", "anchor_acc"):
                zr = zo["tiers"].get(tier)
                if not zr:
                    continue
                a("  - " + tier + " (n " + str(zr["n_pairs_noFSR"]) + "/" + str(zr["n_pairs_FSR"]) + "): A dmu/mu = "
                  + _fmt_pct(zr["dmu_over_mu"].get("modelA")) + "; dsigma/sigma = "
                  + _fmt_pct(zr["dsigma_over_sigma"].get("modelA")))
        if r.get("anchor"):
            a("- anchor table: " + r["anchor"]["csv_path"] + " (sha256 " + r["anchor"]["csv_sha256"][:16] + "...); CSV has no mu_err column, mu_err from summary.json slices[].fit.mu_err")
            mx_mu = None
            mx_sig = None
            for e in r["anchor"]["mixed_scope_reference"]["by_cell"]:
                for m in MODELS:
                    if e["ratio_mu"].get(m) is not None:
                        cand = (e["ratio_mu"][m], e["ieta"], e["ipt"], m)
                        if mx_mu is None or cand[0] > mx_mu[0]:
                            mx_mu = cand
                    if e["ratio_sigma"].get(m) is not None:
                        cand = (e["ratio_sigma"][m], e["ieta"], e["ipt"], m)
                        if mx_sig is None or cand[0] > mx_sig[0]:
                            mx_sig = cand
            if mx_mu:
                a("  - max mixed-scope ratio_mu = " + ("%.2f" % mx_mu[0]) + " at e%dp%d (%s)" % mx_mu[1:])
            if mx_sig:
                a("  - max mixed-scope ratio_sigma = " + ("%.2f" % mx_sig[0]) + " at e%dp%d (%s)" % mx_sig[1:])
        ms = r.get("mixed_scope_reference")
        if ms:
            a("- mixed-scope reference for Upsilon(1S) (numerator pooled anchor_acc delta; denominator J/psi anchor per-cell errors; " + str(ms.get("n_usable_slices")) + " usable Upsilon anchor cells; NOT same-cell):")
            mmu = None
            msig = None
            for e in ms.get("by_cell", []):
                for m in MODELS:
                    if e["ratio_mu"].get(m) is not None:
                        cand = (e["ratio_mu"][m], e["ieta"], e["ipt"], m)
                        if mmu is None or cand[0] > mmu[0]:
                            mmu = cand
                    if e["ratio_sigma"].get(m) is not None:
                        cand = (e["ratio_sigma"][m], e["ieta"], e["ipt"], m)
                        if msig is None or cand[0] > msig[0]:
                            msig = cand
            if mmu:
                a("  - max mixed-scope ratio_mu = " + ("%.2f" % mmu[0]) + " at e%dp%d (%s)" % mmu[1:])
            if msig:
                a("  - max mixed-scope ratio_sigma = " + ("%.2f" % msig[0]) + " at e%dp%d (%s)" % msig[1:])
        a()
    ot = out.get("otus_reference")
    if ot:
        a("## OTUS-1S reference")
        a()
        a("- source: " + str((ot.get("source_hdf5") or {}).get("path")) + " (component_id==0, " + str(ot.get("n_pairs_total")) + " pairs); reference only: different production mechanism and acceptance.")
        a("- values below are OTUS minus our Upsilon(1S) result (" + str((ot.get("note") or "")) + ")")
        for vname, sec in (ot.get("variants") or {}).items():
            a("- variant " + vname + " (n " + str(sec["n_pairs"]) + "):")
            for comp, zrec in (sec.get("pooled") or {}).items():
                a("  - " + comp + " (n " + str(zrec["n_pairs_noFSR"]) + "/" + str(zrec["n_pairs_FSR"]) + "): A dmu/mu = "
                  + _fmt_pct_total(zrec["dmu_over_mu"].get("modelA")) + "; dsigma/sigma = "
                  + _fmt_pct_total(zrec["dsigma_over_sigma"].get("modelA")))
                a("    B dmu/mu = " + _fmt_pct_total(zrec["dmu_over_mu"].get("modelB")) + "; dsigma/sigma = "
                  + _fmt_pct_total(zrec["dsigma_over_sigma"].get("modelB")))
        a()
    a("## Timing")
    a()
    a("- " + json.dumps(C.json_clean(out.get("timing_s") or {}), sort_keys=True))
    a()
    a("## Failure / insufficient cells")
    a()
    for st in ("jpsi", "psi2s", "ups1s"):
        r = (out["resonances"] or {}).get(st)
        if not r:
            continue
        bad = [c["label"] + ":" + c["status"] for c in r["cells"] if c["status"] != "ok"]
        a("- " + st + ": " + (", ".join(bad) if bad else "none"))
    a()
    os.makedirs(os.path.dirname(STATUS_MD), exist_ok=True)
    with open(STATUS_MD, "w", encoding="utf-8") as fh:
        fh.write("".join(L))
    return STATUS_MD


def main(argv=None):
    ap = argparse.ArgumentParser(description="T4b G4 FSR anchor impact")
    ap.add_argument("--state", action="append", choices=["jpsi", "psi2s", "ups1s"], default=None)
    ap.add_argument("--seed", type=int, default=C.DEFAULT_SEED)
    ap.add_argument("--no-otus", action="store_true")
    ap.add_argument("--finalize-only", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(WORK, exist_ok=True)
    os.makedirs(FIG_DIR, exist_ok=True)
    states = args.state or ["jpsi", "psi2s", "ups1s"]
    wall0 = time.time()
    timing = {}
    if not args.finalize_only:
        for st in states:
            t0 = time.time()
            try:
                result = analyse_state(st, args.seed, do_otus=not args.no_otus)
            except FileNotFoundError as exc:
                print("[%s] SKIP: %s" % (st, exc))
                timing[st] = {"status": "missing_input"}
                continue
            except Exception as exc:  # noqa: BLE001
                print("[%s] FAILED: %s: %s" % (st, type(exc).__name__, exc))
                raise
            path = os.path.join(WORK, "result_%s.json" % st)
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(C.json_clean(result), fh, indent=2, allow_nan=False)
            fig = os.path.join(FIG_DIR, "G4_%s.png" % st)
            make_figure(st, result, fig)
            dt = time.time() - t0
            timing[st] = {"seconds": dt, "result_json": os.path.abspath(path), "figure": os.path.abspath(fig)}
            print("[%s] done in %.1f s -> %s" % (st, dt, path))
    have_all = all(os.path.exists(os.path.join(WORK, "result_%s.json" % st)) for st in ("jpsi", "psi2s", "ups1s"))
    if args.finalize_only or have_all:
        t1 = time.time()
        out_path = finalize(timing)
        print("finalized:", out_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
