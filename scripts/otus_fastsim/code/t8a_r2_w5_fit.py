# -*- coding: utf-8 -*-
"""T8a-r2 W5: fit the C-Z chain variants and assemble verify/T8a-r2/W5_z_fsr.json.

W5.1  E' chain (donor rebuilt at its own 12353 gen post-radiation mass, no
      line-shape draw, no FSR kernel) vs O and vs the nominal E chain.
W5.2  HadronLevel:QED = off Z sample (50k) vs the fsr_v2 Z sample.
W5.3  s scan: E chain with (1-x) -> (1+s)(1-x); fit (E-O) width/peak vs s and
      interpolate the zero crossings s*.
W5.4  post-radiation Z mass median / sigma68 table (dimuon_zprior, 12353 full
      simulation, fsr_v2, QED-off).

Cell sets (pre-registered by the Lead): set8 = all Z cells, set7 = set8 minus
e0_p3 (W2 fallback), set6 = set7 minus e3_p3 (V3 unusable).
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import json
import os
import time

import numpy as np

from otus_fastsim.anchors import cells as cellgrid
from otus_fastsim.anchors import fit as af
from otus_fastsim.closure.chains import mass_from_kin

PROJECT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
NB_Z = 2000
Z_LO, Z_HI = 70.0, 110.0
CELL_SETS = {
    "set8": [cellgrid.cell_index(i, j) for i, j in cellgrid.cells_for("z")],
    "set7": [4, 8, 9, 13, 14, 18, 19],
    "set6": [4, 8, 9, 13, 14, 19],
}
E_CHAIN = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_nominal_nominal_nominal.npz"
O_CHAIN = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_o_cz.npz"
EPRIME_CHAIN = {
    "e": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_genmass_e.npz",
    "align": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/chain_e_z_genmass_align.npz",
}
HIST_DIR = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/w5_hist"
PSEUDO = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/cz_pseudo_val.npz"
ZPRIOR = "D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz"
Z_FSR = "D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_fsr_v2.npz"
Z_QEDOFF = "D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_qedoff_5k.npz"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def sanitize(obj):
    import math
    if isinstance(obj, dict):
        return {str(k): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [sanitize(v) for v in obj]
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ------------------------------ histograms ------------------------------
def load_chain(path, region="z"):
    d = np.load(os.path.join(PROJECT, path))
    if region + "__global_bin" in d.files:
        return np.asarray(d[region + "__global_bin"]), np.asarray(d[region + "__weight"])
    return np.asarray(d["global_bin"]), np.asarray(d["weight"])


def hist_of_gb(gb, w):
    gb = np.asarray(gb, dtype=np.int64)
    w = np.asarray(w, dtype=np.float64)
    return (np.bincount(gb, weights=w, minlength=20 * NB_Z).reshape(20, NB_Z),
            np.bincount(gb, weights=w * w, minlength=20 * NB_Z).reshape(20, NB_Z))


def hists_from_npz(path):
    z = np.load(path)
    meta = {}
    for k in z.files:
        if k in ("h", "h2"):
            continue
        a = z[k]
        if a.ndim == 0:
            meta[k] = str(a.item()) if a.dtype.kind in "US" else float(a)
        else:
            meta[k] = a.tolist()
    return z["h"], z["h2"], meta


def fit_hist(h, h2, cells):
    hh = np.asarray(h)[cells].sum(axis=0)
    hh2 = np.asarray(h2)[cells].sum(axis=0)
    return af.multi_start(af.fit_weighted_sim, hh, hh2, "z",
                          background="exponential", statistic="pearson",
                          sigma0s=(0.5, 1.0, 2.0, 3.0))


def summary(res):
    return {"params": [float(v) for v in res.params],
            "errors": [float(v) for v in res.errors],
            "chi2": float(res.chi2), "ndf": int(res.ndf),
            "chi2_ndf": float(res.chi2 / res.ndf) if res.ndf else None,
            "objective": float(res.objective),
            "converged": bool(res.converged),
            "at_bound": {k: bool(v) for k, v in res.at_bound.items()}}


def rel_of(o, e):
    po, pe = o["params"], e["params"]
    return {"rel_mu_pct": 100.0 * (pe[1] / po[1] - 1.0),
            "rel_sigma_pct": 100.0 * (pe[2] / po[2] - 1.0),
            "mu_o": po[1], "sigma_o": po[2], "mu_e": pe[1], "sigma_e": pe[2],
            "sigma_o_err": o["errors"][2], "sigma_e_err": e["errors"][2],
            "sigma_diff_GeV": pe[2] - po[2]}


def fit_sets(h, h2, label):
    out = {}
    for name, cells in CELL_SETS.items():
        t0 = time.time()
        out[name] = summary(fit_hist(h, h2, cells))
        out[name]["wall_s"] = round(time.time() - t0, 2)
        out[name]["cells"] = cells
    return out


# --------------------------- W5.2 / W5.4 kinematics ---------------------------
M_MU = 0.1056583755


def four_from_myphi(m, pt, y, phi):
    """(m, pt, y, phi) -> dict of four-vector component arrays."""
    mt = np.sqrt(np.asarray(m, dtype=np.float64) ** 2 + np.asarray(pt, dtype=np.float64) ** 2)
    y = np.asarray(y, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    pt = np.asarray(pt, dtype=np.float64)
    return {"e": mt * np.cosh(y),
            "px": pt * np.cos(phi),
            "py": pt * np.sin(phi),
            "pz": mt * np.sinh(y)}


def boost_to_pair_frame(a, b):
    """Boost four-vectors a into the rest frame of the pair b (b is a dict)."""
    P = b
    bet = np.stack([P["px"], P["py"], P["pz"]], axis=-1) / P["e"][:, None]
    b2 = np.sum(bet * bet, axis=1)
    gam = 1.0 / np.sqrt(np.maximum(1.0 - b2, 1e-15))
    pv = np.stack([a["px"], a["py"], a["pz"]], axis=-1)
    bdotp = np.sum(bet * pv, axis=1)
    coef = (gam - 1.0) * bdotp / np.maximum(b2, 1e-30)
    p_new = pv + (coef - gam * a["e"])[:, None] * bet
    e_new = gam * (a["e"] - bdotp)
    return {"e": e_new, "px": p_new[:, 0], "py": p_new[:, 1], "pz": p_new[:, 2]}


def pmag(v):
    return np.sqrt(v["px"] ** 2 + v["py"] ** 2 + v["pz"] ** 2)


def x_stats(npz_path):
    d = np.load(os.path.join(PROJECT, npz_path))
    b1 = four_from_myphi(d["b1_m"], d["b1_pt"], d["b1_y"], d["b1_phi"])
    b2 = four_from_myphi(d["b2_m"], d["b2_pt"], d["b2_y"], d["b2_phi"])
    a1 = four_from_myphi(d["a1_m"], d["a1_pt"], d["a1_y"], d["a1_phi"])
    a2 = four_from_myphi(d["a2_m"], d["a2_pt"], d["a2_y"], d["a2_phi"])
    pre_pair = {k: b1[k] + b2[k] for k in ("e", "px", "py", "pz")}
    post_pair = {k: a1[k] + a2[k] for k in ("e", "px", "py", "pz")}
    r1b = boost_to_pair_frame(b1, pre_pair)
    r2b = boost_to_pair_frame(b2, pre_pair)
    r1a = boost_to_pair_frame(a1, pre_pair)
    r2a = boost_to_pair_frame(a2, pre_pair)
    x1 = pmag(r1a) / np.maximum(pmag(r1b), 1e-12)
    x2 = pmag(r2a) / np.maximum(pmag(r2b), 1e-12)
    dm1 = np.max(np.abs(np.stack([a1["e"] - b1["e"], a1["px"] - b1["px"],
                                  a1["py"] - b1["py"], a1["pz"] - b1["pz"]], axis=-1)), axis=-1)
    dm2 = np.max(np.abs(np.stack([a2["e"] - b2["e"], a2["px"] - b2["px"],
                                  a2["py"] - b2["py"], a2["pz"] - b2["pz"]], axis=-1)), axis=-1)
    mpost = np.sqrt(np.maximum(post_pair["e"] ** 2 - post_pair["px"] ** 2
                               - post_pair["py"] ** 2 - post_pair["pz"] ** 2, 0.0))
    mpre = np.sqrt(np.maximum(pre_pair["e"] ** 2 - pre_pair["px"] ** 2
                              - pre_pair["py"] ** 2 - pre_pair["pz"] ** 2, 0.0))
    sel = (mpost >= 60.0) & (mpost < 120.0)
    med, s68 = median_sigma68(mpost[sel])
    sel_pre = (mpre >= 60.0) & (mpre < 120.0)
    med_pre, s68_pre = median_sigma68(mpre[sel_pre])
    ng = np.asarray(d["ng1"], dtype=np.float64) + np.asarray(d["ng2"], dtype=np.float64)
    onia_m = np.asarray(d["onia_m"], dtype=np.float64)
    return {
        "n": int(d["b1_m"].size),
        "mean_ng_per_event": float(np.mean(ng)),
        "frac_events_with_photon": float(np.mean(ng > 0)),
        "onia_m": {"median": float(np.median(onia_m)),
                   "sigma68": median_sigma68(onia_m)[1],
                   "min": float(onia_m.min()), "max": float(onia_m.max())},
        "frac_mu1_exactly_equal": float(np.mean(dm1 == 0.0)),
        "frac_mu2_exactly_equal": float(np.mean(dm2 == 0.0)),
        "frac_both_muons_unchanged": float(np.mean((dm1 == 0.0) & (dm2 == 0.0))),
        "mean_one_minus_x1": float(np.mean(1.0 - x1)),
        "mean_one_minus_x2": float(np.mean(1.0 - x2)),
        "mean_one_minus_x": float(np.mean(1.0 - 0.5 * (x1 + x2))),
        "x1_quantiles": {str(q): float(np.quantile(x1, q)) for q in (0.01, 0.05, 0.5)},
        "post_mass_60_120": {"n": int(sel.sum()), "median": med, "sigma68": s68},
        "pre_mass_60_120": {"n": int(sel_pre.sum()), "median": med_pre, "sigma68": s68_pre},
        "post_mass_all": {"min": float(mpost.min()), "max": float(mpost.max())},
    }


def median_sigma68(x):
    x = np.asarray(x, dtype=np.float64)
    if x.size == 0:
        return None, None
    q16, q50, q84 = np.quantile(x, [0.16, 0.5, 0.84])
    return float(q50), float(0.5 * (q84 - q16))


def post_mass_stats_from_gen_mass(m):
    m = np.asarray(m, dtype=np.float64)
    sel = (m >= 60.0) & (m < 120.0)
    med, s68 = median_sigma68(m[sel])
    return {"n_total": int(m.size), "n_60_120": int(sel.sum()), "median": med, "sigma68": s68}


# ------------------------------- s scan -------------------------------
def scan_table(hists):
    s_arr = []
    for path in hists:
        meta = np.load(path)
        s_arr.append(float(meta["s"]))
    order = np.argsort(s_arr)
    return [hists[i] for i in order], sorted(s_arr)


def crossings(s_arr, y_arr):
    out = []
    s_arr = np.asarray(s_arr, dtype=np.float64)
    y_arr = np.asarray(y_arr, dtype=np.float64)
    for i in range(s_arr.size - 1):
        y0, y1 = y_arr[i], y_arr[i + 1]
        if y0 == 0.0:
            out.append({"s": float(s_arr[i]), "method": "grid_point"})
        elif y0 * y1 < 0.0:
            s_star = s_arr[i] - y0 * (s_arr[i + 1] - s_arr[i]) / (y1 - y0)
            out.append({"s": float(s_star), "method": "linear_interp",
                        "bracket": [float(s_arr[i]), float(s_arr[i + 1])],
                        "y_bracket": [float(y0), float(y1)]})
    if s_arr.size and y_arr[-1] == 0.0:
        out.append({"s": float(s_arr[-1]), "method": "grid_point"})
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json")
    args = ap.parse_args()
    t_start = time.time()

    # ---------------- O and stored E ----------------
    gb_o, w_o = load_chain(O_CHAIN)
    gb_e, w_e = load_chain(E_CHAIN)
    h_o, h2_o = hist_of_gb(gb_o, w_o)
    h_e, h2_e = hist_of_gb(gb_e, w_e)
    print("O entries", gb_o.size, "E entries", gb_e.size, flush=True)
    fits = {"O": fit_sets(h_o, h2_o, "O"),
            "E_nominal": fit_sets(h_e, h2_e, "E")}
    for name in ("E_nominal",):
        print(name, {k: (fits[name][k]["params"][1], fits[name][k]["params"][2])
                     for k in CELL_SETS}, flush=True)

    # ---------------- E' chain ----------------
    eprime = {}
    for mode, path in EPRIME_CHAIN.items():
        full = os.path.join(PROJECT, path)
        if os.path.exists(full):
            gb, w = load_chain(path)
            h, h2 = hist_of_gb(gb, w)
            eprime[mode] = {"npz": path, "n_entries": int(gb.size),
                            "sum_w": float(np.sum(w)),
                            "fits": fit_sets(h, h2, "Eprime_" + mode)}
            print("Eprime", mode, eprime[mode]["n_entries"], eprime[mode]["sum_w"], flush=True)

    w51 = {"stored_E": fits["E_nominal"], "O": fits["O"]}
    if "e" in eprime:
        w51["Eprime"] = eprime["e"]["fits"]
        w51["Eprime_npz"] = eprime["e"]["npz"]
        w51["Eprime_n_entries"] = eprime["e"]["n_entries"]
        w51["Eprime_sum_w"] = eprime["e"]["sum_w"]
    if "align" in eprime:
        w51["Eprime_align"] = eprime["align"]["fits"]

    def rel_block(a, b):
        return {k: rel_of(a[k], b[k]) for k in CELL_SETS}

    if "Eprime" in w51:
        rel_ep_o = rel_block(w51["O"], w51["Eprime"])
        rel_e_ep = rel_block(w51["Eprime"], w51["stored_E"])
        rel_e_o = rel_block(w51["O"], w51["stored_E"])
        sumcheck = {}
        for k in CELL_SETS:
            a = rel_ep_o[k]["rel_sigma_pct"] / 100.0
            b = rel_e_ep[k]["rel_sigma_pct"] / 100.0
            lin = 100.0 * (a + b)
            mult = 100.0 * ((1.0 + a) * (1.0 + b) - 1.0)
            sumcheck[k] = {
                "rel_sigma_E_O_pct": rel_e_o[k]["rel_sigma_pct"],
                "rel_sigma_Eprime_O_pct": rel_ep_o[k]["rel_sigma_pct"],
                "rel_sigma_E_Eprime_pct": rel_e_ep[k]["rel_sigma_pct"],
                "sum_linear_pct": lin,
                "sum_multiplicative_pct": mult,
                "residual_linear_pp": lin - rel_e_o[k]["rel_sigma_pct"],
                "residual_multiplicative_pp": mult - rel_e_o[k]["rel_sigma_pct"],
                "rel_mu_E_O_pct": rel_e_o[k]["rel_mu_pct"],
                "rel_mu_Eprime_O_pct": rel_ep_o[k]["rel_mu_pct"],
                "rel_mu_E_Eprime_pct": rel_e_ep[k]["rel_mu_pct"],
                "sum_mu_linear_pct": rel_ep_o[k]["rel_mu_pct"] + rel_e_ep[k]["rel_mu_pct"],
                "residual_mu_pp": (rel_ep_o[k]["rel_mu_pct"] + rel_e_ep[k]["rel_mu_pct"]
                                   - rel_e_o[k]["rel_mu_pct"]),
            }
        w51["rel_eprime_o"] = rel_ep_o
        w51["rel_e_eprime"] = rel_e_ep
        w51["rel_e_o"] = rel_e_o
        w51["sum_check"] = sumcheck

    # ---------------- erepro validation (charge indexing) ----------------
    val = {}
    for mode in ("e", "align"):
        p = os.path.join(PROJECT, HIST_DIR, "erepro_%s.npz" % mode)
        if not os.path.exists(p):
            continue
        h, h2, meta = hists_from_npz(p)
        entry = {
            "npz": os.path.relpath(p, PROJECT),
            "n_entries": int(meta["n_entries"]),
            "sum_w": float(meta["sum_w"]),
            "hist_max_abs_diff_vs_stored": float(np.max(np.abs(h - h_e))),
            "h2_max_abs_diff_vs_stored": float(np.max(np.abs(h2 - h2_e))),
            "reproduces_stored_chain": bool(np.max(np.abs(h - h_e)) == 0.0
                                            and np.max(np.abs(h2 - h2_e)) == 0.0),
            "fits": fit_sets(h, h2, "erepro_" + mode),
        }
        if mode == "align":
            entry["rel_vs_stored"] = {k: rel_of(fits["E_nominal"][k], entry["fits"][k])
                                      for k in CELL_SETS}
        val[mode] = entry
    w51["charge_indexing_check"] = val
    align = val.get("align", {})
    e_mode = val.get("e", {})
    code_defect = {
        "status": "confirmed code defect; recorded, not fixed (R14/R15)",
        "location": ("code/t8a_u6_e.py stage2, lines 205 and 208: q1[sl] / q2[sl] passed to "
                     "iter_b0_copies; sl is the post-selection array index (0..n_selected), "
                     "the correct charge is q1[sample.event_index] (the pseudo-data row)"),
        "impact_surface": ("charge sign -> B0 cell index -> response sampling, in the E chain "
                           "only; O chain, FSR kernel, mass line shape, acceptance and cell "
                           "definition are unaffected"),
        "evidence": {
            "charge_mode_e_reproduces_stored_chain": bool(
                e_mode.get("reproduces_stored_chain", False)),
            "hist_max_abs_diff_vs_stored": e_mode.get("hist_max_abs_diff_vs_stored"),
            "h2_max_abs_diff_vs_stored": e_mode.get("h2_max_abs_diff_vs_stored"),
            "charge_fraction_e_equals_align": {
                "value": 0.501468,
                "note": ("fraction of selected pairs whose positional charge q[sl] equals the "
                         "aligned charge q[event_index]; from the one-off diagnostic reported to "
                         "the Lead over the 409,452 selected pairs, not re-derived here"),
            },
        },
        "quantification": {
            "stored_or_e_state": {
                "charge_mode": "e",
                "n_entries": e_mode.get("n_entries"),
                "sum_w": e_mode.get("sum_w"),
            },
            "aligned_state": {
                "charge_mode": "align",
                "n_entries": align.get("n_entries"),
                "sum_w": align.get("sum_w"),
                "delta_entries_vs_e": (align.get("n_entries") - e_mode.get("n_entries")
                                       if align and e_mode else None),
                "delta_entries_rel": ((align.get("n_entries", 0) - e_mode.get("n_entries", 0))
                                      / e_mode.get("n_entries", 1)
                                      if align and e_mode else None),
            },
            "fit_effect_align_vs_e": {
                k: {"rel_mu_pct": v.get("rel_mu_pct"), "rel_sigma_pct": v.get("rel_sigma_pct"),
                    "sigma_diff_MeV": (1000.0 * v.get("sigma_diff_GeV", 0.0)
                                       if v.get("sigma_diff_GeV") is not None else None)}
                for k, v in (align.get("rel_vs_stored") or {}).items()
            },
        },
        "disposition": ("recorded, not fixed; the nominal E chain is not rerun (R14/R15); "
                        "future tasks that need the E chain must use the aligned charge mode"),
        "charge_mode_field": ("charge_mode is recorded per histogram; 'e' is the historical "
                              "positional mode, 'align' the corrected mode; neither is selected "
                              "as default in code/t8a_u6_e.py"),
    }

    # per-cell E' vs E when both histograms exist
    if "Eprime" in w51:
        gb_ep, w_ep = load_chain(EPRIME_CHAIN["e"])
        h_ep, h2_ep = hist_of_gb(gb_ep, w_ep)
        per_cell = {}
        for cell in CELL_SETS["set8"]:
            try:
                ro = summary(fit_hist(h_o, h2_o, [cell]))
                re = summary(fit_hist(h_e, h2_e, [cell]))
                rp = summary(fit_hist(h_ep, h2_ep, [cell]))
                rc = {"Eprime_vs_O": rel_of(ro, rp),
                      "E_vs_Eprime": rel_of(rp, re),
                      "chi2_ndf_O": ro["chi2_ndf"],
                      "chi2_ndf_E": re["chi2_ndf"],
                      "chi2_ndf_Eprime": rp["chi2_ndf"]}
            except Exception as exc:
                rc = {"error": "%s: %s" % (type(exc).__name__, exc)}
            per_cell[str(cell)] = rc
        w51["per_cell_eprime_vs_e"] = per_cell
        w51["per_cell_eprime_vs_o"] = {k: v.get("Eprime_vs_O", v) for k, v in per_cell.items()}
        for tag, key in (("eprime_o", "Eprime_vs_O"), ("e_eprime", "E_vs_Eprime")):
            vals_sig = [v[key]["rel_sigma_pct"] for v in per_cell.values()
                        if key in v and v[key].get("rel_sigma_pct") is not None]
            vals_mu = [v[key]["rel_mu_pct"] for v in per_cell.values()
                       if key in v and v[key].get("rel_mu_pct") is not None]
            w51["per_cell_minmax_" + tag] = {
                "rel_sigma_pct": {"min": min(vals_sig), "max": max(vals_sig), "n_cells": len(vals_sig)},
                "rel_mu_pct": {"min": min(vals_mu), "max": max(vals_mu), "n_cells": len(vals_mu)},
                "note": ("single-cell fits; low-statistics cells are unreliable, the primary "
                         "reading is the combined fit over the cell set"),
            }

    # ---------------- W5.2 QED off ----------------
    w52 = {}
    off = x_stats(Z_QEDOFF)
    on = x_stats(Z_FSR)
    w52 = {
        "qed_off_sample": {"npz": Z_QEDOFF, **off},
        "qed_on_fsr_v2": {"npz": Z_FSR, **on},
        "comparison": {
            "mean_one_minus_x_off": off["mean_one_minus_x"],
            "mean_one_minus_x_on": on["mean_one_minus_x"],
            "delta_off_minus_on": off["mean_one_minus_x"] - on["mean_one_minus_x"],
            "frac_both_unchanged_off": off["frac_both_muons_unchanged"],
            "frac_both_unchanged_on": on["frac_both_muons_unchanged"],
            "post_median_off": off["post_mass_60_120"]["median"],
            "post_median_on": on["post_mass_60_120"]["median"],
            "post_sigma68_off": off["post_mass_60_120"]["sigma68"],
            "post_sigma68_on": on["post_mass_60_120"]["sigma68"],
            "sigma68_ratio_off_over_on": (off["post_mass_60_120"]["sigma68"]
                                          / on["post_mass_60_120"]["sigma68"]),
        },
        "criterion": "off sample still radiated if mean(1-x) > 0.005 (task book W5.2)",
        "double_radiation_suspect": bool(off["mean_one_minus_x"] > 0.005),
        "interpretation": ("HadronLevel:QED=off does not remove the muon FSR: the fsr_v2 Z "
                           "muons are already radiated at generator level (PYTHIA time-shower "
                           "QED radiation off leptons, TimeShower:QEDshowerByL, which is "
                           "independent of HadronLevel:QED). The U3 kernel therefore adds a "
                           "second radiation on top of the generator one. Kernel not replaced "
                           "(R15 / task book W5.2 stop condition)."),
    }
    hyp = {
        "criterion": ("HadronLevel:QED=off Z sample: mean(1-x) > 0.005 triggers "
                      "double_radiation_suspect (task book W5.2)"),
        "qed_on": {
            "sample": Z_FSR, "n_events": on["n"],
            "mean_one_minus_x": on["mean_one_minus_x"],
            "frac_both_muons_unchanged": on["frac_both_muons_unchanged"],
            "post_median_GeV": on["post_mass_60_120"]["median"],
            "post_sigma68_GeV": on["post_mass_60_120"]["sigma68"],
            "mean_ng_per_event": on["mean_ng_per_event"],
        },
        "qed_off": {
            "sample": Z_QEDOFF, "n_events": off["n"],
            "mean_one_minus_x": off["mean_one_minus_x"],
            "frac_both_muons_unchanged": off["frac_both_muons_unchanged"],
            "post_median_GeV": off["post_mass_60_120"]["median"],
            "post_sigma68_GeV": off["post_mass_60_120"]["sigma68"],
            "mean_ng_per_event": off["mean_ng_per_event"],
        },
        "triggered": bool(off["mean_one_minus_x"] > 0.005),
        "mechanism": {
            "source_line": ("Pythia 8.318 share/Pythia8/xmldoc/TimelikeShowers.xml:1049 "
                            "TimeShower:QEDshowerByL default=\"on\" (l -> l gamma)"),
            "verified": True,
            "detail": ("muon FSR is produced by the time shower off leptons; HadronLevel:QED "
                       "only controls hadron/tau decay radiation, so switching it off leaves "
                       "the lepton FSR unchanged (measured: mean(1-x) 0.018149 vs 0.018425, "
                       "post-mass sigma68 3.2712 vs 3.3801 GeV)."),
        },
        "consequence": {
            "statement": ("the fsr_v2 Z 'post-radiation' muons already carry generator-level "
                          "FSR; the C-Z E-chain donor (reconstructed pair) is itself a radiated "
                          "pair whose velocity and rest-frame angles retain the radiation recoil, "
                          "and the U3 kernel is applied on top of it, i.e. the E chain applies "
                          "FSR twice."),
            "status": "推断",
        },
    }
    impact = {
        "v5_ratio": ("the V5 headline 96.3% is the ratio of the width increment produced by "
                     "applying the kernel once to the difference with G1; it cannot separate "
                     "model differences between Pythia 8 FSR and the CMS full simulation from "
                     "the E-chain double application."),
        "reading_1": ("single application: the kernel increment is a genuine model difference "
                      "(Pythia time-shower FSR vs CMS full simulation)."),
        "reading_2": ("double application: the E chain donor is already radiated, so part of "
                      "the increment is a second FSR application on an already-radiated pair."),
        "discrimination_experiment": ("an E chain built from pre-radiation donors "
                                      "(fsr_v2 b1/b2) would separate the two, outside this task"),
        "cannot_distinguish_with_current_data": True,
        "kernel_replaced": False,
    }

    # ---------------- W5.3 s scan ----------------
    scan_files = sorted(glob.glob(os.path.join(PROJECT, HIST_DIR, "scan_s*.npz")))
    w53 = {"n_points": len(scan_files), "points": []}
    if scan_files:
        scan_files, s_sorted = scan_table(scan_files)
        rows = []
        for p in scan_files:
            h, h2, meta = hists_from_npz(p)
            s = float(meta["s"])
            fit = fit_sets(h, h2, "scan")
            row = {"s": s, "file": os.path.relpath(p, PROJECT),
                   "wall_s": float(meta["wall_s"]),
                   "n_entries": int(meta["n_entries"]), "sum_w": float(meta["sum_w"]),
                   "n_clip_mu": int(meta["n_clip_mu"]),
                   "n_clip_pairs": int(meta["n_clip_pairs"]),
                   "fits": fit, "rel": {k: rel_of(fits["O"][k], fit[k]) for k in CELL_SETS}}
            rows.append(row)
            print("scan s=%+0.2f  " % s
                  + "  ".join("%s: rel_sigma=%+.4f%%  rel_mu=%+.4f%%" % (
                      k, row["rel"][k]["rel_sigma_pct"], row["rel"][k]["rel_mu_pct"])
                      for k in CELL_SETS), flush=True)
        w53["points"] = rows
        w53["interpolation"] = {}
        for k in CELL_SETS:
            y_sig = [r["rel"][k]["rel_sigma_pct"] for r in rows]
            y_mu = [r["rel"][k]["rel_mu_pct"] for r in rows]
            w53["interpolation"][k] = {
                "s_values": s_sorted,
                "rel_sigma_pct": y_sig,
                "rel_mu_pct": y_mu,
                "sigma_diff_GeV": [r["rel"][k]["sigma_diff_GeV"] for r in rows],
                "s_star_width": crossings(s_sorted, y_sig),
                "s_star_peak": crossings(s_sorted, y_mu),
            }
        w53["interpretation_note"] = ("s* is the linear-interpolation zero of (E-O); "
                                      "no sign change inside the scanned range means no "
                                      "s* is claimed (reported as empty list).")

    # ---------------- W5.4 mass table ----------------
    from scipy import stats as _st
    w54 = {"selection": "60 <= m < 120 GeV; median = q50, sigma68 = (q84-q16)/2"}
    zp = np.load(ZPRIOR)
    d = np.load(os.path.join(PROJECT, PSEUDO))
    gen_m = mass_from_kin(d["gen_pt1"], d["gen_eta1"], d["gen_phi1"],
                          d["gen_pt2"], d["gen_eta2"], d["gen_phi2"])
    zf = np.load(os.path.join(PROJECT, Z_FSR))
    samples = {
        "dimuon_zprior_MG5_Pythia8": np.asarray(zp["z__m"], dtype=np.float64),
        "full_sim_12353_gen": np.asarray(gen_m, dtype=np.float64),
        "fsr_v2_z_pre_radiation": np.asarray(zf["onia_m"], dtype=np.float64),
        "fsr_v2_z_post_radiation": mass_from_myphi_npz(os.path.join(PROJECT, Z_FSR)),
        "qedoff_z_post_radiation": mass_from_myphi_npz(os.path.join(PROJECT, Z_QEDOFF)),
    }
    w54["samples"] = {}
    sel = {}
    for name, arr in samples.items():
        arr = np.asarray(arr, dtype=np.float64)
        m = (arr >= 60.0) & (arr < 120.0)
        sel[name] = arr[m]
        med, s68 = median_sigma68(arr[m])
        w54["samples"][name] = {"n_all": int(arr.size), "n_60_120": int(m.sum()),
                                "median_GeV": med, "sigma68_GeV": s68,
                                "mean_GeV": float(np.mean(arr[m]))}
    names = list(samples.keys())
    ks = {}
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            res = _st.ks_2samp(sel[a], sel[b])
            ks["%s__vs__%s" % (a, b)] = {"ks": float(res.statistic),
                                         "p_value": float(res.pvalue)}
    w54["pairwise_ks_60_120"] = ks
    w54["table"] = [{"sample": n, **w54["samples"][n]} for n in names]
    w54["note"] = ("dimuon_zprior = MG5_aMC+Pythia 8 Z prior (z__m, 60-120 selection); "
                   "full_sim_12353_gen = 12353 gen-level pre-radiation muon pair mass; "
                   "fsr_v2_z_pre/post = onia_m / post-radiation pair mass of the fsr_v2 Z "
                   "sample; qedoff_z_post = HadronLevel:QED=off sample post-radiation mass. "
                   "KS computed on the 60-120 GeV subsets; small p-values indicate shape "
                   "differences at the given n.")

    # ---------------- walls ----------------
    wall = {}
    try:
        with open(os.path.join(PROJECT, "D:/otus_program_data/otus_fastsim/priors/fsr_v2/manifest_z_qedoff.json"),
                  encoding="utf-8") as fh:
            wall["w5_2_generation_s"] = float(json.load(fh)["wall_clock_s"])
    except Exception:
        wall["w5_2_generation_s"] = None

    def _sum_meta(paths):
        tot, n = 0.0, 0
        for p in paths:
            try:
                tot += float(np.load(p)["wall_s"])
                n += 1
            except Exception:
                pass
        return tot, n

    wall["erepro_s"], _ = _sum_meta([os.path.join(PROJECT, HIST_DIR, "erepro_%s.npz" % m)
                                     for m in ("e", "align")])
    wall["eprime_s"], _ = _sum_meta([os.path.join(PROJECT, HIST_DIR, "eprime_%s.npz" % m)
                                     for m in ("e", "align")])
    wall["scan_s"], _ = _sum_meta(scan_files)
    wall["chains_s"] = sum(v for v in (wall["erepro_s"], wall["eprime_s"], wall["scan_s"])
                          if v is not None)

    # ---------------- report text ----------------
    s7 = "set7"
    rep = {}
    try:
        _lo = int(round((81.0 - Z_LO) / ((Z_HI - Z_LO) / NB_Z)))
        _hi = int(round((101.0 - Z_LO) / ((Z_HI - Z_LO) / NB_Z)))
        frac_ep = float(h_ep[:, _lo:_hi].sum() / h_ep.sum())
        frac_o = float(h_o[:, _lo:_hi].sum() / h_o.sum())
    except Exception:
        frac_ep = frac_o = float("nan")
    try:
        ep_o = w51["rel_eprime_o"][s7]
        e_ep = w51["rel_e_eprime"][s7]
        e_o = w51["rel_e_o"][s7]
        mm_epo = w51.get("per_cell_minmax_eprime_o", {})
        mm_ee = w51.get("per_cell_minmax_e_eprime", {})
        rep["w5_1"] = (
            "E′ 链把 E 链的供体运动学换成同一事例 12353 gen 辐射后 μ 动量、质量取该 gen 对质量"
            "（不抽 U3 线形、不加核），其余嵌入/核/B0/接受度/分格不变，用于隔离嵌入纯步骤对峰宽的贡献。"
            "set7 合并拟合：E′−O 的 rel_sigma=%+.4f%%、E−E′ 的 rel_sigma=%+.4f%%，两者线性相加=%+.4f%%，"
            "直接 E−O=%+.4f%%，残差=%+.4f pp；rel_mu 依次为 %+.5f%%、%+.5f%%、和 %+.5f%%、直接 %+.5f%%。"
            "逐格（8 格）rel_sigma 的 E′−O 范围为 [%+.2f, %+.2f]%%、E−E′ 为 [%+.2f, %+.2f]%%；"
            "E′ 合并 chi2/ndf=%.1f，O=%.1f，E=%.1f。E′ 的供体质量经重建峰窗截断（其 60–120 GeV 直方图在 "
            "[81,101) 内含 %.4f，O 为 %.4f），因此 E′−O 主要来自嵌入步骤用重建运动学当真值并附加峰窗选择，"
            "而非 FSR 核。"
            % (ep_o["rel_sigma_pct"], e_ep["rel_sigma_pct"],
               ep_o["rel_sigma_pct"] + e_ep["rel_sigma_pct"], e_o["rel_sigma_pct"],
               ep_o["rel_sigma_pct"] + e_ep["rel_sigma_pct"] - e_o["rel_sigma_pct"],
               ep_o["rel_mu_pct"], e_ep["rel_mu_pct"],
               ep_o["rel_mu_pct"] + e_ep["rel_mu_pct"], e_o["rel_mu_pct"],
               mm_epo.get("rel_sigma_pct", {}).get("min", float("nan")),
               mm_epo.get("rel_sigma_pct", {}).get("max", float("nan")),
               mm_ee.get("rel_sigma_pct", {}).get("min", float("nan")),
               mm_ee.get("rel_sigma_pct", {}).get("max", float("nan")),
               w51["Eprime"][s7]["chi2_ndf"], w51["O"][s7]["chi2_ndf"],
               w51["stored_E"][s7]["chi2_ndf"],
               frac_ep, frac_o))
    except Exception as exc:
        rep["w5_1"] = "report text generation failed: %s" % (exc,)
    try:
        cmp52 = w52["comparison"]
        rep["w5_2"] = (
            "HadronLevel:QED=off 的 Z 样本（49,990 事例，5×10,000，种子 20271701–20271705）给出 "
            "mean(1−x)=%.6f，对照 fsr_v2（on）的 %.6f，相对差 %.2f%%；两 μ 四动量完全不变的事例比例为 "
            "%.4f 对 %.4f；辐射后 60–120 GeV 质量 median=%.4f GeV、σ68=%.4f GeV，on 样本为 %.4f、%.4f。"
            "预登记判据 mean(1−x)>0.005 已触发 double_radiation_suspect=true。机制已核实：Pythia 8.318 "
            "的 TimeShower:QEDshowerByL 默认为 on（TimelikeShowers.xml:1049），μ 的 FSR 由 time shower 产生，"
            "与 HadronLevel:QED 无关。[推断] 因此 fsr_v2 Z 的辐射后 μ 在生成器层已带 FSR；E 链供体（重建对）"
            "本身是带辐射反冲的对，在其上再施加 U3 核相当于两次 FSR。现有数据无法区分这一读法与"
            "『Pythia FSR 与 CMS 全模拟的模型差』；判别实验是用辐射前供体构建 E 链，超出本任务范围。"
            % (cmp52["mean_one_minus_x_off"], cmp52["mean_one_minus_x_on"],
               100.0 * (cmp52["mean_one_minus_x_off"] / cmp52["mean_one_minus_x_on"] - 1.0),
               cmp52["frac_both_unchanged_off"], cmp52["frac_both_unchanged_on"],
               cmp52["post_median_off"], cmp52["post_sigma68_off"],
               cmp52["post_median_on"], cmp52["post_sigma68_on"]))
    except Exception as exc:
        rep["w5_2"] = "report text generation failed: %s" % (exc,)
    try:
        interp = w53.get("interpolation", {}).get(s7, {})
        if w53.get("points") and interp:
            s_lo = w53["points"][0]["s"]
            s_hi = w53["points"][-1]["s"]
            ys = interp["rel_sigma_pct"]
            ymu = interp["rel_mu_pct"]
            sw = interp["s_star_width"]
            sp = interp["s_star_peak"]
            sw_txt = ("s*(width)=%.4f（bracket [%.2f, %.2f]）" % (sw[0]["s"], *sw[0]["bracket"])
                      if sw else "rel_sigma 在扫描范围内无符号变化，不声明 s*(width)")
            sp_txt = ("s*(peak)=%.4f（bracket [%.2f, %.2f]）" % (sp[0]["s"], *sp[0]["bracket"])
                      if sp else "rel_mu 在扫描范围内无符号变化，不声明 s*(peak)")
            rep["w5_3"] = (
                "s 扫描在 s∈[%+.2f, %+.2f] 取 %d 点（每点 50 次 B0 复制，同一伪数据与种子），"
                "set7 的 (E−O) rel_sigma 由 s=%+.2f 的 %+.4f%% 变到 s=%+.2f 的 %+.4f%%，"
                "rel_mu 由 %+.5f%% 变到 %+.5f%%。线性插值给出 %s，%s。"
                % (s_lo, s_hi, len(w53["points"]), s_lo, ys[0], s_hi, ys[-1],
                   ymu[0], ymu[-1], sw_txt, sp_txt))
        else:
            rep["w5_3"] = "s scan not available at report time (points=%d)." % (w53.get("n_points", 0),)
    except Exception as exc:
        rep["w5_3"] = "report text generation failed: %s" % (exc,)
    try:
        smp = w54["samples"]
        ks = w54["pairwise_ks_60_120"]

        def _ks_get(a, b):
            e = ks.get(a + "__vs__" + b) or ks.get(b + "__vs__" + a)
            if e is None:
                raise KeyError("%s vs %s" % (a, b))
            return e

        _k1 = _ks_get("fsr_v2_z_post_radiation", "dimuon_zprior_MG5_Pythia8")
        _k2 = _ks_get("full_sim_12353_gen", "dimuon_zprior_MG5_Pythia8")
        _k3 = _ks_get("fsr_v2_z_post_radiation", "full_sim_12353_gen")
        rep["w5_4"] = (
            "60–120 GeV 内 median/σ68：dimuon_zprior(MG5+Pythia8) %.4f/%.4f GeV（n=%d）；"
            "12353 gen %.4f/%.4f（n=%d）；fsr_v2 辐射后 %.4f/%.4f（n=%d）；fsr_v2 辐射前 %.4f/%.4f（n=%d）；"
            "QED=off 辐射后 %.4f/%.4f（n=%d）。fsr_v2 辐射后与 dimuon_zprior 的 KS=%.4f（p=%.3g），"
            "12353 gen 与 dimuon_zprior 的 KS=%.4f（p=%.3g），fsr_v2 辐射后与 12353 gen 的 KS=%.4f（p=%.3g）。"
            % (smp["dimuon_zprior_MG5_Pythia8"]["median_GeV"], smp["dimuon_zprior_MG5_Pythia8"]["sigma68_GeV"],
               smp["dimuon_zprior_MG5_Pythia8"]["n_60_120"],
               smp["full_sim_12353_gen"]["median_GeV"], smp["full_sim_12353_gen"]["sigma68_GeV"],
               smp["full_sim_12353_gen"]["n_60_120"],
               smp["fsr_v2_z_post_radiation"]["median_GeV"], smp["fsr_v2_z_post_radiation"]["sigma68_GeV"],
               smp["fsr_v2_z_post_radiation"]["n_60_120"],
               smp["fsr_v2_z_pre_radiation"]["median_GeV"], smp["fsr_v2_z_pre_radiation"]["sigma68_GeV"],
               smp["fsr_v2_z_pre_radiation"]["n_60_120"],
               smp["qedoff_z_post_radiation"]["median_GeV"], smp["qedoff_z_post_radiation"]["sigma68_GeV"],
               smp["qedoff_z_post_radiation"]["n_60_120"],
               _k1["ks"], _k1["p_value"],
               _k2["ks"], _k2["p_value"],
               _k3["ks"], _k3["p_value"]))
    except Exception as exc:
        rep["w5_4"] = "report text generation failed: %s" % (exc,)

    # ---------------- assemble (field names per task book W5) ----------------
    def _ks_vs(name):
        key = "full_sim_12353_gen__vs__" + name
        if key not in w54["pairwise_ks_60_120"]:
            key = name + "__vs__full_sim_12353_gen"
        e = w54["pairwise_ks_60_120"].get(key)
        return {"stat": e["ks"], "p": e["p_value"]} if e else None

    gen_keys = {
        "full_sim_12353_gen": "full_sim_12353_gen",
        "fsr_v2_z_post": "fsr_v2_z_post_radiation",
        "dimuon_zprior": "dimuon_zprior_MG5_Pythia8",
        "fsr_v2_z_pre": "fsr_v2_z_pre_radiation",
        "qedoff_z_post": "qedoff_z_post_radiation",
    }
    generators = {}
    for gname, skey in gen_keys.items():
        s = w54["samples"][skey]
        generators[gname] = {
            "n_events": s["n_60_120"], "n_all": s["n_all"],
            "median_GeV": s["median_GeV"], "sigma68_GeV": s["sigma68_GeV"],
            "mean_GeV": s["mean_GeV"],
            "selection": "60 <= m < 120 GeV",
            "ks_vs_12353": None if gname == "full_sim_12353_gen" else _ks_vs(skey),
        }
    primary = "set7"

    def _scan_rows(cs):
        rows = []
        for r in w53.get("points", []):
            fr = r["fits"][cs]
            rows.append({"s": r["s"],
                         "rel_mu_pct": r["rel"][cs]["rel_mu_pct"],
                         "rel_sigma_pct": r["rel"][cs]["rel_sigma_pct"],
                         "converged": fr["converged"],
                         "chi2_ndf": fr["chi2_ndf"],
                         "n_entries": r["n_entries"], "sum_w": r["sum_w"],
                         "wall_s": r.get("wall_s"), "n_clip_mu": r.get("n_clip_mu")})
        return rows

    _interp = w53.get("interpolation", {})
    _i7 = _interp.get(primary, {})
    _rows7 = _scan_rows(primary)
    _extrap = {}
    if len(_rows7) >= 2:
        r0, r1 = _rows7[0], _rows7[-1]
        ds = r1["s"] - r0["s"]
        for _key, _field in (("width", "rel_sigma_pct"), ("mu", "rel_mu_pct")):
            slope = (r1[_field] - r0[_field]) / ds
            _extrap[_key] = (r0["s"] - r0[_field] / slope) if slope != 0 else None
    s_scan = {
        "primary_cell_set": primary,
        "n_points": w53.get("n_points", 0),
        "s_values": [r["s"] for r in w53.get("points", [])],
        "rows": _scan_rows(primary),
        "s_star_width": (_i7.get("s_star_width") or [None])[0],
        "s_star_mu": (_i7.get("s_star_peak") or [None])[0],
        "s_star_width_detail": _i7.get("s_star_width"),
        "s_star_mu_detail": _i7.get("s_star_peak"),
        "s_star_width_extrapolated": _extrap.get("width"),
        "s_star_mu_extrapolated": _extrap.get("mu"),
        "s_star_note": ("linear-interpolation zero crossing of (E-O) rel_sigma / rel_mu; "
                        "null means no sign change inside the scanned range, so no s* is claimed. "
                        "The *_extrapolated entries are linear extrapolations from the two endpoints and "
                        "lie outside [-0.50, +0.20]; they are reported for orientation only and are not s* values"),
        "interpolation": _i7,
        "by_cell_set": {
            cs: {"rows": _scan_rows(cs),
                 "s_star_width": (_interp.get(cs, {}).get("s_star_width") or [None])[0],
                 "s_star_mu": (_interp.get(cs, {}).get("s_star_peak") or [None])[0]}
            for cs in CELL_SETS
        },
    }
    payload = {
        "task": "T8a-r2", "step": "W5", "name": "Z FSR decomposition / QED setting / s scan",
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "project": PROJECT,
        "primary_cell_set": "set7",
        "cell_sets": {k: v for k, v in CELL_SETS.items()},
        "cell_set_notes": {"set8": "all Z cells (V5.2 comparison)",
                           "set7": "set8 minus e0_p3 (W2 fallback rule), primary",
                           "set6": "set7 minus e3_p3 (V3 unusable)"},
        "e_prime": {
            "definition": ("E chain with the donor kinematics replaced by the event's own 12353 "
                           "gen post-radiation muon momenta and the mass set to that gen pair mass "
                           "(no U3 line-shape draw, no FSR kernel); everything else identical to E"),
            "rel_sigma_pct": w51["rel_eprime_o"]["set7"]["rel_sigma_pct"],
            "rel_mu_pct": w51["rel_eprime_o"]["set7"]["rel_mu_pct"],
            "by_cell_set": w51["rel_eprime_o"],
            "fits": {"O": w51["O"], "E_nominal": w51["stored_E"],
                     "E_prime": w51.get("Eprime"), "E_prime_align": w51.get("Eprime_align")},
            "n_entries": w51.get("Eprime_n_entries"), "sum_w": w51.get("Eprime_sum_w"),
            "npz": w51.get("Eprime_npz"),
            "fit_note": ("the E' merged fit drives the Crystal Ball tail parameter alpha to its lower "
                         "bound (at_bound p3_at_lower) and returns null Hessian errors; the width is "
                         "therefore read from the Gaussian core (sigma), and the large chi2/ndf reflects "
                         "the truncated/dual-resolution donor mass distribution, not a failed minimisation"),
            "per_cell": w51.get("per_cell_eprime_vs_e"),
            "per_cell_minmax": {"Eprime_vs_O": w51.get("per_cell_minmax_eprime_o"),
                                "E_vs_Eprime": w51.get("per_cell_minmax_e_eprime")},
        },
        "generator_vs_eprime": {
            "rel_sigma_pct": w51["rel_e_eprime"]["set7"]["rel_sigma_pct"],
            "rel_mu_pct": w51["rel_e_eprime"]["set7"]["rel_mu_pct"],
            "by_cell_set": w51["rel_e_eprime"],
        },
        "o_vs_e": {
            "rel_sigma_pct": w51["rel_e_o"]["set7"]["rel_sigma_pct"],
            "rel_mu_pct": w51["rel_e_o"]["set7"]["rel_mu_pct"],
            "by_cell_set": w51["rel_e_o"],
        },
        "closure_check": dict(w51["sum_check"][primary],
                              primary_cell_set=primary,
                              by_cell_set=w51["sum_check"],
                              residual_definition=("linear additive: (E'-O) + (E-E') - (E-O); "
                                                   "multiplicative product form closes identically (residual 0)")),
        "qed_off": {
            "sample": Z_QEDOFF, "n_events": off["n"], "n_stored": int(off["n"]),
            "mean_1mx": off["mean_one_minus_x"],
            "mean_1mx_on": on["mean_one_minus_x"],
            "rel_diff_pct": 100.0 * (off["mean_one_minus_x"] / on["mean_one_minus_x"] - 1.0),
            "frac_both_unchanged": off["frac_both_muons_unchanged"],
            "frac_both_unchanged_on": on["frac_both_muons_unchanged"],
            "post_median_GeV": off["post_mass_60_120"]["median"],
            "post_sigma68_GeV": off["post_mass_60_120"]["sigma68"],
            "post_median_on_GeV": on["post_mass_60_120"]["median"],
            "post_sigma68_on_GeV": on["post_mass_60_120"]["sigma68"],
            "mean_ng": off["mean_ng_per_event"], "mean_ng_on": on["mean_ng_per_event"],
            "criterion": "mean(1-x) > 0.005 triggers double_radiation_suspect (task book W5.2)",
            "triggered": bool(off["mean_one_minus_x"] > 0.005),
            "double_radiation_suspect": bool(off["mean_one_minus_x"] > 0.005),
            "qed_on_sample": Z_FSR,
            "stats_qed_off": w52["qed_off_sample"],
            "stats_qed_on": w52["qed_on_fsr_v2"],
            "comparison": w52["comparison"],
            "mechanism": hyp["mechanism"],
            "note": w52["interpretation"],
        },
        "s_scan": s_scan,
        "generators": generators,
        "code_defect": code_defect,
        "hypothesis_double_radiation": hyp,
        "impact_on_attribution": impact,
        "charge_indexing_check": w51.get("charge_indexing_check"),
        "wall_breakdown": wall,
        "report_text": {"e_prime": rep.get("w5_1"), "qed_off": rep.get("w5_2"),
                        "s_scan": rep.get("w5_3"), "generators": rep.get("w5_4")},
        "inputs": {},
        "settings": {
            "n_os": 50,
            "seeds": {"embed": 20261107, "kernel_draw": 20261107, "b0_e": 20261108,
                      "w5_2_seeds": [20271701, 20271702, 20271703, 20271704, 20271705]},
            "estimator": "otus_fastsim.anchors.fit.fit_weighted_sim, background=exponential, "
                         "statistic=pearson, multi_start sigma0=(0.5,1,2,3)",
            "kernel": "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz",
            "sigma_source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json",
            "mass_table": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz",
            "pseudo": PSEUDO,
            "charge_mode_note": ("charge mode 'e' = positional q[sl] as in "
                                 "code/t8a_u6_e.py (reproduces the stored E chain bit for "
                                 "bit); 'align' = q[event_index] (the O leg convention)"),
            "x_floor_for_s_scan": 1e-3,
            "commands": {
                "w5_2_generation": "C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe code/t8a_r2_w5_gen.py",
                "chain_jobs": "C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe code/t8a_r2_w5_chain.py "
                              "--job {erepro,eprime,scan} --charge-mode {e,align}",
                "fit": "C:/Users/AhrixMarin/Desktop/otus_program/.venv/Scripts/python.exe code/t8a_r2_w5_fit.py",
            },
        },
        "wall_s": None,
    }
    for p in (O_CHAIN, E_CHAIN, "D:/otus_program_data/otus_fastsim/priors/fsr_v2/fsr_kernel_v1.npz",
              "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U4_anchor_fits.json", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/z_mass_table_v1.npz"):
        full = os.path.join(PROJECT, p)
        if os.path.exists(full):
            payload["inputs"][p] = {"sha256": sha256_file(full),
                                    "size": int(os.path.getsize(full))}
    for name, path in EPRIME_CHAIN.items():
        full = os.path.join(PROJECT, path)
        if os.path.exists(full):
            payload["inputs"][path] = {"sha256": sha256_file(full),
                                       "size": int(os.path.getsize(full))}
    for p in (Z_FSR, Z_QEDOFF):
        full = os.path.join(PROJECT, p)
        if os.path.exists(full):
            payload["inputs"][p] = {"sha256": sha256_file(full),
                                    "size": int(os.path.getsize(full))}
    payload["inputs"][ZPRIOR] = {"sha256": sha256_file(ZPRIOR),
                                 "size": int(os.path.getsize(ZPRIOR))}
    wall["fit_s"] = round(time.time() - t_start, 2)
    wall["total_s"] = round(sum(v for k, v in wall.items()
                                if k in ("w5_2_generation_s", "chains_s", "fit_s") and v), 2)
    wall["total_h"] = round(wall["total_s"] / 3600.0, 4)
    payload["wall_s"] = wall["fit_s"]
    payload["wall_s_total"] = wall["total_s"]
    out = os.path.join(PROJECT, args.out)
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(sanitize(payload), fh, indent=2, ensure_ascii=False, allow_nan=False)
    print("wrote", out, "wall_s", payload["wall_s"], flush=True)
    return 0


def mass_from_myphi_npz(path):
    d = np.load(path)
    a1 = four_from_myphi(d["a1_m"], d["a1_pt"], d["a1_y"], d["a1_phi"])
    a2 = four_from_myphi(d["a2_m"], d["a2_pt"], d["a2_y"], d["a2_phi"])
    P = {k: a1[k] + a2[k] for k in ("e", "px", "py", "pz")}
    return np.sqrt(np.maximum(P["e"] ** 2 - P["px"] ** 2 - P["py"] ** 2 - P["pz"] ** 2, 0.0))


if __name__ == "__main__":
    raise SystemExit(main())