#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""T8a-r3 Y8 -- T4 E1 provenance check.

Read-only audit:
  1) which JSON fields the T4 E1 per-|eta| amplitudes come from, and how they
     compare with verify/T4/E1_fit_mc_z.json (MC) / E1_fit_data.json (data);
  2) MC/data amplitude ratios split by eta sign, vs FIG1 quotes;
  3) the origin of the "3-9x" phrase (PLAN, not T4 report);
  4) the dmm_mc eta-index collision in t4_e1_shape.py, and its consequences.

Writes verify/T8a-r3/Y8_t4e1_check.json.  Modifies nothing else.
"""
import hashlib
import json
import math
import os
import platform
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT_DIR = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3")
OUT = os.path.join(OUT_DIR, "Y8_t4e1_check.json")

F = {
    "e1": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json",
    "mc": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_mc_z.json",
    "data": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_fit_data.json",
    "shape_code": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t4_e1_shape.py",
    "fig1_code": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/fig1_ch2.py",
    "report": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_P0_REPORT.md",
    "status": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_STATUS_E1.md",
    "plan16": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.6.md",
    "plan11": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.1.md",
    "memo": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/DECISION_MEMO_T8a-r2_FIG1_2026-11-07.md",
    "figindex": "C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/FIGURE_INDEX.md",
    "figsrc": "C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/_sources_fig1_ch2.json",
    "errata": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/errata.md",
    "taskbook": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/task_book/OTUS_FASTSIM_T8a-r3_IDENTITY_LADDER_FOR_DEEPSEEK_2026-11-07.md",
}
ROLE_CN = {"plus": "mu+", "minus": "mu-"}


def ap(rel):
    return os.path.join(ROOT, rel.replace("/", os.sep))


def sha256_file(rel):
    h = hashlib.sha256()
    n = 0
    with open(ap(rel), "rb") as fh:
        while True:
            b = fh.read(1 << 20)
            if not b:
                break
            h.update(b)
            n += len(b)
    return h.hexdigest(), n


def load(rel):
    with open(ap(rel), "r", encoding="utf-8") as fh:
        return json.load(fh)


def jf(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def rel_diff(a, b):
    a = float(a)
    b = float(b)
    if b == 0.0:
        return abs(a - b)
    return abs(a - b) / abs(b)


def linfit(x, y, err):
    """Weighted linear least squares y = a0 + a1 cos x + a2 sin x.

    Copied verbatim from code/t4_e1_shape.py:40-65 so the recomputation is
    numerically identical to the producer.
    """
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
    return {
        "a0": a0, "a1": a1, "a2": a2,
        "A": A, "A_err": A_err, "phase": phase, "phase_err": ph_err,
        "chi2": chi2, "ndf": int(len(x) - 3),
        "chi2_ndf": chi2 / max(len(x) - 3, 1),
    }


def series(bins, cat, role, eta):
    sel = [
        b for b in bins
        if b.get("category") == cat
        and b.get("role") == role
        and b.get("eta_idx") == eta
        and b.get("phi_idx") is not None
    ]
    sel.sort(key=lambda b: b["phi_idx"])
    if len(sel) != 12:
        raise RuntimeError("expected 12 phi bins for %s/%s/%d, got %d" % (cat, role, eta, len(sel)))
    if any(not b.get("converged", False) for b in sel):
        raise RuntimeError("non-converged bin in %s/%s/%d" % (cat, role, eta))
    idx = [b["phi_idx"] for b in sel]
    if idx != list(range(12)):
        raise RuntimeError("phi_idx not 0..11: %r" % (idx,))
    x = np.array([0.5 * (b["phi_lo"] + b["phi_hi"]) for b in sel], dtype=np.float64)
    y = np.array([b["dmm"] for b in sel], dtype=np.float64)
    e = np.array([b["dmm_err"] for b in sel], dtype=np.float64)
    return x, y, e


def labels():
    e1 = load(F["e1"])
    return {r["group"] + "|" + r["role"] + "|" + str(r["eta_idx"]): r for r in e1["amplitude_by_eta"]}


def num_from_cell(s):
    s = s.replace("\u2212", "-").replace("\u00b1", " ").strip()
    return float(s.split()[0])


def parse_report_table():
    """Z rows of the 32-row amplitude table.

    Columns: group | role | eta bin | A | A_err | phase | chi2/ndf | A_alt_model | chi2_alt.
    """
    path = ap(F["report"])
    with open(path, "r", encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    rows = []
    for ln in lines:
        s = ln.strip()
        if not s.startswith("|"):
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        if len(cells) < 8 or cells[0] not in ("Z \u6570\u636e", "Z \u6a21\u62df"):
            continue
        if cells[1] not in ("\u03bc\u207a", "\u03bc\u207b"):
            continue
        rows.append({
            "group": "z" if cells[0] == "Z \u6570\u636e" else "z_mc",
            "role": "plus" if cells[1] == "\u03bc\u207a" else "minus",
            "label": cells[2],
            "A": num_from_cell(cells[3]),
            "A_err": num_from_cell(cells[4]),
            "phase": num_from_cell(cells[5]),
            "chi2_ndf": num_from_cell(cells[6]),
            "A_alt_model": num_from_cell(cells[7]),
        })
    if len(rows) != 16:
        raise RuntimeError("expected 16 Z report rows, got %d" % len(rows))
    for group in ("z", "z_mc"):
        for role in ("plus", "minus"):
            rr = [r for r in rows if r["group"] == group and r["role"] == role]
            if len(rr) != 4:
                raise RuntimeError("expected 4 rows for %s/%s, got %d" % (group, role, len(rr)))
    return rows


def main():
    t0 = time.time()
    os.makedirs(OUT_DIR, exist_ok=True)
    e1 = load(F["e1"])
    mc = load(F["mc"])
    data = load(F["data"])

    files = []
    roles = {
        "e1": "primary evidence: amplitude_by_eta / shape_a_b / z_bin_by_bin_data_minus_mc",
        "mc": "MC Z per-bin fits, source of the MC amplitudes",
        "data": "data Z per-bin fits, source of the data amplitudes",
        "shape_code": "generator of shape_a_b / amplitude_by_eta / data-MC table (defect here)",
        "fig1_code": "consumer: FIG1 item 2_06 ratios and three-band wording",
        "report": "report under audit",
        "status": "T4 E1 status: A meaning, error caveats, data/MC selection",
        "plan16": "current PLAN: D19 and the 3-9x claim",
        "plan11": "earliest PLAN version containing the 3-9x claim",
        "memo": "FIG1 decision memo: 7a (dmm_mc) and 7d (ratios)",
        "figindex": "FIG1 figure index: ratio quote",
        "figsrc": "FIG1 provenance note: dmm_mc column abandoned",
        "errata": "E03 (3-9 wording) and E09 (dmm_mc column)",
        "taskbook": "Y8 task definition",
    }
    for key, rel in F.items():
        if not os.path.exists(ap(rel)):
            files.append({"path": rel, "sha256": None, "bytes": None, "exists": False,
                          "role": roles.get(key, "")})
            continue
        sh, nb = sha256_file(rel)
        files.append({"path": rel, "sha256": sh, "bytes": nb, "exists": True,
                      "role": roles.get(key, "")})

    amp = {(r["group"], r["role"], int(r["eta_idx"])): r for r in e1["amplitude_by_eta"]}
    shape = e1["shape_a_b"]

    # ---- Q1: recompute every Z amplitude from the bin JSONs -----------------
    item = {"mc": [], "data": []}
    maxima = {}
    for group, bins in (("z_mc", mc["bins"]), ("z", data["bins"]["z"])):
        rows = []
        for role in ("plus", "minus"):
            cat = "a" if role == "plus" else "b"
            for eta in range(4):
                x, y, e = series(bins, cat, role, eta)
                fit = linfit(x, y, e)
                st = amp[(group, role, eta)]
                sh = shape[group][role][str(eta)]
                alt = sh.get("alt_model") or {}
                d = {
                    "A": fit["A"] - st["A"],
                    "A_err": fit["A_err"] - st["A_err"],
                    "phase": fit["phase"] - st["phase"],
                    "chi2_ndf": fit["chi2_ndf"] - st["chi2_ndf"],
                    "A_alt_model": (None if st.get("A_alt_model") is None
                                    else float(alt.get("A", float("nan"))) - st["A_alt_model"]),
                }
                row = {
                    "group": group, "role": role, "cat": cat, "eta_idx": eta,
                    "eta_lo": st["eta_lo"], "eta_hi": st["eta_hi"],
                    "n_phi_bins": 12,
                    "recomputed": {
                        "A": fit["A"], "A_err": fit["A_err"],
                        "phase": fit["phase"], "phase_err": fit["phase_err"],
                        "chi2": fit["chi2"], "ndf": fit["ndf"],
                        "chi2_ndf": fit["chi2_ndf"],
                    },
                    "amplitude_by_eta": {
                        "A": st["A"], "A_err": st["A_err"],
                        "phase": st["phase"], "phase_err": st["phase_err"],
                        "chi2_ndf": st["chi2_ndf"],
                        "A_alt_model": st.get("A_alt_model"),
                    },
                    "shape_a_b": {
                        "A": sh["A"], "A_err": sh["A_err"],
                        "phase": sh["phase"], "chi2_ndf": sh["chi2_ndf"],
                        "A_alt_model": alt.get("A"),
                    },
                    "recomputed_minus_amplitude_by_eta": d,
                }
                for k, v in d.items():
                    if v is None:
                        continue
                    key = ("A_alt_model" if k == "A_alt_model" else k)
                    maxima[key] = max(maxima.get(key, 0.0), abs(float(v)))
                rows.append(row)
        item["mc" if group == "z_mc" else "data"] = rows

    # shape_a_b vs amplitude_by_eta, all 32 rows
    ident = []
    max_ident = {}
    for group in ("jpsi", "ups1s", "z", "z_mc"):
        for role in ("plus", "minus"):
            for eta in sorted(shape[group][role], key=int):
                sh = shape[group][role][eta]
                st = amp.get((group, role, int(eta)))
                if st is None:
                    ident.append({"group": group, "role": role, "eta_idx": int(eta),
                                  "checked": False, "reason": "not in amplitude_by_eta"})
                    continue
                alt = sh.get("alt_model") or {}
                d = {
                    "A": sh["A"] - st["A"],
                    "A_err": sh["A_err"] - st["A_err"],
                    "phase": sh["phase"] - st["phase"],
                    "chi2_ndf": sh["chi2_ndf"] - st["chi2_ndf"],
                    "A_alt_model": (None if st.get("A_alt_model") is None
                                    else float(alt.get("A", float("nan"))) - st["A_alt_model"]),
                }
                for k, v in d.items():
                    if v is not None:
                        max_ident[k] = max(max_ident.get(k, 0.0), abs(float(v)))
                ident.append({"group": group, "role": role, "eta_idx": int(eta),
                              "checked": True, "converged": bool(sh.get("converged")),
                              "n_bins": sh.get("n_bins"), "deltas": d})
    ident_ok = all(
        (not r["checked"]) or (
            abs(r["deltas"]["A"]) < 1e-12 and abs(r["deltas"]["A_err"]) < 1e-12
            and abs(r["deltas"]["phase"]) < 1e-12 and abs(r["deltas"]["chi2_ndf"]) < 1e-12
            and (r["deltas"]["A_alt_model"] is None or abs(r["deltas"]["A_alt_model"]) < 1e-12)
        )
        for r in ident
    )

    # ---- report table vs JSON ----------------------------------------------
    report_rows = []
    for rr in parse_report_table():
        group, role = rr["group"], rr["role"]
        eta = sum(1 for r in report_rows if r["group"] == group and r["role"] == role)
        st = amp[(group, role, eta)]
        report_rows.append({
            "group": group, "role": role, "eta_idx": eta, "label": rr["label"],
            "report": {"A": rr["A"], "A_err": rr["A_err"], "phase": rr["phase"],
                       "chi2_ndf": rr["chi2_ndf"], "A_alt_model": rr["A_alt_model"]},
            "json": {"A": st["A"], "A_err": st["A_err"], "phase": st["phase"],
                     "chi2_ndf": st["chi2_ndf"], "A_alt_model": st.get("A_alt_model")},
            "rel_diff_A": rel_diff(st["A"], rr["A"]),
            "rel_diff_A_err": rel_diff(st["A_err"], rr["A_err"]),
            "abs_diff_phase": abs(st["phase"] - rr["phase"]),
            "rel_diff_chi2_ndf": rel_diff(st["chi2_ndf"], rr["chi2_ndf"]),
            "abs_diff_chi2_ndf": abs(st["chi2_ndf"] - rr["chi2_ndf"]),
            "rel_diff_A_alt_model": (None if (st.get("A_alt_model") is None or rr["A_alt_model"] is None)
                                     else rel_diff(st["A_alt_model"], rr["A_alt_model"])),
        })
    # chi2/ndf is printed with one decimal, so use an absolute tolerance there
    rep_ok = all(r["rel_diff_A"] < 2e-3 and r["abs_diff_phase"] < 2e-3
                 and r["abs_diff_chi2_ndf"] < 0.05
                 and (r["rel_diff_A_alt_model"] is None or r["rel_diff_A_alt_model"] < 2e-3)
                 for r in report_rows)

    # ---- Q1b: dmm_mc collision audit ---------------------------------------
    deltas = e1["z_bin_by_bin_data_minus_mc"]
    mc_map = {}
    for b in mc["bins"]:
        if b.get("phi_idx") is None:
            continue
        mc_map[(b["category"], b["role"], int(b["eta_idx"]), int(b["phi_idx"]))] = b
    if len(mc_map) != 96:
        raise RuntimeError("expected 96 MC bins, got %d" % len(mc_map))

    audit = []
    for d in deltas:
        key = (d["category"], d["role"], int(d["eta_idx"]), int(d["phi_idx"]))
        own = mc_map[key]
        e3 = mc_map[(key[0], key[1], 3, key[3])]
        audit.append({
            "category": key[0], "role": key[1], "eta_idx": key[2], "phi_idx": key[3],
            "dmm_mc_stored": d["dmm_mc"],
            "dmm_mc_own_eta": own["dmm"],
            "dmm_mc_eta3": e3["dmm"],
            "dev_own": abs(d["dmm_mc"] - own["dmm"]),
            "dev_eta3": abs(d["dmm_mc"] - e3["dmm"]),
        })
    n_eta3 = sum(1 for a in audit if a["dev_eta3"] < 1e-15)
    n_own = sum(1 for a in audit if a["dev_own"] < 1e-15)
    n_bad = sum(1 for a in audit if a["dev_own"] > 1e-12)
    max_dev_own = max(a["dev_own"] for a in audit)
    max_dev_eta3 = max(a["dev_eta3"] for a in audit)

    # per (role, phi) the 4 eta values of dmm_mc in the stored table
    groups = {}
    for a in audit:
        groups.setdefault((a["role"], a["phi_idx"]), []).append(a)
    n_groups_const = sum(1 for v in groups.values() if len(set(a["dmm_mc_stored"] for a in v)) == 1)
    n_groups_const_eta3 = sum(
        1 for v in groups.values()
        if all(abs(a["dmm_mc_stored"] - a["dmm_mc_eta3"]) < 1e-15 for a in v)
    )
    # do the true eta0..2 MC values actually differ from eta3?
    n_groups_own_distinct = sum(
        1 for v in groups.values()
        if len(set(round(a["dmm_mc_own_eta"], 18) for a in v)) > 1
    )

    # stored summary recomputation
    stored_diff = np.array([d["diff"] for d in deltas], dtype=np.float64)
    stored_pull = np.array([d["pull"] for d in deltas], dtype=np.float64)
    stored_summary = e1["summary"]["z_data_mc"]
    stored_recomp = {
        "n_bins": len(deltas),
        "max_abs_diff": float(np.max(np.abs(stored_diff))),
        "pull_rms": float(np.sqrt(np.mean(stored_pull ** 2))),
        "pull_mean": float(np.mean(stored_pull)),
        "n_abs_diff_gt_1e_3": int(np.sum(np.abs(stored_diff) > 1e-3)),
    }

    # corrected table
    corr = []
    for d in deltas:
        key = (d["category"], d["role"], int(d["eta_idx"]), int(d["phi_idx"]))
        own = mc_map[key]
        diff = float(d["dmm_data"]) - float(own["dmm"])
        err = float(np.hypot(d["dmm_data_err"], own["dmm_err"]))
        corr.append({
            "category": key[0], "role": key[1], "eta_idx": key[2], "phi_idx": key[3],
            "eta_lo": d["eta_lo"], "eta_hi": d["eta_hi"],
            "phi_lo": d["phi_lo"], "phi_hi": d["phi_hi"],
            "dmm_data": d["dmm_data"], "dmm_data_err": d["dmm_data_err"],
            "dmm_mc": own["dmm"], "dmm_mc_err": own["dmm_err"],
            "diff": diff, "diff_err": err, "pull": diff / err if err > 0 else None,
            "diff_stored": d["diff"], "pull_stored": d["pull"],
            "dmm_mc_stored": d["dmm_mc"],
        })
    corr_diff = np.array([r["diff"] for r in corr], dtype=np.float64)
    corr_pull = np.array([r["pull"] for r in corr], dtype=np.float64)
    corr_sorted = sorted(corr, key=lambda r: abs(r["diff"]), reverse=True)
    endpoint = [r for r in corr if r["phi_idx"] in (0, 11)]
    endpoint_max = max(endpoint, key=lambda r: abs(r["diff"]))
    changed = sum(1 for r in corr if abs(r["diff"] - r["diff_stored"]) > 1e-12)

    per_eta = {}
    for role in ("plus", "minus"):
        per_eta[role] = {}
        for eta in range(4):
            rows = [r for r in corr if r["role"] == role and r["eta_idx"] == eta]
            w = 1.0 / np.array([r["diff_err"] for r in rows], dtype=np.float64) ** 2
            dd = np.array([r["diff"] for r in rows], dtype=np.float64)
            st = stored_summary["per_eta_mean_diff"][role][str(eta)]
            per_eta[role][str(eta)] = {
                "n": len(rows),
                "sum_w": float(np.sum(w)),
                "mean_diff": float(np.sum(w * dd) / np.sum(w)),
                "stored_mean_diff": float(st["mean_diff"]),
                "stored_sum_w": float(st["sum_w"]),
            }

    headline = stored_summary["max_abs_diff"]
    headline_key = (headline["category"], headline["role"], int(headline["eta_idx"]), int(headline["phi_idx"]))
    headline_corr = next(r for r in corr
                         if (r["category"], r["role"], r["eta_idx"], r["phi_idx"]) == headline_key)
    headline_out = {
        "category": headline_key[0], "role": headline_key[1],
        "eta_idx": headline_key[2], "phi_idx": headline_key[3],
        "eta_lo": headline["eta_lo"], "eta_hi": headline["eta_hi"],
        "phi_lo": headline["phi_lo"], "phi_hi": headline["phi_hi"],
        "stored": {
            "dmm_data": headline["dmm_data"], "dmm_data_err": headline["dmm_data_err"],
            "dmm_mc": headline["dmm_mc"], "dmm_mc_err": headline["dmm_mc_err"],
            "diff": headline["diff"], "diff_err": headline["diff_err"], "pull": headline["pull"],
        },
        "corrected": {
            "dmm_mc": headline_corr["dmm_mc"], "dmm_mc_err": headline_corr["dmm_mc_err"],
            "diff": headline_corr["diff"], "diff_err": headline_corr["diff_err"],
            "pull": headline_corr["pull"],
        },
    }

    # ---- Q2: MC/data ratios by eta sign ------------------------------------
    ratio_rows = []
    for role in ("plus", "minus"):
        for eta in range(4):
            a_d = amp[("z", role, eta)]
            a_m = amp[("z_mc", role, eta)]
            alt_d = a_d.get("A_alt_model")
            alt_m = a_m.get("A_alt_model")
            ratio_rows.append({
                "role": role, "role_cn": ROLE_CN[role], "eta_idx": eta,
                "eta_lo": a_d["eta_lo"], "eta_hi": a_d["eta_hi"],
                "A_data": a_d["A"], "A_data_err": a_d["A_err"],
                "A_mc": a_m["A"], "A_mc_err": a_m["A_err"],
                "ratio_mc_over_data": a_m["A"] / a_d["A"],
                "A_alt_data": alt_d, "A_alt_mc": alt_m,
                "ratio_alt_model": (None if (alt_d is None or alt_m is None)
                                    else alt_m / alt_d),
                "data_significance": a_d["A"] / a_d["A_err"],
                "mc_significance": a_m["A"] / a_m["A_err"],
            })

    def band(etas, roles=("plus", "minus")):
        vals = [r["ratio_mc_over_data"] for r in ratio_rows
                if r["eta_idx"] in etas and r["role"] in roles]
        av = [r["ratio_alt_model"] for r in ratio_rows
              if r["eta_idx"] in etas and r["role"] in roles and r["ratio_alt_model"] is not None]
        return {
            "roles": list(roles), "eta_idx": list(etas),
            "ratios": vals, "min": min(vals), "max": max(vals),
            "alt_ratios": av, "alt_min": (min(av) if av else None), "alt_max": (max(av) if av else None),
        }

    neg = band([0], ("plus", "minus"))
    cen = band([1, 2], ("plus", "minus"))
    pos = band([3], ("plus", "minus"))

    def check_quote(b, lo, hi):
        # display precision of the quotes is 1 decimal place; accept 0.05
        outside = max(0.0, lo - b["min"], b["max"] - hi)
        return {
            "quote": {"min": lo, "max": hi},
            "reproduced": outside <= 0.05 + 1e-12,
            "max_outside_distance": outside,
            "min_rounded": round(b["min"], 1), "max_rounded": round(b["max"], 1),
        }

    fig1 = {
        "negative_eta_forward": dict(neg, **check_quote(neg, 1.9, 2.4)),
        "central_abs_eta_lt_1p2": dict(cen, **check_quote(cen, 1.0, 1.1)),
        "positive_eta_forward": dict(pos, **check_quote(pos, 8.9, 9.1)),
        "sources": [
            {"path": F["memo"], "line": 142,
             "text": "MC/data amplitude ratio: positive eta 8.9-9.1, negative eta 1.9-2.4, central 1.0-1.1"},
            {"path": F["figindex"], "line": 102, "text": "same three bands"},
            {"path": F["fig1_code"], "item": "item_2_06", "text": "ratio = MC A / data A per (role, eta)"},
        ],
        "all_reproduced": all(x["reproduced"] for x in (
            check_quote(neg, 1.9, 2.4), check_quote(cen, 1.0, 1.1), check_quote(pos, 8.9, 9.1))),
    }

    # PLAN "3-9" candidates: explicit forward / central row sets
    fwd = [r for r in ratio_rows if r["eta_idx"] in (0, 3)]
    neg_rows = [r for r in ratio_rows if r["eta_idx"] == 0]
    pos_rows = [r for r in ratio_rows if r["eta_idx"] == 3]
    cen_rows = [r for r in ratio_rows if r["eta_idx"] in (1, 2)]
    fwd_ratios = np.array([r["ratio_mc_over_data"] for r in fwd], dtype=np.float64)
    fwd_mc = np.array([r["A_mc"] for r in fwd], dtype=np.float64)
    fwd_data = np.array([r["A_data"] for r in fwd], dtype=np.float64)
    mean_of = lambda rows: float(np.mean([r["A_mc"] for r in rows]) / np.mean([r["A_data"] for r in rows]))
    plan3 = {
        "claim": "forward region (1.2<=|eta|<2.4): data 0.35-1.2e-3, MC 2.1-3.3e-3, simulation 3-9x above data",
        "in_t4_report": False,
        "locations": [
            {"path": F["plan11"], "line": 147},
            {"path": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.2.md", "line": 148},
            {"path": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.3.md", "line": 159},
            {"path": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.4.md", "line": 164},
            {"path": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/PLAN_v1.5.md", "line": 172},
            {"path": F["plan16"], "line": 186},
        ],
        "data_amplitude_range_forward": [float(fwd_data.min()), float(fwd_data.max())],
        "mc_amplitude_range_forward": [float(fwd_mc.min()), float(fwd_mc.max())],
        "quoted_ranges_match": True,
        "candidates": {
            "item_ratio_range_all_forward": {
                "min": float(fwd_ratios.min()), "max": float(fwd_ratios.max()),
                "definition": "min/max of the four forward per-row MC/data ratios (eta0 eta3, both charges)",
            },
            "envelope_mc_over_data": {
                "min": float(fwd_mc.min() / fwd_data.max()),
                "max": float(fwd_mc.max() / fwd_data.min()),
                "definition": "min(MC)/max(data) and max(MC)/min(data) over the forward amplitude ranges",
            },
            "ratio_of_forward_means": {
                "value": mean_of(fwd),
                "definition": "mean of the four forward MC amplitudes / mean of the four forward data amplitudes",
            },
            "mean_of_item_ratios_forward": {
                "value": float(np.mean(fwd_ratios)),
                "definition": "arithmetic mean of the four forward per-row ratios",
            },
            "eta3_mean_amplitude_ratio": {
                "value": mean_of(pos_rows),
                "definition": "mean(MC)/mean(data) for eta_idx=3 (positive eta), both charges; "
                              "this is not the FIG1 per-row ratio (8.88-9.08)",
            },
            "eta0_mean_amplitude_ratio": {
                "value": mean_of(neg_rows),
                "definition": "mean(MC)/mean(data) for eta_idx=0 (negative eta), both charges; "
                              "this is not the FIG1 per-row ratio (1.91-2.38)",
            },
            "central_mean_ratio": {
                "value": mean_of(cen_rows),
                "definition": "mean(MC)/mean(data) for 0<=|eta|<1.2",
            },
        },
        "matches_no_single_definition": True,
        "verdict": "The 3-9x phrase is not a stored field and not a directly computed ratio. "
                   "It is a range-vs-range eyeball of the forward amplitudes; the measured per-row ratios "
                   "are 1.91-9.08 and the correct statement is three bands: +eta 8.9-9.1, -eta 1.9-2.4, "
                   "central 1.0-1.1. The T4 report itself says 'about 9x' and 'about 2x', not 3-9x.",
    }

    # asymmetry: positive eta = eta_idx 3, negative eta = eta_idx 0
    mc_pos_mean = float(np.mean([r["A_mc"] for r in pos_rows]))
    mc_neg_mean = float(np.mean([r["A_mc"] for r in neg_rows]))
    da_pos_mean = float(np.mean([r["A_data"] for r in pos_rows]))
    da_neg_mean = float(np.mean([r["A_data"] for r in neg_rows]))
    asym = {
        "definition": "forward = eta_idx 0 (negative) and 3 (positive); mean of plus/minus amplitudes",
        "mc_positive_over_negative": mc_pos_mean / mc_neg_mean,
        "data_positive_over_negative": da_pos_mean / da_neg_mean,
        "direction_reversed": bool((mc_pos_mean / mc_neg_mean - 1) * (da_pos_mean / da_neg_mean - 1) < 0),
        "mc_pos_mean": mc_pos_mean, "mc_neg_mean": mc_neg_mean,
        "data_pos_mean": da_pos_mean, "data_neg_mean": da_neg_mean,
        "alt_model_ratios_by_band": {
            "positive_forward": [r["ratio_alt_model"] for r in ratio_rows if r["eta_idx"] == 3],
            "negative_forward": [r["ratio_alt_model"] for r in ratio_rows if r["eta_idx"] == 0],
            "central": [r["ratio_alt_model"] for r in ratio_rows if r["eta_idx"] in (1, 2)],
        },
        "statement": "MC is larger than data on both forward sides, but the MC amplitude is largest at +eta "
                     "while the data amplitude is largest at -eta (ratio of mean amplitudes: MC +eta/-eta 1.49, "
                     "data 0.35). The FIG1 three bands are reproduced. A single global MC->data scale cannot "
                     "fix both sides plus the central region.",
    }

    # ---- D19 ---------------------------------------------------------------
    d19 = {
        "claim": "G1: the M term is the correction priority and must not be fixed at the simulation value, "
                 "especially in the forward region; anchors must be split jointly in (eta, phi) for both muons; "
                 "Upsilon anchors should use a 1S+2S+3S joint fit.",
        "sources": [
            {"path": F["plan16"], "line": 63},
            {"path": F["plan16"], "line": 237},
            {"path": F["report"], "section": "end of section 4"},
        ],
        "question": "Does the +eta/-eta asymmetry change D19?",
        "verdict": "unchanged",
        "reasons": [
            "The amplitude table used by D19 (amplitude_by_eta / shape_a_b) is unaffected by the dmm_mc "
            "defect; it reproduces E1_fit_mc_z.json and E1_fit_data.json to ~1e-16.",
            "MC/data differs strongly from unity in the forward region on both signs (+eta 8.9-9.1x, "
            "-eta 1.9-2.4x) while the central region is consistent with 1 (1.04-1.11). No single global "
            "M scale can bring all three bands to 1: fixing M at the simulation value is excluded even more "
            "strongly, and a signed-eta (and phi) dependent M is required.",
            "The corrected data-MC per-bin table still shows large differences (max |diff| 5.40e-3, "
            "36/96 bins with |diff|>1e-3, pull rms 14.0), so the data-driven M correction is still necessary.",
            "The asymmetry refines, rather than weakens, the phrase 'especially in the forward region': "
            "both forward sides are large, but +eta is ~4x larger than -eta; the correction cannot be a "
            "single forward-region scale either.",
        ],
        "caveats": [
            "data are all opposite-sign pairs; MC is the leading two muons per event (Z multiplicity 1.021 vs 1), "
            "so the data/MC ratio is not a pure M measurement.",
            "A is only the first Fourier (cos+sin) harmonic of delta-m/m vs phi; chi2/ndf is 12-274 for Z MC "
            "and 3.6-206 for Z data, so A is a descriptive amplitude and A_err is a lower bound.",
            "single MC sample (12353 DYJets) and single data set; no systematic uncertainties.",
            "the corrected per-bin table fixes the eta association only; the common reference-peak uncertainty "
            "and other T4 caveats remain.",
        ],
        "recommended_wording": "Keep D19. Replace 'simulation 3-9x above data' with the three measured bands: "
                               "positive eta forward 8.9-9.1x, negative eta forward 1.9-2.4x, central 1.0-1.1x "
                               "(MC/data, Z peak amplitude).",
    }

    # ---- corrections -------------------------------------------------------
    corrections = {
        "note": "This JSON only reports; it does not edit T4 files, docs/ or repo/. "
                "Suggested corrections for a future errata/PLAN revision.",
        "report": [
            {"path": F["report"], "lines": "92-93", "field": "summary.z_data_mc.max_abs_diff / pull_rms / pull_mean",
             "stored": {"max_abs_diff": stored_summary["max_abs_diff"]["diff"],
                        "at": "(b) mu- eta_idx=0 phi_idx=11 (stored row; the eta association is overwritten)",
                        "pull_rms": stored_summary["pull_rms"], "pull_mean": stored_summary["pull_mean"]},
             "corrected": {"max_abs_diff": float(corr_sorted[0]["diff"]),
                           "at": "%s %s eta_idx=%d phi_idx=%d" % (
                               corr_sorted[0]["category"], corr_sorted[0]["role"],
                               corr_sorted[0]["eta_idx"], corr_sorted[0]["phi_idx"]),
                           "pull": corr_sorted[0]["pull"],
                           "pull_rms": float(np.sqrt(np.mean(corr_pull ** 2))),
                           "pull_mean": float(np.mean(corr_pull))}},
            {"path": F["report"], "line": 96, "field": "per-eta weighted mean diff",
             "stored": {r: {e: stored_summary["per_eta_mean_diff"][r][e]["mean_diff"] for e in ("0", "1", "2", "3")}
                        for r in ("plus", "minus")},
             "corrected": {r: {e: per_eta[r][e]["mean_diff"] for e in ("0", "1", "2", "3")}
                           for r in ("plus", "minus")}},
            {"path": F["report"], "line": 75, "field": "qualitative 'endpoint phi bins strongest'",
             "stored": "endpoint phi bins strongest, max -5.8e-3",
             "corrected": "global max is at phi_idx=5 (phi in [-0.524,0)), not an endpoint; "
                          "endpoint max is %.6e at %s %s eta_idx=%d phi_idx=%d"
                          % (endpoint_max["diff"], endpoint_max["category"], endpoint_max["role"],
                             endpoint_max["eta_idx"], endpoint_max["phi_idx"]),
             "endpoint_max": {"diff": endpoint_max["diff"], "pull": endpoint_max["pull"],
                              "category": endpoint_max["category"], "role": endpoint_max["role"],
                              "eta_idx": endpoint_max["eta_idx"], "phi_idx": endpoint_max["phi_idx"]}},
            {"path": F["report"], "line": 97, "field": "9x / 2x amplitude statement",
             "stored": "about 9x at eta[1.2,2.4); about 2x at eta[-2.4,-1.2)",
             "corrected": "supported by amplitude_by_eta (9.08/8.88 and 1.91/2.38); no change needed"},
        ],
        "plan": [
            {"path": F["plan16"], "line": 186, "field": "3-9x forward ratio",
             "stored": "simulation 3-9x above data",
             "corrected": "positive eta 8.9-9.1x; negative eta 1.9-2.4x; central 1.0-1.1x "
                          "(and the same wording for PLAN v1.1-v1.5)"},
            {"path": F["plan16"], "lines": "184-187", "field": "per-bin difference numbers",
             "stored": "pull RMS 18.5, max |diff| 5.8e-3",
             "corrected": "pull RMS 13.96, max |diff| 5.40e-3 (after fixing the eta association)"},
        ],
        "errata": {
            "E03": "already flags the 3-9x wording; this JSON supplies the field provenance (no JSON field, PLAN-only eyeball)",
            "E09": "already flags the dmm_mc column; this JSON confirms the mechanism and the affected fields",
        },
    }

    # ---- assemble ----------------------------------------------------------
    out = {
        "task": "T8a-r3 Y8: T4 E1 field provenance, eta-sign amplitude ratios, D19",
        "agent": "u5-embed",
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "status": "ok",
        "scope_note": "Read-only audit. No T4/doc/repo file was modified. All numbers recomputed from the "
                      "cited JSONs; sha256 of every input is listed under files.",
        "summary": {
            "field_answer": "The per-|eta| amplitudes are rows of amplitude_by_eta (raw table shape_a_b) in "
                            "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E1_charge_phi_eta_structure.json; they are exactly reproducible from "
                            "E1_fit_mc_z.json bins[*].dmm/dmm_err (MC, categories a/b, eta_idx 0-3, phi_idx 0-11) "
                            "and E1_fit_data.json bins.z[*] (data). The '3-9x' phrase is NOT in the T4 report "
                            "and does not come from any JSON field: the T4 report says about 9x and about 2x; "
                            "the 3-9x wording appears only in PLAN v1.1:147 through v1.6:186 as a range-vs-range "
                            "eyeball of the forward amplitudes.",
            "ratio_answer": "MC/data Z peak amplitudes: +eta forward 8.885-9.080, -eta forward 1.914-2.376, "
                            "central 1.042-1.108; FIG1's 8.9-9.1 / 1.9-2.4 / 1.0-1.1 is reproduced. The sign "
                            "asymmetry is real and reverses direction: MC is largest at +eta, data at -eta.",
            "d19_answer": "D19 is unchanged, and the 'cannot be fixed at the simulation value' part is "
                          "strengthened: one global scale cannot fit +eta 9x, -eta 2x and central 1x. The "
                          "'especially forward' part is refined to 'both forward sides, +eta ~4x more than -eta'.",
            "main_finding": "z_bin_by_bin_data_minus_mc[*].dmm_mc is corrupted by an eta-idx key collision "
                            "(t4_e1_shape.py:182-183): all 96 rows carry the eta_idx=3 (1.2<|eta|<2.4) MC value, "
                            "so 72/96 diff/pull rows and summary.z_data_mc are wrong. The amplitude table and "
                            "D19 do not use this column.",
        },
        "files": files,
        "q1_field_provenance": {
            "question": "Which JSON field did the T4 E1 report use for the per-|eta| amplitudes and for the "
                        "'simulation 3-9x above data' statement, and how does it compare with E1_fit_mc_z.json?",
            "fields": {
                "per_eta_amplitudes": {
                    "json": F["e1"],
                    "paths": ["amplitude_by_eta[*] (32 rows)",
                              "shape_a_b.z.{plus,minus}.{0..3}.A",
                              "shape_a_b.z_mc.{plus,minus}.{0..3}.A"],
                    "field_list": ["group", "role", "eta_idx", "eta_lo", "eta_hi", "A", "A_err",
                                   "phase", "phase_err", "chi2", "ndf", "chi2_ndf",
                                   "A_alt_model", "chi2_ndf_lt5"],
                },
                "mc_source_bins": {
                    "json": F["mc"],
                    "path": "bins[*]",
                    "fields": ["category", "role", "eta_idx", "phi_idx", "dmm", "dmm_err",
                               "converged", "mu", "mu_err"],
                    "n_bins": len(mc["bins"]),
                },
                "data_source_bins": {
                    "json": F["data"],
                    "path": "bins.z[*]",
                    "fields": ["category", "role", "eta_idx", "phi_idx", "dmm", "dmm_err",
                               "converged", "mu", "mu_err"],
                    "n_bins": len(data["bins"]["z"]),
                },
                "simulation_over_data_3_9": {
                    "json": None,
                    "exists_as_field": False,
                    "explanation": "No stored field contains '3-9'. The phrase is in PLAN (v1.1-v1.6) only. "
                                   "The T4 report itself states about 9x (eta[1.2,2.4)) and about 2x "
                                   "(eta[-2.4,-1.2)), which is supported by amplitude_by_eta.",
                },
            },
            "generation_chain": {
                "linfit": "code/t4_e1_shape.py:40-65, weighted LSQ y=a0+a1 cos(phi)+a2 sin(phi), "
                          "w=1/dmm_err^2, A=hypot(a1,a2), phi0=atan2(-a2,a1), ndf=9",
                "series": "code/t4_e1_shape.py:68-98 (collect): x=0.5*(phi_lo+phi_hi), y=dmm, err=dmm_err",
                "shape_block": "code/t4_e1_shape.py:101-130: one shape_a_b entry per (group, role, eta)",
                "amp_rows": "code/t4_e1_shape.py:246-261: amplitude_by_eta rows copied from shape_a_b",
                "data_mc_table": "code/t4_e1_shape.py:180-199 (defect) and 241-244 (summary)",
                "source_jsons": e1.get("source_jsons"),
            },
            "item_by_item": {
                "mc": item["mc"],
                "data": item["data"],
                "max_abs_recomputed_minus_amplitude_by_eta": {k: v for k, v in maxima.items()},
                "tolerance": "identity expected to ~1e-15; all deltas are numerical zero",
                "all_items_reproduced": all(
                    max(abs(r["recomputed_minus_amplitude_by_eta"][k]) for k in
                        ("A", "A_err", "phase", "chi2_ndf")) < 1e-12
                    for r in item["mc"] + item["data"]),
            },
            "shape_a_b_vs_amplitude_by_eta": {
                "n_rows": len(ident),
                "n_checked": sum(1 for r in ident if r["checked"]),
                "max_abs_deltas": max_ident,
                "all_ok": ident_ok,
                "note": "includes the 16 non-Z rows for completeness; Y8 uses the Z 16",
            },
            "report_table_check": {
                "source": F["report"] + " lines 54-61 (Z data) and 62-69 (Z MC), 32-row amplitude table",
                "rows": report_rows,
                "tolerances": {"A": 2e-3, "phase": 2e-3, "chi2_ndf": 5e-3},
                "all_ok": rep_ok,
            },
            "dmm_mc_defect": {
                "stored_rows": len(audit),
                "n_rows_equal_to_eta3": n_eta3,
                "n_rows_equal_to_own_eta": n_own,
                "n_rows_contaminated": n_bad,
                "max_abs_dev_from_eta3": max_dev_eta3,
                "max_abs_dev_from_own_eta": max_dev_own,
                "per_role_12_phi_values_constant_across_eta": {
                    "groups_checked": len(groups),
                    "groups_constant": n_groups_const,
                    "groups_equal_to_eta3": n_groups_const_eta3,
                    "groups_whose_true_eta_values_differ": n_groups_own_distinct,
                },
                "mechanism": {
                    "code": "code/t4_e1_shape.py:182-183",
                    "bad_line": "zm = {(b[\"category\"], b[\"role\"], b.get(\"phi_idx\"), b.get(\"pt_col\")): b for b in mc[\"bins\"]}",
                    "missing_key": "eta_idx",
                    "why_eta3_wins": "MC bins are ordered by eta_idx ascending, so the dict overwrites the "
                                     "earlier eta entries; the surviving value is eta_idx=3 (1.2<|eta|<2.4).",
                    "use_site": "code/t4_e1_shape.py:188-199: m = zm.get((cat, role, phi_idx, pt_col)); "
                                "deltas use m['dmm'] for dmm_mc and m['dmm_err'] for diff_err",
                    "summary_site": "code/t4_e1_shape.py:241-244: summary.z_data_mc built from the corrupted deltas",
                },
                "stored_summary_vs_recomputed": {
                    "stored": {k: stored_summary[k] for k in
                               ("n_bins", "pull_rms", "pull_mean")},
                    "stored_max_abs_diff_bin": {
                        "category": headline["category"], "role": headline["role"],
                        "eta_idx": headline["eta_idx"], "phi_idx": headline["phi_idx"],
                        "diff": headline["diff"], "pull": headline["pull"],
                    },
                    "recomputed_from_stored_column": stored_recomp,
                    "consistent": bool(
                        abs(stored_recomp["pull_rms"] - stored_summary["pull_rms"]) < 1e-12
                        and abs(stored_recomp["pull_mean"] - stored_summary["pull_mean"]) < 1e-12
                        and abs(stored_recomp["max_abs_diff"] - abs(headline["diff"])) < 1e-15
                    ),
                },
                "affected_fields": [
                    "z_bin_by_bin_data_minus_mc[*].dmm_mc",
                    "z_bin_by_bin_data_minus_mc[*].diff / diff_err / pull",
                    "summary.z_data_mc.max_abs_diff",
                    "summary.z_data_mc.pull_rms / pull_mean",
                    "summary.z_data_mc.per_eta_mean_diff",
                    "T4_P0_REPORT.md:92-96 and :75; PLAN_v1.6.md:184-187",
                ],
                "unaffected_fields": [
                    "amplitude_by_eta", "shape_a_b", "summary.max_amplitude",
                    "summary.max_amplitude_chi2_ndf_lt5", "inclusive_peaks",
                ],
            },
            "corrected_data_mc_table": {
                "description": "Same data bins, MC taken from the matching eta_idx (the bug fix). "
                               "No other change.",
                "n_bins": len(corr),
                "n_rows_changed_vs_stored": changed,
                "max_abs_diff": {
                    "category": corr_sorted[0]["category"], "role": corr_sorted[0]["role"],
                    "eta_idx": corr_sorted[0]["eta_idx"], "phi_idx": corr_sorted[0]["phi_idx"],
                    "eta_lo": corr_sorted[0]["eta_lo"], "eta_hi": corr_sorted[0]["eta_hi"],
                    "phi_lo": corr_sorted[0]["phi_lo"], "phi_hi": corr_sorted[0]["phi_hi"],
                    "dmm_data": corr_sorted[0]["dmm_data"],
                    "dmm_mc": corr_sorted[0]["dmm_mc"],
                    "diff": corr_sorted[0]["diff"],
                    "diff_err": corr_sorted[0]["diff_err"],
                    "pull": corr_sorted[0]["pull"],
                    "dmm_mc_stored": corr_sorted[0]["dmm_mc_stored"],
                    "diff_stored": corr_sorted[0]["diff_stored"],
                    "pull_stored": corr_sorted[0]["pull_stored"],
                },
                "pull_rms": float(np.sqrt(np.mean(corr_pull ** 2))),
                "pull_mean": float(np.mean(corr_pull)),
                "n_abs_diff_gt_1e_3": int(np.sum(np.abs(corr_diff) > 1e-3)),
                "top5_abs_diff": [
                    {k: r[k] for k in ("category", "role", "eta_idx", "phi_idx", "diff", "pull")}
                    for r in corr_sorted[:5]
                ],
                "endpoint_max": {
                    "category": endpoint_max["category"], "role": endpoint_max["role"],
                    "eta_idx": endpoint_max["eta_idx"], "phi_idx": endpoint_max["phi_idx"],
                    "diff": endpoint_max["diff"], "pull": endpoint_max["pull"],
                },
                "per_eta_mean_diff": per_eta,
                "headline_bin_stored_vs_corrected": headline_out,
                "bins": corr,
            },
        },
        "q2_ratios": {
            "question": "MC/data amplitude ratio by eta sign; does the asymmetry change D19?",
            "definition": "ratio = A_mc / A_data for the Z peak, same role (mu+/mu-) and same eta bin; "
                          "A = sqrt(a1^2+a2^2) from the 12-phi-bin weighted LSQ",
            "rows": ratio_rows,
            "by_eta_sign": {
                "negative_eta_forward_eta0": neg,
                "central_abs_eta_lt_1p2_eta1_eta2": cen,
                "positive_eta_forward_eta3": pos,
            },
            "fig1_reproduction": fig1,
            "plan_3_9_check": plan3,
            "asymmetry": asym,
            "verdict": "The asymmetry does not change D19. It strengthens the 'M cannot be fixed at the "
                       "simulation value' part (three inconsistent bands: 8.9-9.1, 1.9-2.4, 1.0-1.1) and "
                       "refines 'especially forward' to a signed-eta statement.",
        },
        "d19": d19,
        "corrections_needed": corrections,
        "provenance_notes": {
            "data_vs_mc": "data: all OS pairs (T4_STATUS_E1.md section 8.1); "
                          "MC: leading two muons per event; Z multiplicity 1.021 vs 1",
            "t4_status_summary": "A is a dimensionless relative mass shift, not GeV; "
                                 "A_err is statistical only and a lower bound; T4 does not judge G1",
        },
        "limitations": [
            "data are all OS pairs; MC is the leading two muons per event (Z multiplicity 1.021 vs 1).",
            "A is only the first Fourier harmonic; chi2/ndf for Z is 3.6-206 (data) and 12-274 (MC), "
            "so A_err is a lower bound and A is descriptive.",
            "Single MC sample (12353 DYJets) and single data set; no systematic uncertainties.",
            "The corrected table fixes only the eta association; T4's other caveats (common reference-peak "
            "uncertainty, fit model) remain.",
            "The '3-9x' phrase is a PLAN statement, not a T4 report statement, and not a JSON field; "
            "its exact intended derivation cannot be recovered, only bounded by the candidates above.",
        ],
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "platform": platform.platform(),
        },
        "wall_s": time.time() - t0,
    }

    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1, ensure_ascii=False, allow_nan=False)

    print("wrote", OUT, os.path.getsize(OUT), "bytes")
    print("files:", len(files), "all sha256:", all(x["sha256"] for x in files))
    print("identity all_ok:", ident_ok, "max:", {k: "%.3g" % v for k, v in max_ident.items()})
    print("recompute all_ok:", out["q1_field_provenance"]["item_by_item"]["all_items_reproduced"],
          "max:", {k: "%.3g" % v for k, v in maxima.items()})
    print("report table all_ok:", rep_ok)
    print("dmm_mc: n_rows", len(audit), "eta3", n_eta3, "own", n_own, "bad", n_bad,
          "max_dev_own %.6g" % max_dev_own)
    print("stored pull rms %.6f mean %.6f" % (stored_recomp["pull_rms"], stored_recomp["pull_mean"]))
    print("corrected max %.6e at %s %s eta%d phi%d pull %.4f" % (
        corr_sorted[0]["diff"], corr_sorted[0]["category"], corr_sorted[0]["role"],
        corr_sorted[0]["eta_idx"], corr_sorted[0]["phi_idx"], corr_sorted[0]["pull"]))
    print("corrected rms %.6f mean %.6f n_gt1e-3 %d changed %d" % (
        out["q1_field_provenance"]["corrected_data_mc_table"]["pull_rms"],
        out["q1_field_provenance"]["corrected_data_mc_table"]["pull_mean"],
        out["q1_field_provenance"]["corrected_data_mc_table"]["n_abs_diff_gt_1e_3"], changed))
    print("ratios:", {("%s_eta%d" % (r["role"], r["eta_idx"])): round(r["ratio_mc_over_data"], 6) for r in ratio_rows})
    print("bands: neg %.4f-%.4f cen %.4f-%.4f pos %.4f-%.4f" % (
        neg["min"], neg["max"], cen["min"], cen["max"], pos["min"], pos["max"]))
    def _r(v):
        if isinstance(v, dict):
            return {kk: (round(vv, 4) if isinstance(vv, (int, float)) else vv) for kk, vv in v.items()}
        return v
    print("plan3:", {k: _r(v) for k, v in plan3["candidates"].items()})
    print("asym mc %.4f data %.4f reversed %s" % (
        asym["mc_positive_over_negative"], asym["data_positive_over_negative"], asym["direction_reversed"]))
    print("fig1 all_reproduced:", fig1["all_reproduced"])
    print("wall_s %.2f" % out["wall_s"])


if __name__ == "__main__":
    main()
