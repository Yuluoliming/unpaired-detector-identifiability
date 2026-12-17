# -*- coding: utf-8 -*-
"""Formal data stage FGDATA1 step 3: rebuild held-out + training templates, run spectrum fits,
and assemble the 32-test G4 verdict under the complete frozen Section 9 systematic table.

Frozen specification: task_book/PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md
Design & predictions:  task_book/OTUS_PROJECT_FGDATA1_DESIGN_NOTES_2026-12-11.md

Known answer:
  KFD5: FGDATA1 central held-out fit reproduces direct N variant fit to 0.0 (and S2 posterior draws
        quadratic form check was verified < 1e-9).

usage:
  python -B fgdata1_g4.py [--smoke] [--skip-templates]
    -> S9_verdict[_smoke].json, FGDATA1_CLOSING_BLOCK[_smoke].txt
"""
import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--smoke", action="store_true")
ap.add_argument("--skip-templates", action="store_true")
ARGS = ap.parse_args()

SMOKE = ARGS.smoke
SFX = "_smoke" if SMOKE else ""
MODE = "smoke" if SMOKE else "real"

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROBES = os.path.join(ROOT, "probes")
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
GI = os.path.join(GT, "interp")
NI_DIR = os.path.join(PROBES, "2026-12-04_network_interpolation")
QBG_DIR = os.path.join(PROBES, "2026-12-09_spectrum_fit_background_shape")

sys.path.insert(0, GI)
sys.path.insert(0, NI_DIR)
import gi_fit as GF  # noqa: E402
import ni_fit as NF  # noqa: E402
HF, H = NF.HF, NF.H

CACHE = "D:/otus_program_data/probe_cache/global_track_rule_2026-12-09"
FIELDS_PATH = os.path.join(HERE, "fgdata1_fields%s.npz" % SFX)
SOLVE_JSON_PATH = os.path.join(HERE, "S2_solve%s.json" % SFX)
PY_EXE = sys.executable

FROZEN_PREREG_REL = os.path.join("task_book", "PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md")
FROZEN_PREREG_SHA256 = "c1af8b827fb56d53cec5fa8374839eadca967ccffff2e37e743ae1be8c5b7956"

LINE_G4 = 3.906
POLE, POLE_ERR, FSR = 0.165, 0.107, 0.145
PSI = "psi2S|rule, SS all"
UPS = "Ups|glob, SS all|weighted, reference N"
UPS_RULE = "Ups|glob|weighted, reference N"
NOWEIGHT = {UPS: "Ups|glob, SS all|no weight", UPS_RULE: "Ups|glob|no weight"}
SETS = {"psi2S": {"six": [2, 3, 7, 8, 12, 13], "all": [2, 3, 7, 8, 12, 13, 17, 18]},
        "Ups": {"all": [2, 3, 7, 8, 12, 13, 17, 18]}}
BARREL, OTHER = [2, 3, 7, 8], [12, 13, 17, 18]
QUANT = (("delta1e4", "err_delta1e4"), ("s", "err_s"))
LINES_HELDOUT = ("Y1S", "Y2S", "Y3S", "psi2S")
LINES_TRAIN = ("Jpsi", "Z")


def sha256_lf(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def load_json(*parts):
    with open(os.path.join(*parts), encoding="utf-8") as fh:
        return json.load(fh)


def load_model_key(line, key):
    tag = "_fgdata1_%s" % key
    z = np.load(os.path.join(CACHE, "gi_%s%s%s.npz" % (line, tag, SFX)))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}


def qbg_work(task):
    """Run both straight-line and quadratic-background fits for one cell."""
    name, c, os_, ss, fe, T, T2, poles, de, x = task
    orig_solve, orig_fit = HF.solve, HF.fit_fixed

    def solve_q(os_in, ss_in, tm, var, x_in):
        L = tm.shape[0]
        cols = np.vstack([tm, ss_in[None, :], (ss_in * x_in)[None, :], (ss_in * x_in * x_in)[None, :]])
        sw = 1.0 / np.sqrt(var)
        A = (cols * sw).T
        sc = np.sqrt((A * A).sum(axis=0))
        sc[sc == 0] = 1.0
        p = np.linalg.lstsq(A / sc, os_in * sw, rcond=None)[0] / sc
        return p, cols.T @ p

    def fit_fixed_q(os_in, ss_in, fe_in, fh_in, t2_in, poles_in, de_in, x_in, d=0.0, s=1.0, var=None):
        L = fh_in.shape[0]
        tm = np.vstack([HF.morph(fe_in, fh_in[l], poles_in[l], d, s, de_in) for l in range(L)])
        kf = lambda p: p[L] + p[L + 1] * x_in + p[L + 2] * x_in * x_in
        if var is None:
            v = np.maximum(os_in, 1.0)
            for _ in range(2):
                p, mu = solve_q(os_in, ss_in, tm, v, x_in)
                k = kf(p)
                v = np.maximum(mu, 1.0) + k * k * ss_in + (p[:L, None] ** 2 * t2_in).sum(axis=0)
            var_out = v
        else:
            var_out = var
            p, mu = solve_q(os_in, ss_in, tm, var, x_in)
        r = (os_in - mu) / np.sqrt(var_out)
        k = kf(p)
        return {"chi2": float((r * r).sum()), "p": p, "mu": mu, "var": var_out, "bkg": k * ss_in, "tm": tm}

    out = {}
    HF.solve, HF.fit_fixed = orig_solve, orig_fit
    f_l = HF.fit_fixed(os_, ss, fe, T, T2, poles, de, x)
    cl_l = HF.closure(os_, ss, fe, T, T2, poles, de, x)
    out["line"] = {"fixed_chi2": f_l["chi2"], **cl_l}

    HF.solve, HF.fit_fixed = solve_q, fit_fixed_q
    f_q = HF.fit_fixed(os_, ss, fe, T, T2, poles, de, x)
    cl_q = HF.closure(os_, ss, fe, T, T2, poles, de, x)
    out["quad"] = {"fixed_chi2": f_q["chi2"], **cl_q}

    HF.solve, HF.fit_fixed = orig_solve, orig_fit
    return name, int(c), out


def wmean(vals, errs):
    v = np.asarray(vals, dtype=np.float64)
    w = 1.0 / np.square(np.asarray(errs, dtype=np.float64))
    return float((w * v).sum() / w.sum()), float(1.0 / np.sqrt(w.sum()))


def probe_series(F, conf, q, cells, eq, stored=True):
    C = F["configurations"][conf]
    keys = F["other_keys_in_the_order_of_the_lists"]
    if len(cells) == 1:
        b = C["cells"][str(cells[0])]
        return b["central"][q], dict(zip(keys, b["draws_" + q]))
    if stored:
        for b in C["combined"].values():
            if sorted(b["cells"]) == sorted(cells):
                return b["central_" + q]["mean"], dict(zip(keys, b["draws_" + q]))
    # Central-weight fallback for subset combinations (e.g. barrel/outer)
    errs = [C["cells"][str(c)]["central"][eq] for c in cells]
    cen = wmean([C["cells"][str(c)]["central"][q] for c in cells], errs)[0]
    draws = {k: wmean([C["cells"][str(c)]["draws_" + q][i] for c in cells], errs)[0] for i, k in enumerate(keys)}
    return cen, draws


def build_templates(keys):
    t0 = time.time()
    jobs = []
    for k in keys:
        for line in LINES_HELDOUT:
            jobs.append((k, line))
    for line in LINES_TRAIN:
        jobs.append(("main_n2p0", line))
    total = len(jobs)
    for idx, (key, line) in enumerate(jobs, 1):
        tag = "_fgdata1_%s" % key
        out_npz = os.path.join(CACHE, "gi_%s%s%s.npz" % (line, tag, SFX))
        if ARGS.skip_templates and os.path.exists(out_npz):
            continue
        env = dict(os.environ)
        env["GI_LINE"] = line
        env["GI_MODE"] = MODE
        env["GI_TAG"] = tag
        env["GI_FIELDS"] = FIELDS_PATH
        env["GI_KEY"] = key
        env["PYTHONIOENCODING"] = "utf-8"
        res = subprocess.run([PY_EXE, "-B", os.path.join(GI, "gi_model.py")], env=env, capture_output=True, text=True)
        if res.returncode != 0:
            print(res.stdout[-2000:])
            print(res.stderr[-2000:])
            raise RuntimeError(f"gi_model failed for key={key} line={line}")
        if idx % 8 == 0 or idx == total:
            print(f"  templates {idx}/{total}: key={key} line={line} ({time.time() - t0:.1f} s)", flush=True)


def main():
    t0 = time.time()
    sys.stdout.reconfigure(encoding="utf-8")
    prereg_hash = sha256_lf(os.path.join(ROOT, FROZEN_PREREG_REL))
    assert prereg_hash == FROZEN_PREREG_SHA256, f"Frozen PREREG hash mismatch: {prereg_hash}"

    fz = np.load(FIELDS_PATH)
    draw_keys = sorted([k for k in fz.files if k.startswith("draw")])
    all_keys = ["main_n2p0"] + draw_keys
    solve_meta = load_json(SOLVE_JSON_PATH)
    print(f"FGDATA1 G4 | smoke={SMOKE} | active={solve_meta['active_solution']} | keys=1+{len(draw_keys)}", flush=True)

    # Step 1: Build templates on GPU via gi_model.py
    print("[1/3] Rebuilding templates via gi_model.py...", flush=True)
    build_templates(all_keys)

    # Step 2: Run held-out + training spectrum fits on CPU
    print("[2/3] Running spectrum fits (N, Nnp/N_nopass, no weight, draws, quadratic bkg)...", flush=True)
    D = dict(np.load(os.path.join(NI_DIR, "ni_data.npz")))
    Gd = dict(np.load(os.path.join(GI, "gi_data.npz")))

    CONF_DRAWS = [
        (PSI, "psi2S", False, None, (D["psi2S_os"], D["psi2S_ss_all"])),
        (UPS, "Ups", True, "N", (Gd["Ups_os_glob"], Gd["Ups_ss_all"])),
        (UPS_RULE, "Ups", True, "N", (Gd["Ups_os_glob"], Gd["Ups_ss_glob"])),
    ]
    CONF_CENTRAL_EXTRA = [
        (NOWEIGHT[UPS], "Ups", False, None, (Gd["Ups_os_glob"], Gd["Ups_ss_all"])),
        (NOWEIGHT[UPS_RULE], "Ups", False, None, (Gd["Ups_os_glob"], Gd["Ups_ss_glob"])),
        ("Jpsi|rule, SS all", "Jpsi", False, None, (D["Jpsi_os"], D["Jpsi_ss_all"])),
        ("Z|glob, SS all", "Z", False, None, (Gd["Z_os_glob"], Gd["Z_ss_all"])),
    ]

    fit_tasks = []
    qbg_tasks = []
    ups_built_central = None

    for key in all_keys:
        need_lines = list(LINES_HELDOUT) + (list(LINES_TRAIN) if key == "main_n2p0" else [])
        M = {l: load_model_key(l, key) for l in need_lines}
        for name, reg, wt, ref, (osd, ssd) in CONF_DRAWS:
            vs = ["N", "N_nopass" if reg == "psi2S" else "Nnp"] if key == "main_n2p0" else ["N"]
            B = NF.build(reg, vs, wt, ref, osd, ssd, M)
            if key == "main_n2p0" and name == UPS:
                ups_built_central = B
            for c, d in B["cells"].items():
                fit_tasks.append((f"{key}||{name}", c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
                if key == "main_n2p0":
                    qbg_tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"]["N"], d["T2"]["N"], d["poles"], B["de"], B["x"]))
        if key == "main_n2p0":
            for name, reg, wt, ref, (osd, ssd) in CONF_CENTRAL_EXTRA:
                B = NF.build(reg, ["N"], wt, ref, osd, ssd, M)
                for c, d in B["cells"].items():
                    fit_tasks.append((f"{key}||{name}", c, d["os"], d["ss"], B["fe"], d["T"], d["T2"], d["poles"], B["de"], B["x"]))
                    if name in ("Jpsi|rule, SS all", "Z|glob, SS all"):
                        qbg_tasks.append((name, c, d["os"], d["ss"], B["fe"], d["T"]["N"], d["T2"]["N"], d["poles"], B["de"], B["x"]))

    n_workers = int(os.environ.get("NI_WORKERS", "6"))
    fit_got = {}
    with ProcessPoolExecutor(n_workers) as ex:
        for tname, c, out in ex.map(NF.work, fit_tasks):
            fit_got.setdefault(tname, {})[int(c)] = out

    # Direct KFD5 reproduction check: run separate direct ["N"] build for central CONF_DRAWS
    M0 = {l: load_model_key(l, "main_n2p0") for l in LINES_HELDOUT}
    direct_tasks = []
    for name, reg, wt, ref, (osd, ssd) in CONF_DRAWS:
        B_dir = NF.build(reg, ["N"], wt, ref, osd, ssd, M0)
        for c, d in B_dir["cells"].items():
            direct_tasks.append((name, c, d["os"], d["ss"], B_dir["fe"], d["T"], d["T2"], d["poles"], B_dir["de"], B_dir["x"]))
    kfd5_diff = 0.0
    with ProcessPoolExecutor(n_workers) as ex:
        for name, c, out in ex.map(NF.work, direct_tasks):
            r_dir = out["N"][0]
            r_main = fit_got[f"main_n2p0||{name}"][int(c)]["N"][0]
            kfd5_diff = max(kfd5_diff, abs(r_dir["delta1e4"] - r_main["delta1e4"]), abs(r_dir["s"] - r_main["s"]))
    kfd5_pass = bool(kfd5_diff == 0.0 and solve_meta["tests"]["KFD5_draws"]["pass"])

    # Quadratic background fits on central FGDATA1 templates
    qbg_got = {}
    with ProcessPoolExecutor(n_workers) as ex:
        for name, c, out in ex.map(qbg_work, qbg_tasks):
            qbg_got.setdefault(name, {})[int(c)] = out

    # Extract Ups Y1S/Y2S/Y3S fitted yields & peak-window normalized residuals side-by-side
    ups_lines_beside = {}
    for li, lname in enumerate(("Y1S", "Y2S", "Y3S")):
        pole = H.POLES[lname]
        ed = ups_built_central["de"]
        xc = 0.5 * (ed[:-1] + ed[1:])
        win = np.abs(xc - pole) < 0.25
        tot_os = 0.0
        tot_mu = 0.0
        tot_sig = 0.0
        for c, cell_fit in fit_got[f"main_n2p0||{UPS}"].items():
            res_dict, curves = cell_fit["N"]
            os_c = ups_built_central["cells"][c]["os"]
            mu_c = curves["mu"]
            line_c = curves["lines"][li]
            tot_sig += float(line_c.sum())
            tot_os += float(os_c[win].sum())
            tot_mu += float(mu_c[win].sum())
        ups_lines_beside[lname] = {
            "pole_GeV": float(pole),
            "sum_fitted_signal_yield": tot_sig,
            "peak_window_data_sum": tot_os,
            "peak_window_model_sum": tot_mu,
            "peak_window_rel_diff": float((tot_os - tot_mu) / max(tot_mu, 1.0)),
        }

    # Step 3: Assemble the 32 judged tests + full frozen Section 9 systematics
    print("[3/3] Assembling formal G4 verdict...", flush=True)
    asim = load_json(GT, "gt_asimov_errors.json")["configurations"]
    var_f = load_json(GT, "gt_var_fit.json")
    jmap_f = load_json(GT, "gt_jmap_fit.json")
    cl_f = load_json(GT, "gt_cl_fit.json")
    rs_f = load_json(GT, "gt_rs_fit.json")
    post_probe_f = load_json(GT, "gt_post_fit.json")

    def central_var_cells(conf, var="N"):
        return {int(c): v[var][0] for c, v in fit_got[f"main_n2p0||{conf}"].items()}

    def draw_series(conf, q, cells, eq):
        cen_cells = central_var_cells(conf, "N")
        if len(cells) == 1:
            c = cells[0]
            vals = [fit_got[f"{k}||{conf}"][c]["N"][0][q] for k in draw_keys]
            return cen_cells[c][q], vals
        # Each posterior draw combined with its OWN fit errors (matching gt_post_fit / PREREG 8.7)
        cen = HF.combine([cen_cells[c][q] for c in cells], [cen_cells[c][eq] for c in cells])["mean"]
        vals = []
        for k in draw_keys:
            kc = {int(c): v["N"][0] for c, v in fit_got[f"{k}||{conf}"].items()}
            vals.append(HF.combine([kc[c][q] for c in cells], [kc[c][eq] for c in cells])["mean"])
        return cen, vals

    def eval_test(conf, cells, q, eq, label, judged):
        cen_cells = central_var_cells(conf, "N")
        val, stat = wmean([cen_cells[c][q] for c in cells], [cen_cells[c][eq] for c in cells])
        ups = conf.startswith("Ups")
        _, dr_vals = draw_series(conf, q, cells, eq)
        post_err = float(np.std(dr_vals, ddof=1))
        post_mean_shift = float(np.mean(dr_vals) - val)

        rows = {}
        # 1-3: gt_var_fit stored systematic shifts
        cv, dv_var = probe_series(var_f, conf, q, cells, eq)
        rows["same-sign factor of the Z group rows"] = max(abs(dv_var["kss1p5"] - cv), abs(dv_var["kss2p0"] - cv))
        rows["|dxy| < 0.05 cm"] = abs(dv_var["dxy"] - cv)
        rows["Z pass weight off (bound)"] = abs(dv_var["noweight"] - cv)
        beside = {
            "window 1.5 sigma68": float(dv_var["main_n1p5"] - cv),
            "window 2.5 sigma68": float(dv_var["main_n2p5"] - cv),
            "frozen window": float(dv_var["main_frozen"] - cv),
            "without the rule": float(dv_var["record"] - cv),
        }

        # 4, 6, 7: J/psi pass map + Z truth stored shifts
        cj, dv_jm = probe_series(jmap_f, conf, q, cells, eq)
        rows["J/psi pass map (largest of three alternatives)"] = max(abs(dv_jm[k] - cj) for k in ("jtable", "jwide", "jshare"))
        beside["J/psi pass map on / off"] = float(dv_jm["jnopass"] - cj)
        rows["Z truth: left after the width convention (6.6 MeV)"] = 0.66 * abs(dv_jm["ztruth10"] - cj)
        rows["Z truth: our generator's switches (bound 9.2 MeV)"] = 0.92 * abs(dv_jm["ztruth10"] - cj)

        # 5: Fresh quadratic background shift on FGDATA1 central templates
        qcells = qbg_got[conf]
        q_bound = [c for c in cells if qcells[c]["quad"]["at_bound"]]
        q_a = wmean([qcells[c]["line"][q] for c in cells], [qcells[c]["line"][eq] for c in cells])[0]
        q_b = wmean([qcells[c]["quad"][q] for c in cells], [qcells[c]["quad"][eq] for c in cells])[0]
        rows["background shape of the spectrum fit"] = None if q_bound else abs(q_b - q_a)

        # 8, 9: Fresh FGDATA1 resonance own pass numbers off + Upsilon pT weight off
        nop_key = "N_nopass" if conf == PSI else "Nnp"
        nop_cells = central_var_cells(conf, nop_key)
        rows["the resonance's own pass numbers off (bound)"] = abs(
            wmean([nop_cells[c][q] for c in cells], [nop_cells[c][eq] for c in cells])[0] - val
        )
        if ups:
            nw_cells = central_var_cells(NOWEIGHT[conf], "N")
            rows["Upsilon pT weight off (bound)"] = abs(
                wmean([nw_cells[c][q] for c in cells], [nw_cells[c][eq] for c in cells])[0] - val
            )

        # 10, 11: Upsilon delta radiation + pole correction
        expect = 0.0 if q == "delta1e4" else 1.0
        if ups and q == "delta1e4":
            expect = POLE
            rows["total radiation changed by 20 %"] = FSR
            rows["error of the pole correction"] = POLE_ERR

        # 12: Correlation length (0.354 / 0.177) from gt_cl_fit.json
        cc, dv_cl = probe_series(cl_f, conf, q, cells, eq)
        rows["correlation length (0.354 / 0.177)"] = max(abs(dv_cl["ell0p354"] - cc), abs(dv_cl["ell0p177"] - cc))

        # 13: J/psi spectrum weight (3 directions in quadrature) from gt_rs_fit.json
        cr, dv_rs = probe_series(rs_f, conf, q, cells, eq)
        rows["J/psi spectrum weight"] = float(np.sqrt(sum((dv_rs[k] - cr) ** 2 for k in ("swindex", "swcurv", "swnorm"))))
        beside["evg2"] = float(dv_rs["evg2"] - cr)

        missing = [k for k, v in rows.items() if v is None or not np.isfinite(v)]
        rows_clean = {k: (None if k in missing else float(v)) for k, v in rows.items()}
        sys_quad = float(np.sqrt(sum(v ** 2 for v in rows_clean.values() if v is not None)))
        tot = float(np.sqrt(stat ** 2 + post_err ** 2 + sys_quad ** 2))
        return {
            "configuration": conf,
            "cells": cells,
            "label": label,
            "quantity": "delta" if q == "delta1e4" else "s",
            "judged": judged,
            "value": float(val),
            "expectation": float(expect),
            "stat": float(stat),
            "posterior": float(post_err),
            "posterior_mean_shift_listed_not_used": float(post_mean_shift),
            "sys_quadrature": sys_quad,
            "total": tot,
            "pull_stat_only": float((val - expect) / stat),
            "pull": float((val - expect) / tot),
            "rows": rows_clean,
            "quadratic_fit_at_its_bound_in_cells": q_bound,
            "rows_without_a_number": missing,
            "beside": beside,
        }

    tests = []
    beside = []
    for conf in (PSI, UPS):
        judged = [int(c) for c in asim[conf]["judged"]]
        all_c = sorted(int(k) for k in central_var_cells(conf, "N"))
        for c in all_c:
            for q, eq in QUANT:
                (tests if c in judged else beside).append(eval_test(conf, [c], q, eq, f"cell {c}", c in judged))
        for q, eq in QUANT:
            tests.append(eval_test(conf, judged, q, eq, "combined, judged cells", True))

    for q, eq in QUANT:
        beside.append(eval_test(UPS, BARREL, q, eq, "combined, four barrel cells (2, 3, 7, 8)", False))
        beside.append(eval_test(UPS, OTHER, q, eq, "combined, four cells with a muon at |eta| >= 1.2", False))
        beside.append(eval_test(UPS_RULE, [18], q, eq, "cell 18, rule on both signs", False))
        beside.append(eval_test(UPS_RULE, [int(c) for c in asim[UPS_RULE]["judged"]], q, eq, "combined, rule on both signs", False))

    # Training resonance closure benchmarks (side-by-side)
    train_closure = {}
    for tconf in ("Jpsi|rule, SS all", "Z|glob, SS all"):
        tc = central_var_cells(tconf, "N")
        cs_list = sorted(tc.keys())
        cd_m, cd_e = wmean([tc[c]["delta1e4"] for c in cs_list], [tc[c]["err_delta1e4"] for c in cs_list])
        cs_m, cs_e = wmean([tc[c]["s"] for c in cs_list], [tc[c]["err_s"] for c in cs_list])
        train_closure[tconf] = {"delta1e4": {"mean": cd_m, "err": cd_e}, "s": {"mean": cs_m, "err": cs_e}}

    # Check posterior s.d. vs 12-draw probe (PFD6)
    pfd6_ratios = {}
    for t in tests:
        if t["label"] == "combined, judged cells":
            q = "delta1e4" if t["quantity"] == "delta" else "s"
            probe_sd = float(np.std(list(probe_series(post_probe_f, t["configuration"], q, t["cells"], "err_" + q)[1].values()), ddof=1))
            key = f"{t['configuration'].split('|')[0]}_{t['quantity']}"
            pfd6_ratios[key] = {"fgdata1_post": t["posterior"], "probe12_post": probe_sd, "rel_diff": float(t["posterior"] / probe_sd - 1.0)}

    above = [t for t in tests if abs(t["pull"]) > LINE_G4]
    top_test = max(tests, key=lambda t: abs(t["pull"]))
    g4_passed = bool(len(above) == 0 and kfd5_pass)

    verdict = {
        "label": "formal data stage FGDATA1 step 3: formal G4 verdict under frozen PREREG_v1",
        "smoke": SMOKE,
        "prereg_sha256": prereg_hash,
        "active_solution": solve_meta["active_solution"],
        "alarm_and_charge": solve_meta["alarm_and_charge"],
        "line": LINE_G4,
        "g4_passed": g4_passed,
        "summary": {
            "n_judged_tests": len(tests),
            "n_above_line": len(above),
            "above_line": [[t["configuration"], t["label"], t["quantity"], t["pull"]] for t in above],
            "largest_pull": float(top_test["pull"]),
            "largest_abs_pull": float(abs(top_test["pull"])),
            "largest_pull_test": f"{top_test['configuration']} | {top_test['label']} | {top_test['quantity']}",
            "largest_stat_only_pull": float(max(abs(t["pull_stat_only"]) for t in tests)),
            "combined": {
                f"{t['configuration'].split('|')[0]} {t['quantity']}": {
                    "value": t["value"], "expectation": t["expectation"],
                    "stat": t["stat"], "posterior": t["posterior"], "total": t["total"],
                    "pull_stat_only": t["pull_stat_only"], "pull": t["pull"],
                }
                for t in tests if t["label"] == "combined, judged cells"
            },
        },
        "tests": tests,
        "beside": beside,
        "upsilon_lines_side_by_side": ups_lines_beside,
        "closure_of_training_resonances": train_closure,
        "pfd6_posterior_sd_comparison": pfd6_ratios,
        "known_answers": {"KFD5": {"max_direct_N_diff": kfd5_diff, "draws_quad_ok": solve_meta["tests"]["KFD5_draws"]["pass"], "pass": kfd5_pass}},
        "wall_s": time.time() - t0,
    }

    out_json = os.path.join(HERE, "S9_verdict%s.json" % SFX)
    with open(out_json, "w", encoding="utf-8") as fh:
        json.dump(verdict, fh, indent=1)

    lines = [
        f"FGDATA1 CLOSING BLOCK | smoke={SMOKE} | active={solve_meta['active_solution']}",
        f"Charge alarm: X_data={solve_meta['alarm_and_charge']['X_data']:.4f} vs V2_line={solve_meta['alarm_and_charge']['alarm_line_V2']:.4f} (triggered={solve_meta['alarm_and_charge']['alarm_triggered']})",
    ]
    if not solve_meta["alarm_and_charge"]["alarm_triggered"]:
        ac = solve_meta["alarm_and_charge"]
        lines.append(f"common_d = {ac['common_d']:+.6e} +- {ac['common_d_stat']:.2e} (stat) +- {ac['common_d_eff_sys_ceiling']:.2e} (eff sys ceiling) [tot {ac['common_d_total_err']:.2e}]")
    lines.append(f"G4 verdict: g4_passed={g4_passed} ({len(above)}/{len(tests)} above {LINE_G4}); max |pull|={verdict['summary']['largest_abs_pull']:.3f} ({verdict['summary']['largest_pull_test']})")
    for k, v in verdict["summary"]["combined"].items():
        lines.append(f"  {k:<14s}: val={v['value']:+.4f} exp={v['expectation']:+.3f} stat={v['stat']:.4f} post={v['posterior']:.4f} tot={v['total']:.4f} | pull={v['pull']:+.3f} (stat {v['pull_stat_only']:+.2f})")
    lines.append(f"KFD5 pass={kfd5_pass} (diff={kfd5_diff:.2e}) | wall_s={verdict['wall_s']:.1f}s")
    block_text = "\n".join(lines) + "\n"
    with open(os.path.join(HERE, "FGDATA1_CLOSING_BLOCK%s.txt" % SFX), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(block_text)
    print(block_text, flush=True)
    assert kfd5_pass, "KFD5 failed!"


if __name__ == "__main__":
    main()
