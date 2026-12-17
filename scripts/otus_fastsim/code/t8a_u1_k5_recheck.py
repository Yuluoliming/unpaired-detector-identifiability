# -*- coding: utf-8 -*-
"""T8a U1: recheck of the T4c K5-2 peak pulls under two candidate explanations.

REPORT ONLY.  Nothing here changes a rule, a prior, a fit or a bias setting.

Background (task book T8a section 2 U1): the T4c K5-2 comparison of the weighted
biased priors (work/priors/biased_v1) against the unbiased T4b priors produced
22 |pull| >= 3 entries in J/psi and psi(2S).  Two candidate explanations are
tested here, without generating a single new event:

  change 1 (population): apply the same K4 storage selection that was applied
      when biased_v1 was generated (code/t4c_onia_bias_gen.cc lines 127-129:
      both final muons pT > 2.5 GeV and |eta| < 2.5) to the unbiased reference
      side, then redo the per-cell comparison.  The cut is applied to the
      GENERATOR-LEVEL muons of the reference prior (pt1, eta1, pt2, eta2 columns
      of the npz), exactly as the generator applied it, before smearing; the
      smeared cache arrays are row-aligned with the priors, so masking rows is
      identical to masking the priors before smearing.  On the biased side the
      same mask is evaluated as a check: 0 rows are removed (the stored products
      are already cut).

  change 2 (error): the biased-side fit error is inflated to effective
      statistics N_eff = (sum w)^2 / sum w^2 instead of the weighted row count
      sum w:  err_b -> err_b * sqrt(sum_w2 / sum_w) over the fit window, which is
      sqrt(sum w / N_eff).  Cross-checked against an event-level weighted
      bootstrap of the biased side (200 resamples, Poisson(1) multipliers per
      event, seed 20261107), which reproduces the standard sqrt(sum w^2)
      variance of a weighted histogram.

Reported: |pull| >= 3 counts for change 1 only, change 2 only, and both, with
the expected count 0.27% x n_tests; plus the baseline reproduction of the T4c
K5 JSON (22 entries) as a self-check.

Read-only: the T4c cache (work/t4c_k56_work/cache), the priors and the T4c K5
JSON are only read.  The only file written is verify/T8a/U1_k5_recheck.json
(or a --out path under work/u1_tmp/ for test runs).

usage:  py -3.10 code/t8a_u1_k5_recheck.py [--reps 200] [--states jpsi,psi2s]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (HERE, ROOT):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t4c_k6_common as K      # noqa: E402  (T4c shared helpers, read-only import)
import t4c_k6_run as R         # noqa: E402  (T4c cell preparation, read-only import)
import t4b_g4_common as C      # noqa: E402  (fit cores / grid)

STATE_ORDER = ("jpsi", "psi2s", "ups1s")
MODELS = K.ROLES
SIDES = K.SIDES
CELLS = list(R.CELLS)
CELL_BY_LABEL = {R._cell_label(ie, ip): (ie, ip) for ie, ip in CELLS}
PULL_LIMIT = 3.0
REPRO_TOL = 1e-4
P_TWO_SIDED_3SIGMA = 0.0026997960632602113     # 0.27 % (2 * (1 - Phi(3)))
SEED_BOOT = 20261107
N_BOOT = 200
CACHE_DIR = os.path.join(K.WORK, "cache")
K5_JSON = K.K5_JSON
OUT_JSON = os.path.join(ROOT, "verify", "T8a", "U1_k5_recheck.json")
STORE_PT = 2.5
STORE_ETA = 2.5

REF_MASK_MODES = {
    "none": "no reference-side storage cut (T4c K5-2 convention)",
    "all": ("K4 storage cut (both final muons pT>2.5, |eta|<2.5) applied to every "
            "unbiased reference (no-FSR zprior reference and fsr_v1 FSR reference)"),
    "fsr_only": ("K4 storage cut applied only to the fsr_v1 (FSR) reference; the "
                 "no-FSR zprior reference is left uncut (literal reading of 'fsr_v1 side')"),
}
ERR_MODES = {
    "fit": "biased-side error = fit covariance error (T4c K5-2 convention)",
    "neff": ("biased-side error = fit error * sqrt(sum_w2/sum_w) over the fit window "
             "(effective statistics N_eff=(sum w)^2/sum w^2 instead of sum w)"),
    "neff_rows": ("biased-side error = fit error * sqrt(n_rows_in_window / n_eff), "
                  "i.e. N_eff=(sum w)^2/sum w^2 replaces the number of rows as the "
                  "statistical size of the sample (literal reading of task_book U1-2)"),
    "bootstrap": ("biased-side error = std of 200 event-level weighted bootstrap "
                  "refits (Poisson(1) multipliers, seed 20261107)"),
}

VARIANTS = [
    ("baseline", "none", "fit",
     "T4c K5-2 convention (must reproduce verify/T4c/K5_crosscheck.json)"),
    ("filter_all", "all", "fit", "change 1 only (all unbiased references cut)"),
    ("filter_fsr", "fsr_only", "fit", "change 1 only (fsr_v1 reference cut only)"),
    ("neff", "none", "neff", "change 2 only (N_eff replaces sum_w in the error)"),
    ("neff_rows", "none", "neff_rows", "change 2 only (N_eff replaces the row count)"),
    ("both_all", "all", "neff", "change 1 + change 2 (all references cut, N_eff/sum_w)"),
    ("both_rows", "all", "neff_rows",
     "change 1 + change 2 (all references cut, N_eff/rows)"),
    ("both_fsr", "fsr_only", "neff", "change 1 + change 2 (fsr_v1 reference cut only)"),
    ("bootstrap", "none", "bootstrap", "change 2 only, bootstrap error"),
    ("filter_all_bootstrap", "all", "bootstrap", "change 1 + change 2, bootstrap error"),
]


def log(msg):
    print(str(msg), flush=True)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def json_safe(obj):
    return C.json_clean(obj)


def write_json(path, obj):
    d = os.path.dirname(os.path.abspath(path))
    os.makedirs(d, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(json_safe(obj), f, indent=2, allow_nan=False)
    return path


# --------------------------------------------------------------------------- #
# inputs: cached smeared arrays (read-only) + generator-level prior columns
# --------------------------------------------------------------------------- #
def load_cached(state, kind, side):
    tag = "%s_%s_%s" % (kind, state, side)
    npz = os.path.join(CACHE_DIR, tag + ".npz")
    meta_p = os.path.join(CACHE_DIR, tag + ".json")
    if not (os.path.isfile(npz) and os.path.isfile(meta_p)):
        raise FileNotFoundError("T4c cache missing for %s" % tag)
    with np.load(npz) as z:
        sd = {k: np.asarray(z[k]) for k in z.files}
    meta = K.read_json(meta_p)
    return sd, meta


def prior_gen_columns(state, kind, side):
    """Generator-level muon columns of the prior files + the K4 storage mask."""
    paths = R.side_paths(state, kind, side)
    p = K.load_priors(paths, state, with_weight=(kind == "biased"),
                      need_weight=(kind == "biased"))
    mask = ((p["pt1"] > STORE_PT) & (np.abs(p["eta1"]) < STORE_ETA) &
            (p["pt2"] > STORE_PT) & (np.abs(p["eta2"]) < STORE_ETA))
    w = p.get("weight")
    info = {
        "paths": [os.path.relpath(x, ROOT).replace(os.sep, "/") for x in paths],
        "sha256": [sha256(x) for x in paths],
        "n_rows": int(p["n"]),
        "n_storage_pass": int(np.count_nonzero(mask)),
        "frac_storage_pass": float(np.mean(mask)) if p["n"] else None,
        "n_storage_removed": int(np.count_nonzero(~mask)),
        "weight_summary": K.weight_summary(w) if w is not None else None,
    }
    return mask, info


def verify_cache_meta(meta, state, kind, side):
    """The T4c cache key must correspond to the current T4c code and inputs."""
    code_now = {"common_sha256": sha256(os.path.join(HERE, "t4c_k6_common.py")),
                "run_sha256": sha256(os.path.join(HERE, "t4c_k6_run.py"))}
    key = meta.get("key") or {}
    return {
        "tag": meta.get("tag"), "n": meta.get("n"), "seed": meta.get("seed"),
        "code_key_matches_current": bool(key.get("code") == code_now),
        "code_key_cached": key.get("code"), "code_key_current": code_now,
        "inputs_sha256_cached": [x.get("sha256") for x in (meta.get("inputs") or [])],
        "input_paths_cached": [x.get("path") for x in (meta.get("inputs") or [])],
    }


# --------------------------------------------------------------------------- #
# per-cell histograms (same convention as R.cell_blocks_side, optional row mask)
# --------------------------------------------------------------------------- #
def cell_blocks(sd, spec, mask=None):
    out = {}
    for c, idx in enumerate(R.cell_index_map(sd)):
        ie, ip = CELLS[c]
        if mask is not None:
            idx = idx[mask[idx]]
        h, sw2 = K.hist_w(sd["m_reco"][idx], sd["w"][idx], spec)
        ws = K.window_stats(h, sw2, spec)
        # unweighted rows inside the same fit window (same bin-centre selection)
        centers = C.bin_centers(spec)
        lo, hi = spec["fit"]
        win = (centers >= lo) & (centers <= hi)
        h_n, _ = np.histogram(sd["m_reco"][idx], bins=np.asarray(spec["m_edges"]))
        out[(ie, ip)] = {
            "h": h, "ws": ws, "n": int(idx.size),
            "n_window": int(h_n[win].sum()),
            "sum_w_total": float(sd["w"][idx].sum()) if idx.size else 0.0,
            "m_ref": R._mass_ref_w(sd, idx, spec),
        }
    return out


def neff_scale(ws):
    """sqrt(sum_w2 / sum_w) = sqrt(sum_w / n_eff); 1.0 for weight-1 samples."""
    sw = float(ws.get("sum_w", 0.0))
    sw2 = float(ws.get("sum_w2", 0.0))
    if not (np.isfinite(sw) and np.isfinite(sw2)) or sw <= 0.0 or sw2 <= 0.0:
        return None
    return float(math.sqrt(sw2 / sw))


def rows_scale(blk):
    """sqrt(n_rows_in_window / n_eff): N_eff replaces the row count in the error."""
    ws = blk.get("ws") or {}
    n_win = float(blk.get("n_window") or 0.0)
    neff = ws.get("n_eff")
    if not (np.isfinite(n_win) and neff) or n_win <= 0.0 or neff <= 0.0:
        return None
    return float(math.sqrt(n_win / float(neff)))


def fit_block(blk, spec, model, tag):
    return K.fit_w(blk["h"], spec, model, tag, blk["ws"], m_ref=blk["m_ref"])


# --------------------------------------------------------------------------- #
# biased-side weighted bootstrap (event-level, Poisson(1) multipliers)
# --------------------------------------------------------------------------- #
def bootstrap_errors(sd, idx, spec, reps, seed_seq):
    """std of mu/sigma over 'reps' weighted bootstrap refits of one cell."""
    return bootstrap_errors_arrays(sd["m_reco"][idx], sd["w"][idx], spec, reps, seed_seq)


def bootstrap_errors_arrays(v, w, spec, reps, seed_seq):
    """std of mu/sigma over 'reps' weighted bootstrap refits of one cell."""
    rng = np.random.default_rng(seed_seq)
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    n = int(v.size)
    acc = {m: {"mu": [], "sigma": [], "n_invalid": 0, "n_degenerate": 0}
           for m in MODELS}
    if n == 0:
        return acc, {"n_events": 0, "n_reps": reps}
    for _r in range(reps):
        mult = rng.poisson(1.0, size=n).astype(np.float64)
        h, sw2 = K.hist_w(v, w * mult, spec)
        ws = K.window_stats(h, sw2, spec)
        for m in MODELS:
            f = K.fit_w(h, spec, m, "bootstrap", ws)
            if f.get("converged") and not f.get("degenerate"):
                acc[m]["mu"].append(float(f["mu"]))
                acc[m]["sigma"].append(float(f["sigma"]))
            elif f.get("degenerate"):
                acc[m]["n_degenerate"] += 1
            else:
                acc[m]["n_invalid"] += 1
    return acc, {"n_events": n, "n_reps": reps}


def _boot_task(payload):
    """Spawn-safe worker: bootstrap one cell (parallel driver)."""
    key, v, w, spec, reps, entropy = payload
    acc, bmeta = bootstrap_errors_arrays(v, w, spec, reps,
                                         np.random.SeedSequence(entropy))
    return key, acc, bmeta


def summarize_bootstrap(acc, m):
    a = acc.get(m) or {}
    out = {"n_valid": int(len(a.get("mu", []))),
           "n_degenerate": int(a.get("n_degenerate", 0)),
           "n_invalid": int(a.get("n_invalid", 0))}
    for key in ("mu", "sigma"):
        vals = np.asarray(a.get(key, []), dtype=np.float64)
        if vals.size >= 2:
            out[key + "_err"] = float(np.std(vals, ddof=1))
            out[key + "_mean"] = float(np.mean(vals))
        else:
            out[key + "_err"] = None
            out[key + "_mean"] = None
    return out


# --------------------------------------------------------------------------- #
# pulls
# --------------------------------------------------------------------------- #
def pull_entry(state, side, ie, ip, model, key, fr, fb, frag_b, err_override=None):
    """pull = (x_bias - x_ref)/hypot(err_ref, err_bias), T4c K5 convention."""
    rec = {"state": state, "side": side, "cell": R._cell_label(ie, ip),
           "ieta": int(ie), "ipt": int(ip), "model": model, "quantity": key,
           "ref_converged": bool(fr.get("converged")),
           "bias_converged": bool(fb.get("converged")),
           "ref_error": fr.get("error"), "bias_error": fb.get("error"),
           "n_eff_ref": frag_b.get("ws", {}).get("n_eff") if frag_b else None}
    if not (fr.get("converged") and fb.get("converged")):
        rec.update(pull=None, reason="fit not converged on one side",
                   status="unmeasured")
        return rec
    xr, xb = fr.get(key), fb.get(key)
    er, eb = fr.get(key + "_err"), fb.get(key + "_err")
    eb_used = eb if err_override is None else err_override.get(key + "_err")
    if xr is None or xb is None or er is None or eb is None:
        rec.update(pull=None, reason="missing parameter/error", status="unmeasured")
        return rec
    rec.update(x_ref=float(xr), x_bias=float(xb),
               err_ref=float(er), err_bias=float(eb))
    if eb_used is None or not np.isfinite(eb_used) or eb_used <= 0.0:
        rec.update(pull=None, reason="biased-side error unavailable",
                   status="unmeasured")
        return rec
    rec["err_bias_used"] = float(eb_used)
    den = math.hypot(float(er), float(eb_used))
    if not (den > 0.0):
        rec.update(pull=None, reason="zero combined error", status="unmeasured")
        return rec
    rec.update(pull=float((float(xb) - float(xr)) / den), status="measured")
    return rec


def counted(rec):
    return rec.get("pull") is not None


def ge3(rec):
    return rec.get("pull") is not None and abs(rec["pull"]) >= PULL_LIMIT


# --------------------------------------------------------------------------- #
# aggregation
# --------------------------------------------------------------------------- #
def scope_filter(scope, rec):
    if scope == "all_states":
        return True
    if scope == "jpsi_psi2s":
        return rec["state"] in ("jpsi", "psi2s")
    if scope == "jpsi_psi2s_ipt0":
        return rec["state"] in ("jpsi", "psi2s") and rec["ipt"] == 0
    if scope == "jpsi_psi2s_ipt_le1":
        return rec["state"] in ("jpsi", "psi2s") and rec["ipt"] <= 1
    raise ValueError(scope)


SCOPES = ("all_states", "jpsi_psi2s", "jpsi_psi2s_ipt0", "jpsi_psi2s_ipt_le1")


def summarize(records, scope, n_tests_reference=None):
    sel = [r for r in records if scope_filter(scope, r)]
    measured = [r for r in sel if counted(r)]
    big = [r for r in measured if abs(r["pull"]) >= PULL_LIMIT]
    out = {
        "scope": scope,
        "n_entries": len(sel),
        "n_measured": len(measured),
        "n_abs_pull_ge_3": len(big),
        "frac_measured_abs_pull_ge_3": (float(len(big)) / len(measured)) if measured else None,
        "worst": [
            {"state": r["state"], "side": r["side"], "cell": r["cell"],
             "model": r["model"], "quantity": r["quantity"], "pull": r["pull"]}
            for r in sorted(measured, key=lambda x: -abs(x["pull"]))[:10]],
        "entries_abs_pull_ge_3": [
            {"state": r["state"], "side": r["side"], "cell": r["cell"],
             "model": r["model"], "quantity": r["quantity"], "pull": r["pull"]}
            for r in sorted(big, key=lambda x: -abs(x["pull"]))],
    }
    if n_tests_reference is not None:
        out["n_tests_reference"] = n_tests_reference
        out["expected_0.27pct_x_tests"] = float(P_TWO_SIDED_3SIGMA * n_tests_reference)
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def run(states, reps, out_path, test_cells=None, workers=1):
    t0 = time.time()
    out = {
        "task": ("T8a U1: recheck of the T4c K5-2 biased-vs-unbiased peak pulls under "
                 "(1) reference-side K4 storage selection and (2) N_eff weighted-variance "
                 "error / weighted bootstrap. Report only; nothing is changed."),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_u1_k5_recheck.py",
        "generated_at_utc": K.utcnow_iso(),
        "report_only": True,
        "environment": {
            "python": sys.version.split()[0],
            "numpy": np.__version__,
            "root": ROOT,
            "seed_bootstrap": SEED_BOOT,
            "n_bootstrap_reps": reps,
        },
        "method": {
            "pipeline": ("T4c cache arrays from t4c_k6_run.prepare_side: smear "
                         "(otus_fastsim.api.sample, stub cut B, seed 20261106) of the prior "
                         "muons; cells = RECO abseta=0.5(|eta1|+|eta2|), apt=0.5(pt1+pt2) "
                         "clipped to the T4c/G4 grid (the K5-2 convention keeps out-of-grid "
                         "events in the edge cells, exactly like T4c)"),
            "fit": ("t4c_k6_common.fit_w unchanged: modelA = t4_anchorfit.fit_hist "
                    "(Gaussian + quadratic background), modelB = Gaussian + linear "
                    "background; n_eff>=200 gate; sum(w)<500 low-statistics copies; the "
                    "T4c degeneracy screen (sigma bounds, mu at window edge, sigma vs "
                    "weighted sigma68) is kept as is"),
            "pull": "(x_bias - x_ref)/sqrt(err_bias^2 + err_ref^2), x = mu or sigma",
            "change_1_storage_selection": {
                "definition": ("code/t4c_onia_bias_gen.cc: both final muons pT>2.5 GeV, "
                               "|eta|<2.5, applied at generation (generator-level muons)"),
                "implementation": ("applied to the generator-level muon columns (pt1, eta1, "
                                   "pt2, eta2) of the unbiased prior npz before smearing; "
                                   "the cached smeared arrays are row-aligned with the "
                                   "priors, so masking rows is identical to masking before "
                                   "smearing"),
                "biased_side_check": "the same mask removes 0 rows from the biased products",
                "scope_modes": REF_MASK_MODES,
            },
            "change_2_error": {
                "neff": ("err_bias -> err_bias * sqrt(sum_w2/sum_w) over the fit window = "
                         "err_bias * sqrt(sum_w / n_eff), i.e. the error of a weighted "
                         "histogram with N_eff=(sum w)^2/sum w^2 effective entries instead "
                         "of sum w weighted rows"),
                "bootstrap": ("event-level weighted bootstrap of the biased side: each event "
                              "multiplied by a Poisson(1) multiplier (reproduces the "
                              "sqrt(sum w^2) variance of a weighted histogram), 200 "
                              "resamples, RNG seed 20261107 with a per-cell SeedSequence; "
                              "std(ddof=1) of the refitted mu/sigma over valid resamples"),
            },
            "expected_count_rule": ("0.27% x n_tests = 0.0026997960632602113 x n_tests "
                                    "(two-sided 3 sigma normal tail); n_tests is the number "
                                    "of measured pull entries in the stated scope"),
            "limits": ("descriptive only: no rule, window, gate or bias parameter is "
                       "modified; the T4c K5 JSON is used only as a reproduction reference"),
        },
        "inputs": {"priors": {}, "t4c_k5_json": None, "cache": {}},
        "reproduction": {},
        "variants": {},
        "headline": {},
        "entries": [],
        "notes": [],
        "runtime_s": None,
    }

    # ---------------- load inputs ----------------
    sd = {}
    genmask = {}
    for st in states:
        for side in SIDES:
            for kind in ("ref", "biased"):
                key = (st, kind, side)
                s, meta = load_cached(st, kind, side)
                m, info = prior_gen_columns(st, kind, side)
                if s["m_reco"].size != m.size:
                    raise ValueError("row mismatch %s: cache %d vs prior %d"
                                     % (key, s["m_reco"].size, m.size))
                sd[key] = s
                genmask[key] = m
                out["inputs"]["priors"]["%s_%s_%s" % (st, kind, side)] = info
                out["inputs"]["cache"]["%s_%s_%s" % (st, kind, side)] = verify_cache_meta(
                    meta, st, kind, side)
                if kind == "biased" and info["n_storage_removed"] != 0:
                    out["notes"].append(
                        "biased %s/%s has %d rows failing the K4 storage cut (unexpected)"
                        % (st, side, info["n_storage_removed"]))
    out["inputs"]["t4c_k5_json"] = {
        "path": os.path.relpath(K5_JSON, ROOT).replace(os.sep, "/"),
        "sha256": sha256(K5_JSON), "exists": os.path.isfile(K5_JSON)}
    k5 = K.read_json(K5_JSON)
    log("inputs loaded")

    # ---------------- reference blocks per mask mode + biased blocks ----------------
    log("building cell blocks ...")
    blocks = {}
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for mode in REF_MASK_MODES:
                m = genmask[(st, "ref", side)]
                use = (mode == "all") or (mode == "fsr_only" and side == "FSR")
                blocks[(st, side, mode)] = cell_blocks(
                    sd[(st, "ref", side)], spec, m if use else None)
            blocks[(st, side, "biased")] = cell_blocks(sd[(st, "biased", side)], spec)
            log("  [%s/%s] blocks done" % (st, side))

    # ---------------- fits (cached per block variant) ----------------
    log("fitting reference variants ...")
    fits_ref = {}
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for mode in REF_MASK_MODES:
                for ie, ip in CELLS:
                    for model in MODELS:
                        tag = "u1_%s_%s_%s_%s_%s" % (
                            st, side, R._cell_label(ie, ip), model, mode)
                        fits_ref[(st, side, mode, ie, ip, model)] = fit_block(
                            blocks[(st, side, mode)][(ie, ip)], spec, model, tag)
            log("  [%s/%s] reference fits done" % (st, side))
    log("fitting biased side ...")
    fits_bias = {}
    for st in states:
        spec = K.REF_STATES[st]["region"]
        for side in SIDES:
            for ie, ip in CELLS:
                for model in MODELS:
                    tag = "u1_%s_%s_%s_%s_biased" % (
                        st, side, R._cell_label(ie, ip), model)
                    fits_bias[(st, side, ie, ip, model)] = fit_block(
                        blocks[(st, side, "biased")][(ie, ip)], spec, model, tag)
            log("  [%s/%s] biased fits done" % (st, side))

    # ---------------- bootstrap of the biased side ----------------
    boot = {}
    boot_meta = {}
    boot_timings = {}
    if reps > 0:
        log("bootstrapping the biased side (%d reps, %d worker(s)) ..." % (reps, workers))
        st_id = {s: i for i, s in enumerate(STATE_ORDER)}
        side_id = {s: i for i, s in enumerate(SIDES)}
        tasks = []
        for st in states:
            spec = K.REF_STATES[st]["region"]
            for side in SIDES:
                sdb = sd[(st, "biased", side)]
                cmap = R.cell_index_map(sdb)
                for c, (ie, ip) in enumerate(CELLS):
                    if test_cells is not None and R._cell_label(ie, ip) not in test_cells:
                        continue
                    need = any(fits_bias[(st, side, ie, ip, m)].get("converged")
                               for m in MODELS)
                    if not need:
                        continue
                    entropy = [SEED_BOOT, st_id[st], side_id[side], 100 * ie + ip]
                    tasks.append(((st, side, ie, ip),
                                  sdb["m_reco"][cmap[c]], sdb["w"][cmap[c]],
                                  spec, reps, entropy))
        log("  %d cell(s) to bootstrap" % len(tasks))
        if workers > 1 and len(tasks) > 1:
            from concurrent.futures import ProcessPoolExecutor, as_completed
            t_start = time.time()
            with ProcessPoolExecutor(max_workers=workers) as ex:
                futs = {ex.submit(_boot_task, t): t[0] for t in tasks}
                for i, fut in enumerate(as_completed(futs), 1):
                    key, acc, bmeta = fut.result()
                    boot[key] = acc
                    boot_meta[key] = bmeta
                    boot_timings["%s/%s/%s" % (key[0], key[1], R._cell_label(*key[2:]))] = \
                        round(time.time() - t_start, 1)
                    log("  [%d/%d] %s/%s/%s done (%.0f s elapsed)"
                        % (i, len(tasks), key[0], key[1], R._cell_label(*key[2:]),
                           time.time() - t_start))
        else:
            t_start = time.time()
            for i, t in enumerate(tasks, 1):
                key, acc, bmeta = _boot_task(t)
                boot[key] = acc
                boot_meta[key] = bmeta
                boot_timings["%s/%s/%s" % (key[0], key[1], R._cell_label(*key[2:]))] = \
                    round(time.time() - t_start, 1)
                log("  [%d/%d] %s/%s/%s done" % (i, len(tasks), key[0], key[1],
                                                 R._cell_label(*key[2:])))
    out["bootstrap_meta"] = {
        "n_cells_bootstrapped": len(boot),
        "n_reps": reps,
        "seed": SEED_BOOT,
        "workers": workers,
        "method": ("event-level weighted bootstrap of the biased side: each event weight "
                   "multiplied by a Poisson(1) multiplier, 200 resamples per cell, "
                   "np.random.SeedSequence([20261107, state_id, side_id, 100*ieta+ipt]), "
                   "std(ddof=1) over valid refits"),
        "cells": {"%s/%s/%s" % (st, side, R._cell_label(ie, ip)): m
                  for (st, side, ie, ip), m in sorted(boot_meta.items())},
        "timings_s": boot_timings}


    # ---------------- bootstrap vs T4c fit-error diagnostic ----------------
    diag = []
    for (st, side, ie, ip), acc in sorted(boot.items()):
        for model in MODELS:
            sb = summarize_bootstrap(acc, model)
            fb = fits_bias[(st, side, ie, ip, model)]
            row = {"state": st, "side": side, "cell": R._cell_label(ie, ip),
                   "model": model,
                   "n_valid_raw": int(len((acc.get(model) or {}).get("mu", []))),
                   "k5_n_eff_biased": fb.get("n_eff"),
                   "k5_sum_w_biased": fb.get("sum_w"),
                   "n_rows_window": blocks[(st, side, "biased")][(ie, ip)].get("n_window"),
                   "n_valid_bootstrap": sb["n_valid"],
                   "n_degenerate_bootstrap": sb["n_degenerate"],
                   "n_invalid_bootstrap": sb["n_invalid"]}
            for key in ("mu", "sigma"):
                ke = fb.get(key + "_err")
                be = sb.get(key + "_err")
                row["k5_" + key + "_err"] = ke
                row["bootstrap_" + key + "_err"] = be
                row["ratio_bootstrap_over_k5_" + key] = (
                    float(be / ke) if (ke and be and ke > 0.0) else None)
            diag.append(row)
    out["bootstrap_diagnostics"] = {
        "definition": ("per (state, side, cell, model): T4c K5 fit error on the biased side "
                       "compared with the std of the 200 weighted bootstrap refits; a ratio "
                       ">1 means the K5 error underestimates the weighted-sample scatter"),
        "entries": diag}
    ratios = [r["ratio_bootstrap_over_k5_mu"] for r in diag
              if r.get("ratio_bootstrap_over_k5_mu") is not None]
    if ratios:
        out["bootstrap_diagnostics"]["summary"] = {
            "n_cells": len(ratios),
            "median_ratio_mu": float(np.median(ratios)),
            "min_ratio_mu": float(np.min(ratios)),
            "max_ratio_mu": float(np.max(ratios)),
            "n_ratio_gt_1": int(sum(1 for x in ratios if x > 1.0))}

    # ---------------- pulls for every variant ----------------
    records_by_variant = {}
    for vname, ref_mode, err_mode, _desc in VARIANTS:
        if err_mode == "bootstrap" and reps <= 0:
            continue
        recs = []
        for st in states:
            for side in SIDES:
                for ie, ip in CELLS:
                    frag_b = blocks[(st, side, "biased")][(ie, ip)]
                    frag_r = blocks[(st, side, ref_mode)][(ie, ip)]
                    for model in MODELS:
                        fr = fits_ref[(st, side, ref_mode, ie, ip, model)]
                        fb = fits_bias[(st, side, ie, ip, model)]
                        err_override = None
                        factor = None
                        if err_mode == "neff":
                            factor = neff_scale(frag_b["ws"])
                            if factor is not None:
                                err_override = {
                                    "mu_err": (fb.get("mu_err") * factor
                                               if fb.get("mu_err") is not None else None),
                                    "sigma_err": (fb.get("sigma_err") * factor
                                                  if fb.get("sigma_err") is not None else None),
                                }
                        elif err_mode == "neff_rows":
                            factor = rows_scale(frag_b)
                            if factor is not None:
                                err_override = {
                                    "mu_err": (fb.get("mu_err") * factor
                                               if fb.get("mu_err") is not None else None),
                                    "sigma_err": (fb.get("sigma_err") * factor
                                                  if fb.get("sigma_err") is not None else None),
                                }
                        elif err_mode == "bootstrap":
                            bidx = (st, side, ie, ip)
                            if bidx in boot:
                                err_override = summarize_bootstrap(boot[bidx], model)
                            else:
                                err_override = {"mu_err": None, "sigma_err": None,
                                                "n_valid": 0, "n_degenerate": 0,
                                                "n_invalid": 0,
                                                "reason": "no bootstrap for this cell"}
                        for key in ("mu", "sigma"):
                            rec = pull_entry(st, side, ie, ip, model, key, fr, fb,
                                             frag_b, err_override=err_override)
                            rec["variant"] = vname
                            rec["ref_mask"] = ref_mode
                            rec["err_mode"] = err_mode
                            rec["n_eff_ref"] = frag_r["ws"]["n_eff"]
                            rec["n_eff_bias"] = frag_b["ws"]["n_eff"]
                            if factor is not None:
                                rec["neff_factor"] = factor
                                rec["n_rows_window"] = frag_b.get("n_window")
                            if err_mode == "bootstrap" and err_override is not None:
                                rec["bootstrap"] = {
                                    "n_valid": err_override.get("n_valid"),
                                    "n_degenerate": err_override.get("n_degenerate"),
                                    "n_invalid": err_override.get("n_invalid"),
                                    "mu_err": err_override.get("mu_err"),
                                    "sigma_err": err_override.get("sigma_err")}
                            recs.append(rec)
        records_by_variant[vname] = recs
        log("variant %-22s n_measured=%d n_ge3=%d"
            % (vname, sum(1 for r in recs if counted(r)),
               sum(1 for r in recs if ge3(r))))

    # ---------------- baseline reproduction of the T4c K5 JSON ----------------
    k5_entries = []
    for st in states:
        pk = (k5.get("peaks") or {}).get(st) or {}
        if pk.get("status") != "ok":
            out["notes"].append("T4c K5 JSON has no ok peaks block for %s" % st)
            continue
        for side, srec in (pk.get("sides") or {}).items():
            for c in srec.get("cells") or []:
                for model in MODELS:
                    for key in ("mu", "sigma"):
                        pl = (((c.get("fits") or {}).get(model) or {}).get("pull") or {}).get(key) or {}
                        if pl.get("value") is None:
                            continue
                        k5_entries.append({
                            "state": st, "side": side, "cell": c.get("label"),
                            "model": model, "quantity": key, "pull": float(pl["value"]),
                            "x_ref": pl.get("x_unbiased"), "x_bias": pl.get("x_biased"),
                            "err_ref": pl.get("err_unbiased"), "err_bias": pl.get("err_biased")})
    base_entries = records_by_variant.get("baseline", [])
    bkey = lambda r: (r["state"], r["side"], r["cell"], r["model"], r["quantity"])
    base_by_key = {bkey(r): r for r in base_entries}
    diffs = []
    matched = 0
    for e in k5_entries:
        r = base_by_key.get((e["state"], e["side"], e["cell"], e["model"], e["quantity"]))
        if r is None or r.get("pull") is None:
            diffs.append({"entry": e, "status": "missing in rerun"})
            continue
        matched += 1
        d = abs(float(r["pull"]) - float(e["pull"]))
        if d > 1e-9:
            diffs.append({"entry": e, "status": "value_mismatch",
                          "rerun_pull": r["pull"], "abs_diff": d})
    n_ge3_k5 = sum(1 for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT)
    n_ge3_base = sum(1 for r in base_entries if ge3(r))
    # classification (which entries are >=3) must be identical even if the fitter
    # reproduces the stored pulls only to ~1e-6 (parameters agree to ~1e-12)
    set_k5 = {(e["state"], e["side"], e["cell"], e["model"], e["quantity"])
              for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT}
    set_base = {(r["state"], r["side"], r["cell"], r["model"], r["quantity"])
                for r in base_entries if ge3(r)}
    classification_identical = bool(set_k5 == set_base)

    def st_count(entries, st_, ge_only=False):
        return sum(1 for e in entries
                   if e["state"] == st_ and (not ge_only or abs(e["pull"]) >= PULL_LIMIT))

    out["reproduction"] = {
        "reference": ("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c/K5_crosscheck.json -> verdict.n_peaks_abs_pull_ge_3 and "
                      "peaks.<state>.sides.<side>.cells[].fits.<model>.pull.<quantity>.value"),
        "t4c_k5_n_measured": len(k5_entries),
        "t4c_k5_n_abs_pull_ge_3": n_ge3_k5,
        "t4c_k5_n_by_state": {st: {"n_measured": st_count(k5_entries, st),
                                    "n_abs_pull_ge_3": st_count(k5_entries, st, True)}
                              for st in states},
        "rerun_baseline_n_measured": sum(1 for r in base_entries if counted(r)),
        "rerun_baseline_n_abs_pull_ge_3": n_ge3_base,
        "rerun_baseline_n_by_state": {
            st: {"n_measured": sum(1 for r in base_entries
                                   if r["state"] == st and counted(r)),
                 "n_abs_pull_ge_3": sum(1 for r in base_entries
                                        if r["state"] == st and ge3(r))}
            for st in states},
        "n_entries_matched": matched,
        "max_abs_pull_diff": max(
            (abs(float(base_by_key[(e["state"], e["side"], e["cell"], e["model"],
                                    e["quantity"])]["pull"]) - float(e["pull"]))
             for e in k5_entries
             if base_by_key.get((e["state"], e["side"], e["cell"], e["model"],
                                 e["quantity"]), {}).get("pull") is not None),
            default=None),
        "reproduction_tolerance": REPRO_TOL,
        "n_mismatches_beyond_tolerance": sum(
            1 for d in diffs if d.get("abs_diff", 0.0) > REPRO_TOL),
        "mismatch_examples": diffs[:10],
        "classification_identical": classification_identical,
        "n_abs_pull_ge_3_missing_vs_extra": {
            "missing": sorted(set_k5 - set_base),
            "extra": sorted(set_base - set_k5)},
        "reproduced": bool(matched == len(k5_entries) and n_ge3_base == n_ge3_k5
                           and classification_identical),
    }
    log("reproduction: matched=%d/%d ge3=%d (T4c %d) value_diffs=%d "
        "beyond_tol=%d (tol=%g)"
        % (matched, len(k5_entries), n_ge3_base, n_ge3_k5, len(diffs),
           sum(1 for d in diffs if d.get("abs_diff", 0.0) > REPRO_TOL), REPRO_TOL))

    # ---------------- variant summaries ----------------
    def ipt_of(label):
        return CELL_BY_LABEL.get(label, (0, 9))[1]

    n_tests_scope = {
        "all_states": len(k5_entries),
        "jpsi_psi2s": sum(1 for e in k5_entries if e["state"] in ("jpsi", "psi2s")),
        "jpsi_psi2s_ipt0": sum(1 for e in k5_entries
                               if e["state"] in ("jpsi", "psi2s") and ipt_of(e["cell"]) == 0),
        "jpsi_psi2s_ipt_le1": sum(1 for e in k5_entries
                                  if e["state"] in ("jpsi", "psi2s")
                                  and ipt_of(e["cell"]) <= 1),
    }
    for vname, ref_mode, err_mode, desc in VARIANTS:
        if vname not in records_by_variant:
            continue
        recs = records_by_variant[vname]
        v = {"definition": desc, "ref_mask_mode": ref_mode, "err_mode": err_mode,
             "ref_mask_definition": REF_MASK_MODES[ref_mode],
             "err_definition": ERR_MODES[err_mode],
             "by_scope": {}, "n_measured": sum(1 for r in recs if counted(r)),
             "n_abs_pull_ge_3": sum(1 for r in recs if ge3(r)),
             "n_by_state": {
                 st: {"n_measured": sum(1 for r in recs if r["state"] == st and counted(r)),
                      "n_abs_pull_ge_3": sum(1 for r in recs
                                             if r["state"] == st and ge3(r))}
                 for st in states}}
        for scope in SCOPES:
            v["by_scope"][scope] = summarize(recs, scope, n_tests_scope[scope])
        out["variants"][vname] = v

    # ---------------- common measured set (like-for-like) ----------------
    core = [v for v in ("baseline", "filter_all", "neff", "neff_rows",
                        "both_all", "both_rows")
            if v in records_by_variant]
    common_keys = None
    for vname in core:
        ks = {bkey(r) for r in records_by_variant[vname] if counted(r)}
        common_keys = ks if common_keys is None else (common_keys & ks)
    common_keys = common_keys or set()
    out["common_measured_set"] = {
        "variants": core, "n_entries": len(common_keys), "counts": {}, "by_scope": {}}
    for vname in core:
        recs = [r for r in records_by_variant[vname] if bkey(r) in common_keys]
        out["common_measured_set"]["counts"][vname] = {
            "n_measured": len(recs),
            "n_abs_pull_ge_3": sum(1 for r in recs if ge3(r))}
        for scope in SCOPES:
            s = summarize(recs, scope)
            out["common_measured_set"]["by_scope"].setdefault(scope, {})[vname] = {
                "n_measured": s["n_measured"], "n_abs_pull_ge_3": s["n_abs_pull_ge_3"]}


    # ---------------- original-22 survival ----------------
    k5_22 = [e for e in k5_entries if abs(e["pull"]) >= PULL_LIMIT]
    surv = {"n_original": len(k5_22), "by_variant": {}}
    for vname in (core + [v for v in ("filter_fsr", "both_fsr", "bootstrap",
                                      "filter_all_bootstrap")
                          if v in records_by_variant]):
        byk = {bkey(r): r for r in records_by_variant[vname]}
        still_meas, still_ge3, lost = 0, 0, []
        for e in k5_22:
            r = byk.get((e["state"], e["side"], e["cell"], e["model"], e["quantity"]))
            if r is None or not counted(r):
                lost.append({"state": e["state"], "side": e["side"], "cell": e["cell"],
                             "model": e["model"], "quantity": e["quantity"],
                             "t4c_pull": e["pull"],
                             "reason": (r or {}).get("reason") or "not evaluated"})
                continue
            still_meas += 1
            if abs(r["pull"]) >= PULL_LIMIT:
                still_ge3 += 1
        surv["by_variant"][vname] = {
            "n_original_measured": still_meas,
            "n_original_still_abs_pull_ge_3": still_ge3,
            "n_original_lost_unmeasured": len(lost),
            "lost_entries": lost}
    out["original_22_survival"] = surv

    # ---------------- rule/step degeneracies under change 1 ----------------
    unm = []
    for st in states:
        for side in SIDES:
            for ie, ip in CELLS:
                neff_cut = blocks[(st, side, "all")][(ie, ip)]["ws"]["n_eff"]
                neff_raw = blocks[(st, side, "none")][(ie, ip)]["ws"]["n_eff"]
                if neff_raw >= K.N_EFF_MIN > neff_cut:
                    unm.append({"state": st, "side": side,
                                "cell": R._cell_label(ie, ip),
                                "n_eff_no_cut": float(neff_raw),
                                "n_eff_with_storage_cut": float(neff_cut)})
    out["cells_lost_to_storage_cut"] = unm
    out["n_cells_lost_to_storage_cut"] = len(unm)
    if unm:
        out["notes"].append(
            "%d reference cell(s) fall below the n_eff>=200 gate once the K4 storage cut is "
            "applied: their pulls become unmeasurable (gated, not consistent)." % len(unm))

    deg = []
    for st in states:
        for side in SIDES:
            for ie, ip in CELLS:
                for model in MODELS:
                    f = fits_ref[(st, side, "all", ie, ip, model)]
                    if f.get("degenerate"):
                        deg.append({"state": st, "side": side,
                                    "cell": R._cell_label(ie, ip), "model": model,
                                    "n_eff": f.get("n_eff"), "error": f.get("error")})
    out["degenerate_reference_fits_with_storage_cut"] = deg
    out["n_degenerate_reference_fits_with_storage_cut"] = len(deg)
    if deg:
        out["notes"].append(
            "%d reference fit(s) with the storage cut are flagged degenerate by the "
            "unchanged T4c degeneracy screen." % len(deg))

    lowstat = []
    for st in states:
        for side in SIDES:
            for ie, ip in CELLS:
                fn = fits_ref[(st, side, "none", ie, ip, "modelA")]
                fa = fits_ref[(st, side, "all", ie, ip, "modelA")]
                if (fn.get("fit_method") or "").startswith("t4_") and \
                        (fa.get("fit_method") or "").startswith("anchor_copy"):
                    lowstat.append({"state": st, "side": side,
                                    "cell": R._cell_label(ie, ip),
                                    "sum_w_no_cut": fn.get("sum_w"),
                                    "sum_w_with_cut": fa.get("sum_w")})
    out["ref_lowstat_switch_cells_with_storage_cut"] = lowstat
    if lowstat:
        out["notes"].append(
            "%d reference cell(s) switch to the G4 low-statistics fit copy (sum_w<500) "
            "under the storage cut; this is the pre-existing G4 switch, reported not "
            "adjusted." % len(lowstat))

    # ---------------- compact entry table ----------------
    table = {}
    for vname, recs in records_by_variant.items():
        for r in recs:
            k = bkey(r)
            e = table.get(k)
            if e is None:
                e = {kk: r[kk] for kk in ("state", "side", "cell", "ieta", "ipt",
                                          "model", "quantity")}
                e["variants"] = {}
                table[k] = e
            e["variants"][vname] = {
                "pull": r.get("pull"), "status": r.get("status"),
                "reason": r.get("reason"),
                "x_ref": r.get("x_ref"), "x_bias": r.get("x_bias"),
                "err_ref": r.get("err_ref"), "err_bias": r.get("err_bias"),
                "err_bias_used": r.get("err_bias_used"),
                "neff_factor": r.get("neff_factor"),
                "n_eff_ref": r.get("n_eff_ref"), "n_eff_bias": r.get("n_eff_bias"),
            }
            if r.get("bootstrap"):
                e["variants"][vname]["bootstrap"] = r["bootstrap"]
    out["entries"] = [table[k] for k in sorted(table)]

    # ---------------- headline ----------------
    def hcount(vname, scope):
        if vname not in out["variants"]:
            return None
        return out["variants"][vname]["by_scope"][scope]["n_abs_pull_ge_3"]

    out["headline"] = {
        "question": ("T4c K5-2 reported 22 |pull|>=3 entries (J/psi 16/40, psi(2S) 6/64, "
                     "Upsilon(1S) 0/92). Counts below recompute the same comparison under "
                     "the two candidate explanations."),
        "n_tests_reference": n_tests_scope,
        "expected_count_reference": {
            s: float(P_TWO_SIDED_3SIGMA * n) for s, n in n_tests_scope.items()},
        "original_t4c_k5": {
            "n_measured": len(k5_entries), "n_abs_pull_ge_3": n_ge3_k5},
        "counts": {
            "baseline_rerun": {s: hcount("baseline", s) for s in SCOPES},
            "change_1_only_filter": {s: hcount("filter_all", s) for s in SCOPES},
            "change_1_only_filter_fsr_literal": {s: hcount("filter_fsr", s) for s in SCOPES},
            "change_2_only_neff": {s: hcount("neff", s) for s in SCOPES},
            "change_2_only_neff_rows": {s: hcount("neff_rows", s) for s in SCOPES},
            "change_1_and_2_neff": {s: hcount("both_all", s) for s in SCOPES},
            "change_1_and_2_neff_rows": {s: hcount("both_rows", s) for s in SCOPES},
            "change_1_and_2_neff_fsr_literal": {s: hcount("both_fsr", s) for s in SCOPES},
            "change_2_only_bootstrap": {s: hcount("bootstrap", s) for s in SCOPES},
            "change_1_and_2_bootstrap": {s: hcount("filter_all_bootstrap", s) for s in SCOPES},
        },
        "n_measured_by_variant": {v: out["variants"][v]["n_measured"]
                                  for v in out["variants"]},
        "primary_scope": "jpsi_psi2s",
        "note": ("Counts are not directly comparable across variants when n_measured "
                 "changes; see common_measured_set for the like-for-like counts and "
                 "original_22_survival for what happens to the original 22 entries."),
    }

    out["runtime_s"] = round(time.time() - t0, 1)
    write_json(out_path, out)
    log("wrote %s (%.1f s)" % (out_path, time.time() - t0))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", default=",".join(STATE_ORDER))
    ap.add_argument("--reps", type=int, default=N_BOOT)
    ap.add_argument("--out", default=OUT_JSON)
    ap.add_argument("--test-cells", default=None,
                    help="comma separated cell labels, bootstrap only (testing)")
    ap.add_argument("--workers", type=int, default=1,
                    help="parallel bootstrap workers (ProcessPoolExecutor)")
    args = ap.parse_args(argv)
    states = [s for s in args.states.split(",") if s]
    test_cells = ([c for c in args.test_cells.split(",") if c]
                  if args.test_cells else None)
    out_path = args.out
    if not os.path.isabs(out_path):
        out_path = os.path.join(ROOT, out_path)
    run(states, args.reps, out_path, test_cells=test_cells, workers=args.workers)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
