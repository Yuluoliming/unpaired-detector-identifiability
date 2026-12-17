# -*- coding: utf-8 -*-
"""T8a-r3 Y1: replay the T8a-r2 W1 Pearson-vs-Poisson estimator-property toy test
on 20 seeds starting at 20261110 (R7'''), and report both
  (a) the new relative criterion: mean |d sigma|/sigma and |d mu|/mu in percent, < 0.1 %, and
  (b) the legacy criterion in units of the combined fit error, < 0.1 sigma.
Every per-seed row keeps the SIGNS of (Pearson - Poisson); the old W1 script stored
abs() values only.  R17 classifies this as an estimator-property test: report only,
non-blocking.  The toy and the fit settings are copied unchanged from
code/t8a_r2_w1_unit_test.py.
"""
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from scipy.optimize import brentq

sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.anchors import fit as af  # noqa: E402

OUT_DIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r3"
OUT_JSON = OUT_DIR / "Y1_seed20.json"
W1_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r2" / "W1_unit_test.json"
FIT_PY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src") / "otus_fastsim" / "anchors" / "fit.py"
TOY_SRC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code") / "t8a_r2_w1_unit_test.py"

SEEDS = list(range(20261110, 20261130))        # 20 seeds, R7''' start 20261110
OLD_SEEDS = list(range(20261109, 20261129))    # W1's original seed set (cross-check)

AMP, BKG = 322.0, 4.6
MU_TRUTH, SIGMA_TRUTH, DECAY = 91.19, 1.2, 100.0
KW = dict(background="exponential", sigma0=1.0)
REL_TOL_PCT = 0.1
LEGACY_TOL = 0.1
VOIGT = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH["z"])


def voigt_fwhm(sigma):
    """FWHM of the same fixed-width Voigt line shape used by the fits."""
    def half(dx):
        return float(VOIGT(np.asarray([dx], dtype=np.float64), 0.0, float(sigma))[0]) - 0.5
    right = brentq(half, 1e-9, 100.0, xtol=1e-12, rtol=1e-14)
    return 2.0 * right


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def toy(amp, bkg, seed, mu=MU_TRUTH, sigma=SIGMA_TRUTH, decay=DECAY):
    lo, hi, width = af.WINDOWS["z"]
    x = af.bin_centers(lo, hi, width)
    x0 = float(np.mean(x))
    v = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH["z"])
    model = amp * v(x, mu, sigma) + af.ExponentialBackground(x0)(x, bkg, decay)
    return np.random.default_rng(seed).poisson(model).astype(np.float64)


def fdiv(a, b):
    a, b = float(a), float(b)
    if not np.isfinite(a) or not np.isfinite(b) or b == 0.0:
        return None
    return a / b


def run_seed(seed):
    counts = toy(AMP, BKG, seed)
    p = af.fit_poisson_data(counts, "z", **KW)
    q = af.fit_weighted_sim(counts, counts, "z", **KW)
    mu_p, sigma_p = float(p.params[1]), float(p.params[2])
    mu_q, sigma_q = float(q.params[1]), float(q.params[2])
    emu_p, esg_p = float(p.errors[1]), float(p.errors[2])
    emu_q, esg_q = float(q.errors[1]), float(q.errors[2])
    emu_c = float(np.hypot(emu_p, emu_q))
    esg_c = float(np.hypot(esg_p, esg_q))
    dmu = mu_q - mu_p
    dsg = sigma_q - sigma_p
    fwhm_p = voigt_fwhm(sigma_p)
    fwhm_q = voigt_fwhm(sigma_q)
    return {
        "seed": int(seed),
        "n_counts": int(counts.sum()),
        "poisson_converged": bool(p.converged),
        "pearson_converged": bool(q.converged),
        "mu_poisson_gev": mu_p,
        "mu_pearson_gev": mu_q,
        "sigma_poisson_gev": sigma_p,
        "sigma_pearson_gev": sigma_q,
        "err_mu_poisson_gev": emu_p,
        "err_mu_pearson_gev": emu_q,
        "err_sigma_poisson_gev": esg_p,
        "err_sigma_pearson_gev": esg_q,
        "err_mu_combined_gev": emu_c,
        "err_sigma_combined_gev": esg_c,
        "fwhm_poisson_gev": fwhm_p,
        "fwhm_pearson_gev": fwhm_q,
        "delta_mu_gev_signed": dmu,
        "delta_sigma_gev_signed": dsg,
        "rel_dmu_pct_signed": fdiv(100.0 * dmu, mu_p),
        "rel_dsigma_pct_signed": fdiv(100.0 * dsg, sigma_p),
        "rel_dmu_pct_signed_vs_truth": fdiv(100.0 * dmu, MU_TRUTH),
        "rel_dsigma_pct_signed_vs_truth": fdiv(100.0 * dsg, SIGMA_TRUTH),
        "rel_dsigma_pct_signed_vs_fwhm": fdiv(100.0 * dsg, fwhm_p),
        "pull_mu_combined_err_signed": fdiv(dmu, emu_c),
        "pull_sigma_combined_err_signed": fdiv(dsg, esg_c),
        "pull_mu_poisson_err_only_signed": fdiv(dmu, emu_p),
        "pull_sigma_poisson_err_only_signed": fdiv(dsg, esg_p),
        "poisson_chi2_ndf": float(p.chi2_ndf),
        "pearson_chi2_ndf": float(q.chi2_ndf),
        "poisson_at_bound": {str(k): bool(v) for k, v in p.at_bound.items()},
        "pearson_at_bound": {str(k): bool(v) for k, v in q.at_bound.items()},
    }


def abs_arr(rows, key):
    out = []
    for r in rows:
        v = r[key]
        if v is not None:
            out.append(abs(v))
    return np.asarray(out, dtype=np.float64)


def signed_arr(rows, key):
    return np.asarray([r[key] for r in rows if r[key] is not None], dtype=np.float64)


def block_of(values, seeds):
    if values.size == 0:
        return {"n": 0, "mean": None, "median": None, "std": None,
                "min": None, "max": None, "max_seed": None}
    k = int(np.argmax(values))
    return {"n": int(values.size), "mean": float(np.mean(values)),
            "median": float(np.median(values)),
            "std": float(np.std(values, ddof=1)) if values.size > 1 else 0.0,
            "min": float(np.min(values)), "max": float(np.max(values)),
            "max_seed": int(seeds[k]) if values.size == len(seeds) else None}


def summarize(rows):
    seeds = [r["seed"] for r in rows]
    rel_mu = abs_arr(rows, "rel_dmu_pct_signed")
    rel_sg = abs_arr(rows, "rel_dsigma_pct_signed")
    rel_mu_t = abs_arr(rows, "rel_dmu_pct_signed_vs_truth")
    rel_sg_t = abs_arr(rows, "rel_dsigma_pct_signed_vs_truth")
    rel_sg_f = abs_arr(rows, "rel_dsigma_pct_signed_vs_fwhm")
    pull_mu = abs_arr(rows, "pull_mu_combined_err_signed")
    pull_sg = abs_arr(rows, "pull_sigma_combined_err_signed")
    srel_mu = signed_arr(rows, "rel_dmu_pct_signed")
    srel_sg = signed_arr(rows, "rel_dsigma_pct_signed")
    spull_mu = signed_arr(rows, "pull_mu_combined_err_signed")
    spull_sg = signed_arr(rows, "pull_sigma_combined_err_signed")
    return {
        "n_seeds": len(rows),
        "n_seeds_with_finite_relative_values": int(rel_mu.size),
        "relative_to_poisson_pct": {
            "definition": "|Pearson - Poisson| / Poisson fitted value, percent",
            "mu": block_of(rel_mu, seeds),
            "sigma": block_of(rel_sg, seeds),
            "mean_abs_mu_pct": float(np.mean(rel_mu)) if rel_mu.size else None,
            "mean_abs_sigma_pct": float(np.mean(rel_sg)) if rel_sg.size else None,
            "mean_signed_mu_pct": float(np.mean(srel_mu)) if srel_mu.size else None,
            "mean_signed_sigma_pct": float(np.mean(srel_sg)) if srel_sg.size else None,
            "n_seeds_abs_sigma_below_0p1pct": int(np.count_nonzero(rel_sg < REL_TOL_PCT)),
            "n_seeds_abs_mu_below_0p1pct": int(np.count_nonzero(rel_mu < REL_TOL_PCT)),
        },
        "relative_to_fwhm_pct": {
            "definition": "|Pearson - Poisson| / FWHM of the Voigt line shape evaluated at the Poisson fitted sigma, percent",
            "sigma": block_of(rel_sg_f, seeds),
            "mean_abs_sigma_pct": float(np.mean(rel_sg_f)) if rel_sg_f.size else None,
            "n_seeds_abs_sigma_below_0p1pct": int(np.count_nonzero(rel_sg_f < REL_TOL_PCT)),
        },
        "relative_to_truth_pct": {
            "definition": "|Pearson - Poisson| / generator truth (mu=91.19, sigma=1.2), percent",
            "mu": block_of(rel_mu_t, seeds),
            "sigma": block_of(rel_sg_t, seeds),
            "mean_abs_mu_pct": float(np.mean(rel_mu_t)) if rel_mu_t.size else None,
            "mean_abs_sigma_pct": float(np.mean(rel_sg_t)) if rel_sg_t.size else None,
        },
        "legacy_combined_error_units": {
            "definition": "|Pearson - Poisson| / hypot(err_Poisson, err_Pearson), the W1 caliber",
            "mu": block_of(pull_mu, seeds),
            "sigma": block_of(pull_sg, seeds),
            "mean_abs_mu_sigma": float(np.mean(pull_mu)) if pull_mu.size else None,
            "mean_abs_sigma_sigma": float(np.mean(pull_sg)) if pull_sg.size else None,
            "mean_signed_mu_sigma": float(np.mean(spull_mu)) if spull_mu.size else None,
            "mean_signed_sigma_sigma": float(np.mean(spull_sg)) if spull_sg.size else None,
            "n_seeds_abs_sigma_below_0p1_sigma": int(np.count_nonzero(pull_sg < LEGACY_TOL)),
            "n_seeds_abs_mu_below_0p1_sigma": int(np.count_nonzero(pull_mu < LEGACY_TOL)),
        },
        "all_fits_converged": all(r["poisson_converged"] and r["pearson_converged"] for r in rows),
        "n_rows_with_any_param_at_bound": sum(
            1 for r in rows
            if any(r["poisson_at_bound"].values()) or any(r["pearson_at_bound"].values())),
    }


def git_head():
    info = {"head": None, "branch": None, "porcelain": None}
    try:
        info["head"] = subprocess.run(
            ["git", "-C", r"C:\Users\AhrixMarin\Desktop\otus_program", "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=30).stdout.strip() or None
        info["branch"] = subprocess.run(
            ["git", "-C", r"C:\Users\AhrixMarin\Desktop\otus_program", "rev-parse", "--abbrev-ref", "HEAD"],
            capture_output=True, text=True, timeout=30).stdout.strip() or None
        info["porcelain"] = subprocess.run(
            ["git", "-C", r"C:\Users\AhrixMarin\Desktop\otus_program", "status", "--porcelain"],
            capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as exc:  # pragma: no cover
        info["error"] = str(exc)
    return info


def main(argv=None):
    ap = argparse.ArgumentParser(description="T8a-r3 Y1 20-seed W1 replay")
    ap.add_argument("--out", default=str(OUT_JSON))
    args = ap.parse_args(argv)

    head = git_head()
    t_start = time.time()

    rows = [run_seed(s) for s in SEEDS]
    summary = summarize(rows)

    rel = summary["relative_to_poisson_pct"]
    legacy = summary["legacy_combined_error_units"]
    rel_met = bool(rel["mean_abs_sigma_pct"] is not None
                   and rel["mean_abs_mu_pct"] is not None
                   and rel["mean_abs_sigma_pct"] < REL_TOL_PCT
                   and rel["mean_abs_mu_pct"] < REL_TOL_PCT)
    rel_fwhm = summary["relative_to_fwhm_pct"]
    rel_fwhm_met = bool(rel_fwhm["mean_abs_sigma_pct"] is not None
                        and rel_fwhm["mean_abs_sigma_pct"] < REL_TOL_PCT)
    legacy_met = bool(legacy["mean_abs_sigma_sigma"] is not None
                      and legacy["mean_abs_mu_sigma"] is not None
                      and legacy["mean_abs_sigma_sigma"] < LEGACY_TOL
                      and legacy["mean_abs_mu_sigma"] < LEGACY_TOL)

    # Cross-check on W1's own seed set: confirms this replay reproduces W1 before
    # applying the new seed list.
    cross = {"old_seed_set": OLD_SEEDS, "performed": True}
    old_rows = [run_seed(s) for s in OLD_SEEDS]
    old_sum = summarize(old_rows)
    cross["recomputed"] = {
        "mean_abs_dmu_combined_err": old_sum["legacy_combined_error_units"]["mean_abs_mu_sigma"],
        "mean_abs_dsigma_combined_err": old_sum["legacy_combined_error_units"]["mean_abs_sigma_sigma"],
        "max_abs_dsigma_combined_err": old_sum["legacy_combined_error_units"]["sigma"]["max"],
        "max_abs_dsigma_seed": old_sum["legacy_combined_error_units"]["sigma"]["max_seed"],
        "mean_abs_dmu_pct": old_sum["relative_to_poisson_pct"]["mean_abs_mu_pct"],
        "mean_abs_dsigma_pct": old_sum["relative_to_poisson_pct"]["mean_abs_sigma_pct"],
        "mean_abs_dsigma_pct_fwhm_denominator": old_sum["relative_to_fwhm_pct"]["mean_abs_sigma_pct"],
    }
    if W1_JSON.exists():
        w1 = json.loads(W1_JSON.read_text(encoding="utf-8"))
        w1s = w1.get("summary", {})
        cross["w1_json"] = {
            "path": str(W1_JSON.relative_to(r"C:\Users\AhrixMarin\Desktop\otus_program")).replace("\\", "/"),
            "sha256": sha256(W1_JSON),
            "mean_dmu_over_sigma": w1s.get("mean_dmu_over_sigma"),
            "mean_dsigma_over_sigma": w1s.get("mean_dsigma_over_sigma"),
            "max_dsigma_over_sigma": w1s.get("max_dsigma_over_sigma"),
            "max_dsigma_seed": w1s.get("max_dsigma_seed"),
        }
        cross["delta_recomputed_minus_w1"] = {
            "mean_abs_dmu_combined_err": (
                None if w1s.get("mean_dmu_over_sigma") is None
                else cross["recomputed"]["mean_abs_dmu_combined_err"] - w1s["mean_dmu_over_sigma"]),
            "mean_abs_dsigma_combined_err": (
                None if w1s.get("mean_dsigma_over_sigma") is None
                else cross["recomputed"]["mean_abs_dsigma_combined_err"] - w1s["mean_dsigma_over_sigma"]),
            "max_abs_dsigma_combined_err": (
                None if w1s.get("max_dsigma_over_sigma") is None
                else cross["recomputed"]["max_abs_dsigma_combined_err"] - w1s["max_dsigma_over_sigma"]),
        }
        # Per-seed sigma values were stored by W1; mu values were not.
        w1rows = {int(r["seed"]): r for r in w1.get("rows", [])}
        diffs = []
        for r in old_rows:
            w = w1rows.get(r["seed"])
            if w is None:
                continue
            diffs.append(abs(r["sigma_poisson_gev"] - float(w["poisson_sigma"])))
            diffs.append(abs(r["sigma_pearson_gev"] - float(w["pearson_sigma"])))
        cross["max_abs_per_seed_sigma_value_diff_vs_w1"] = float(max(diffs)) if diffs else None
        cross["n_seeds_matched_vs_w1"] = len([r for r in old_rows if r["seed"] in w1rows])
    else:
        cross["w1_json"] = {"path": str(W1_JSON), "missing": True}

    elapsed = time.time() - t_start

    payload = {
        "task": "T8a-r3 Y1",
        "step": "Y1_estimator_property_relative_criterion",
        "generated_at_local": time.strftime("%Y-%m-%d %H:%M:%S"),
        "generated_at_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "runtime_s": round(elapsed, 3),
        "repo": head,
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "scipy": getattr(__import__("scipy"), "__version__", None),
            "platform": platform.platform(),
        },
        "provenance": {
            "task_book": "C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/task_book/OTUS_FASTSIM_T8a-r3_IDENTITY_LADDER_FOR_DEEPSEEK_2026-11-07.md",
            "task_book_sections": ["Y1", "R7'''", "R17"],
            "toy_source": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r2_w1_unit_test.py",
            "toy_source_sha256": sha256(TOY_SRC),
            "fit_module": "C:/Users/AhrixMarin/Desktop/otus_program/src/otus_fastsim/anchors/fit.py",
            "fit_module_sha256": sha256(FIT_PY),
            "w1_reference_json": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W1_unit_test.json",
            "notes": [
                "The toy, the fit functions and their keyword arguments are copied unchanged from W1; only the seed list changes (20261110..20261129 per R7''').",
                "Signs: delta = Pearson - Poisson; positive means the Pearson/weighted fit gave the larger value. The W1 JSON stored abs() values, so its per-seed rows cannot supply signs.",
                "R17 classifies W1-style Pearson-vs-Poisson bias tests as estimator-property tests: report only, non-blocking. 'blocked' is therefore false regardless of the outcome.",
                "The task book's |d sigma|/sigma leaves sigma undefined. Here the primary reading uses the fitted Voigt Gaussian width parameter (the quantity W1's Delta-sigma changes), giving mean 0.1113 %. Reading sigma as the physical Voigt FWHM (~4.39 GeV) gives 0.0304 %. The decision memo's 0.107 sigma -> 0.02 % arithmetic is consistent only with the FWHM scale: 0.107 x (combined error / fitted sigma ~ 0.97 %) = 0.104 %, while 0.107 x (combined error / FWHM ~ 0.26 %) = 0.028 %.",
            ],
        },
        "criteria": {
            "seed_set": SEEDS,
            "seed_set_rule": "20 seeds 20261110..20261129 (R7''' default seed 20261110, W1 seeds shifted by +1)",
            "toy": {
                "window": "z", "window_gev": list(af.WINDOWS["z"]),
                "line_shape": "VoigtFixedWidth(0.5 * NATURAL_WIDTH['z'])",
                "background": "exponential",
                "generator": {"amp": AMP, "bkg": BKG, "mu": MU_TRUTH,
                              "sigma": SIGMA_TRUTH, "decay": DECAY},
                "sampling": "np.random.default_rng(seed).poisson(model)",
                "fit_kwargs": dict(KW),
            },
            "relative": {
                "pre_registered": "mean over 20 seeds of |d sigma|/sigma and |d mu|/mu < 0.1 % (relative)",
                "threshold_pct": REL_TOL_PCT,
                "denominator": "Poisson-fit fitted value mu_poisson for |d mu|/mu; for |d sigma|/sigma the fitted Voigt Gaussian width parameter sigma_poisson (the quantity W1's Delta-sigma refers to)",
                "met": rel_met,
                "mean_abs_dsigma_pct": rel["mean_abs_sigma_pct"],
                "mean_abs_dmu_pct": rel["mean_abs_mu_pct"],
                "n_seeds_abs_sigma_below_0p1pct": rel["n_seeds_abs_sigma_below_0p1pct"],
            },
            "relative_physical_width_denominator": {
                "pre_registered": "same relative criterion with 'sigma' read as the physical line width (Voigt FWHM at the fitted sigma)",
                "threshold_pct": REL_TOL_PCT,
                "met": rel_fwhm_met,
                "mean_abs_dsigma_pct": rel_fwhm["mean_abs_sigma_pct"],
                "n_seeds_abs_sigma_below_0p1pct": rel_fwhm["n_seeds_abs_sigma_below_0p1pct"],
                "note": "recorded only to resolve the word 'sigma' in the task book; the decision memo's 0.107 sigma -> 0.02 % conversion implies this width scale, not the fitted parameter",
            },
            "legacy_combined_error_units": {
                "pre_registered": "mean over 20 seeds of |d sigma| and |d mu| in units of hypot(err_Poisson, err_Pearson) < 0.1",
                "threshold": LEGACY_TOL,
                "met": legacy_met,
                "mean_abs_dsigma_sigma": legacy["mean_abs_sigma_sigma"],
                "mean_abs_dmu_sigma": legacy["mean_abs_mu_sigma"],
            },
        },
        "rows": rows,
        "summary": summary,
        "criterion_denominator_ambiguity": {
            "issue": "the task book writes |d sigma|/sigma without defining sigma; the decision memo's arithmetic (0.107 sigma -> 0.02 % of the width) implies the physical line width (Voigt FWHM), while the project and W1 fit report the Gaussian width parameter sigma",
            "fitted_sigma_parameter_gev_nominal": SIGMA_TRUTH,
            "voigt_fwhm_gev_nominal": voigt_fwhm(SIGMA_TRUTH),
            "mean_abs_dsigma_pct_fitted_parameter_denominator": rel["mean_abs_sigma_pct"],
            "mean_abs_dsigma_pct_fwhm_denominator": rel_fwhm["mean_abs_sigma_pct"],
            "measured_relative_combined_error_pct": {
                "of_fitted_sigma": float(np.mean([100.0 * r["err_sigma_combined_gev"] / r["sigma_poisson_gev"] for r in rows])),
                "of_voigt_fwhm": float(np.mean([100.0 * r["err_sigma_combined_gev"] / r["fwhm_poisson_gev"] for r in rows])),
            },
            "memo_conversion_check": {
                "memo_claim": "0.107 sigma corresponds to 0.02 % of the width (docs/DECISION_MEMO_T8a-r2_FIG1_2026-11-07.md line 35)",
                "implied_by_fitted_sigma_denominator_pct": float(0.107 * np.mean([100.0 * r["err_sigma_combined_gev"] / r["sigma_poisson_gev"] for r in rows])),
                "implied_by_fwhm_denominator_pct": float(0.107 * np.mean([100.0 * r["err_sigma_combined_gev"] / r["fwhm_poisson_gev"] for r in rows])),
            },
            "conclusion": ("parameter denominator: criterion NOT met (%.6f %% > %.1f %%); "
                           "FWHM denominator: criterion met (%.6f %% < %.1f %%). Both numbers are reported; "
                           "no denominator was chosen post hoc and nothing else was changed."
                           % (rel["mean_abs_sigma_pct"], REL_TOL_PCT,
                              rel_fwhm["mean_abs_sigma_pct"], REL_TOL_PCT)),
        },
        "verdict": {
            "r17_class": "estimator-property (report only, non-blocking)",
            "non_blocking": True,
            "blocked": False,
            "relative_criterion_met_fitted_parameter_denominator": rel_met,
            "relative_criterion_met_fwhm_denominator": rel_fwhm_met,
            "legacy_criterion_met": legacy_met,
            "reason": (
                "relative (sigma = fitted parameter): mean |d sigma|/sigma = %.6f %% and mean |d mu|/mu = %.6f %% (threshold %.1f %%); "
                "relative (sigma = Voigt FWHM): mean |d sigma|/sigma = %.6f %%; "
                "legacy: mean |d sigma| = %.6f sigma and mean |d mu| = %.6f sigma (threshold %.1f sigma)"
                % (rel["mean_abs_sigma_pct"], rel["mean_abs_mu_pct"], REL_TOL_PCT,
                   rel_fwhm["mean_abs_sigma_pct"],
                   legacy["mean_abs_sigma_sigma"], legacy["mean_abs_mu_sigma"], LEGACY_TOL)),
            "note": ("Per T8a-r3 R17 a failed estimator-property criterion is reported and does not block; "
                     "no threshold, seed list, toy or fit setting was changed after seeing the result."),
        },
        "w1_reproduction_crosscheck": cross,
    }

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False, allow_nan=False),
                        encoding="utf-8")
    print(json.dumps({
        "out": str(out_path),
        "n_seeds": len(rows),
        "relative_met_fitted_parameter": rel_met,
        "relative_met_fwhm": rel_fwhm_met,
        "mean_abs_dsigma_pct": rel["mean_abs_sigma_pct"],
        "mean_abs_dmu_pct": rel["mean_abs_mu_pct"],
        "mean_abs_dsigma_pct_fwhm": rel_fwhm["mean_abs_sigma_pct"],
        "legacy_met": legacy_met,
        "mean_abs_dsigma_sigma": legacy["mean_abs_sigma_sigma"],
        "mean_abs_dmu_sigma": legacy["mean_abs_mu_sigma"],
        "max_abs_dsigma_sigma": legacy["sigma"]["max"],
        "max_abs_dsigma_seed": legacy["sigma"]["max_seed"],
        "all_converged": summary["all_fits_converged"],
        "w1_repro_delta_sigma": cross.get("delta_recomputed_minus_w1", {}).get("mean_abs_dsigma_combined_err"),
        "runtime_s": round(elapsed, 2),
    }, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())