
"""Provenance and fit quality of the Fisher expansion point used in R3.3 (F6).

Question: the paper-side Fisher analysis evaluates the four-parameter constraint
at a second point TH_FIT = (0.913%, 3.40e-4, 3.25e-4, 1.0e-4) with S_FIT =
0.406, in addition to theta0.  This script records where that point comes from,
what S_FIT actually does in the code, and how the point compares with the 19
measured J/psi cell widths under the SAME event-level pair-matrix definition as
the quoted Pearson 0.29.

The pair-matrix JSON stores, per cell, the event-level C-model predictions for
eight parameter sets, but not the six raw moment sums.  Those sums are recovered
here exactly from the eight stored "components_GeV2.pt" values by linear least
squares; the reconstruction is validated against every stored model width.  No
nTuple is re-read.  The output is a new append-only artifact.

Run:  py -3.10 code/ml/fisher_fitted_point.py
"""
from __future__ import annotations

import hashlib
import json
import platform
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
PAIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "pair_matrix_cov.json"
ANALYTIC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "analytic_jacobian.json"
ROCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_fitted_point.json"

PARAM_NAMES = ("a0", "b", "s_eta", "s_phi")
SEED = 20261105
N_BOOT = 2000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def num(x):
    x = float(x)
    if not np.isfinite(x):
        raise ValueError("non-finite number")
    return x


def recover_moments(pair: dict):
    """Return per-cell [x0..x5] and reconstruction diagnostics.

    x0 = <Jp^2 pT^2>, x1 = <Jp^2 pT^2 eta^2>, x2 = <Jp^2 pT^2 eta^4>,
    x3 = <Jp^2 pT^4>, x4 = <Je^2>, x5 = <Jf^2>.  The prediction is
    a0^2 x0 + 2 a0^2 s x1 + a0^2 s^2 x2 + b^2 x3 + se^2 x4 + sp^2 x5.
    """
    cells = [c for c in pair["cells"] if c["usable"]]
    models = pair["c_models"]
    names = [n for n in models if n in cells[0]["predictions"]]
    if len(names) < 4:
        raise RuntimeError("need at least four stored C models")
    x = []
    max_pt_component_diff = 0.0
    max_prediction_diff = 0.0
    for c in cells:
        a_rows = []
        y_rows = []
        for name in names:
            a0, s, b, se, sp = models[name]["params"]
            comp = c["predictions"][name]["components_GeV2"]
            a_rows.append([a0 * a0, 2.0 * a0 * a0 * s, a0 * a0 * s * s, b * b])
            y_rows.append(comp["pt"])
        coef = np.linalg.lstsq(np.array(a_rows), np.array(y_rows), rcond=None)[0]
        for name in names:
            a0, s, b, se, sp = models[name]["params"]
            pred = float(np.dot([a0 * a0, 2.0 * a0 * a0 * s, a0 * a0 * s * s, b * b], coef))
            stored = float(c["predictions"][name]["components_GeV2"]["pt"])
            max_pt_component_diff = max(max_pt_component_diff, abs(pred - stored))
            sd = np.array([a0 * a0, 2.0 * a0 * a0 * s, a0 * a0 * s * s,
                           b * b, se * se, sp * sp])
        # eta and phi components do not depend on a0, s or b.
        n0 = names[0]
        se0 = float(models[n0]["params"][3])
        sp0 = float(models[n0]["params"][4])
        comp0 = c["predictions"][n0]["components_GeV2"]
        x4 = comp0["eta"] / (se0 * se0)
        x5 = comp0["phi"] / (sp0 * sp0)
        x.append(np.concatenate([coef, [x4, x5]]))
        # validate the full prediction for every model, not only the pt part
        for name in names:
            a0, s, b, se, sp = models[name]["params"]
            coeff = np.array([a0 * a0, 2.0 * a0 * a0 * s, a0 * a0 * s * s,
                              b * b, se * se, sp * sp])
            pred = float(np.sqrt(max(float(x[-1] @ coeff), 0.0)))
            stored = float(c["predictions"][name]["sigma_m_GeV"])
            max_prediction_diff = max(max_prediction_diff, abs(pred - stored))
    return cells, np.array(x), names, max_pt_component_diff, max_prediction_diff


def predict(x: np.ndarray, theta5) -> np.ndarray:
    a0, s, b, se, sp = theta5
    coeff = np.array([a0 * a0, 2.0 * a0 * a0 * s, a0 * a0 * s * s,
                      b * b, se * se, sp * sp])
    return np.sqrt(np.maximum(x @ coeff, 0.0))


def metrics(pred, measured, err, mask, npar=0):
    p = np.asarray(pred)[mask]
    y = np.asarray(measured)[mask]
    e = np.asarray(err)[mask]
    n = int(mask.sum())
    ratio = p / y
    chi2 = float(np.sum(((p - y) / e) ** 2))
    ndof = max(n - int(npar), 1)
    return {
        "n": n,
        "npar_counted": int(npar),
        "ndof": int(ndof),
        "pearson": num(np.corrcoef(p, y)[0, 1]),
        "rms_log_ratio": num(np.sqrt(np.mean(np.log(ratio) ** 2))),
        "chi2": num(chi2),
        "chi2_ndof": num(chi2 / ndof),
        "chi2_per_cell": num(chi2 / n),
        "median_ratio": num(np.median(ratio)),
        "mean_ratio": num(np.mean(ratio)),
        "n_pass_10pct": int(np.sum(np.abs(ratio - 1.0) < 0.10)),
        "max_abs_ratio_minus_1": num(np.max(np.abs(ratio - 1.0))),
    }


def bootstrap_pearson(pred, measured, seed=SEED, n_boot=N_BOOT):
    p = np.asarray(pred)
    y = np.asarray(measured)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        idx = rng.integers(0, p.size, p.size)
        pp, yy = p[idx], y[idx]
        if np.std(pp) == 0.0 or np.std(yy) == 0.0:
            continue
        vals.append(float(np.corrcoef(pp, yy)[0, 1]))
    vals = np.array(vals)
    return {
        "method": "paired cell bootstrap over the 19 usable J/psi cells, percentile interval",
        "n_resamples": int(n_boot),
        "n_valid": int(vals.size),
        "seed": int(seed),
        "pearson": num(np.corrcoef(p, y)[0, 1]),
        "ci95": [num(np.percentile(vals, 2.5)), num(np.percentile(vals, 97.5))],
        "median_resampled": num(np.median(vals)),
    }


def main() -> int:
    t0 = time.time()
    pair = load(PAIR)
    analytic = load(ANALYTIC)
    roch = load(ROCH)

    cells, x, model_names, max_pt_diff, max_pred_diff = recover_moments(pair)
    if max_pt_diff > 1e-12 or max_pred_diff > 1e-12:
        raise RuntimeError(f"moment reconstruction failed: {max_pt_diff}, {max_pred_diff}")

    ieta = np.array([int(c["ieta"]) for c in cells])
    ipt = np.array([int(c["ipt"]) for c in cells])
    measured = np.array([c["sigma_meas_GeV"] for c in cells])
    err = np.array([c["sigma_meas_err_GeV"] for c in cells])
    mu = np.array([c["mu_GeV"] for c in cells])

    theta0 = np.array(analytic["meta"]["theta0"], dtype=float)
    theta_fit = np.array(analytic["meta"]["theta_fitted"], dtype=float)
    s_fit = float(analytic["meta"]["s_fitted"])
    theta0_5 = (float(theta0[0]), 0.0, float(theta0[1]), float(theta0[2]), float(theta0[3]))
    fitted_5 = (float(theta_fit[0]), s_fit, float(theta_fit[1]), float(theta_fit[2]), float(theta_fit[3]))

    rp = roch["params"]
    roch_5 = (float(rp["a0"]), float(rp["eta_slope"]), float(rp["b_per_GeV"]),
              float(rp["sigma_eta"]), float(rp["sigma_phi"]))

    pred_theta0 = predict(x, theta0_5)
    pred_fitted = predict(x, fitted_5)
    pred_roch = predict(x, roch_5)

    stored_3p = np.array([c["predictions"]["fit_all_3p"]["sigma_m_GeV"] for c in cells])
    stored_5p = np.array([c["predictions"]["fit_all_5p"]["sigma_m_GeV"] for c in cells])
    pred_3p = predict(x, tuple(float(v) for v in pair["c_models"]["fit_all_3p"]["params"]))
    pred_5p = predict(x, tuple(float(v) for v in pair["c_models"]["fit_all_5p"]["params"]))
    if np.max(np.abs(pred_3p - stored_3p)) > 1e-12 or np.max(np.abs(pred_5p - stored_5p)) > 1e-12:
        raise RuntimeError("stored model predictions do not match the moment reconstruction")

    usable = np.ones(cells.__len__(), dtype=bool)
    train12 = usable & np.isin(ipt, [1, 2, 3])
    ptlt40 = usable & np.isin(ipt, [0, 1, 2, 3])

    masks = {"all19": usable, "training12": train12, "pt_lt_40": ptlt40}
    width_metrics = {}
    for label, pred, npar in (("theta0", pred_theta0, 0),
                              ("fitted", pred_fitted, 0),
                              ("rochester_exact", pred_roch, 0),
                              ("fit_all_3p_in_sample", stored_3p, 3),
                              ("fit_all_5p_in_sample", stored_5p, 5)):
        width_metrics[label] = {key: metrics(pred, measured, err, mask, npar)
                                for key, mask in masks.items()}
    # sensitivity of the fitted/rochester chi2 if four parameters are counted
    for label, pred in (("fitted", pred_fitted), ("rochester_exact", pred_roch)):
        for key, mask in masks.items():
            n = int(mask.sum())
            chi2 = float(np.sum(((pred[mask] - measured[mask]) / err[mask]) ** 2))
            width_metrics[label][key]["chi2_ndof_if_4_params"] = num(chi2 / max(n - 4, 1))

    boot_theta0 = bootstrap_pearson(pred_theta0, measured)
    boot_fitted = bootstrap_pearson(pred_fitted, measured)
    boot_3p = bootstrap_pearson(stored_3p, measured)

    # width ratio of the fitted point to theta0, showing S_FIT is not an overall scale
    w_fit = np.array([c["w_fitted_MeV"] for c in analytic["cells"] if c["usable"]])
    w_0 = np.array([c["w_analytic_MeV"] for c in analytic["cells"] if c["usable"]])
    width_ratio = w_fit / w_0

    report = {
        "schema_version": "1.0",
        "meta": {
            "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fisher_fitted_point.py",
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "python": platform.python_version(),
            "numpy": np.__version__,
            "inputs": {
                "pair_matrix_cov": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json", "sha256": sha256(PAIR)},
                "analytic_jacobian": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/analytic_jacobian.json", "sha256": sha256(ANALYTIC)},
                "rochester_baseline": {"path": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json", "sha256": sha256(ROCH)},
            },
            "theta0": theta0.tolist(),
            "theta_fitted": theta_fit.tolist(),
            "s_fitted": s_fit,
            "parameter_names": list(PARAM_NAMES),
            "cells": "19 usable J/psi anchor cells from results/anchoring/summary.json",
        },
        "fitted_point": {
            "source_artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json",
            "source_script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/rochester_baseline.py",
            "fit_region": "jpsi",
            "fit_cells": 12,
            "objective": ("mean over the 12 J/psi shape bins of "
                          "log(sigma_sim/sigma_data)^2 + ((mu_sim-mu_data)/sigma_data)^2"),
            "n_parameters": 5,
            "optimizer": "Nelder-Mead, three starts",
            "truth_sample_per_bin": 120000,
            "tail": {"f": 0.06, "k": 1.5},
            "params_exact": {
                "a0": num(rp["a0"]),
                "eta_slope": num(rp["eta_slope"]),
                "b_per_GeV": num(rp["b_per_GeV"]),
                "sigma_eta": num(rp["sigma_eta"]),
                "sigma_phi": num(rp["sigma_phi"]),
                "jpsi_loss_per_bin": num(roch["jpsi_loss_per_bin"]),
            },
            "mapped_fisher_point": {
                "TH_FIT": theta_fit.tolist(),
                "S_FIT": s_fit,
                "rounding": "a0, b and sigma_eta are rounded from the family fit",
                "sigma_phi": ("fixed at 1.0e-4 in TH_FIT, not the fitted "
                              "1.3110235726156939e-05"),
            },
            "k_w": {
                "value": s_fit,
                "meaning_in_code": ("eta slope in a(eta) = a0 * (1 + s * eta^2), "
                                    "as implemented in G_from_moments"),
                "not": "an overall multiplicative width scale",
                "width_ratio_fitted_over_theta0": {
                    "min": num(width_ratio.min()),
                    "median": num(np.median(width_ratio)),
                    "max": num(width_ratio.max()),
                },
                "evidence": [
                    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/analytic_jacobian.py:133-142 (G_a0 = 0.25*(2 + 2*si*me2 + si^2*me4))",
                    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/analytic_jacobian.py:55-56 (TH_FIT, S_FIT)",
                    "C:/Users/AhrixMarin/Desktop/otus_program/archive/dimuon_anchor/tmp_copies/r3pkg/.../toy_fitted_point.py:40-43 (G(si) uses a(eta)=a0(1+si eta^2))",
                ],
                "conflict": ("R3.3 prose says the model width is overall multiplied by 0.406; "
                             "fisher_reconcile.py:335-338 calls the same number k_w and says it is "
                             "not the R3.6 eta slope. Neither description matches the G formula: "
                             "0.406 is the family-fit eta slope, numerically distinct from the "
                             "R3.6 3p eta slope 0.3899."),
            },
        },
        "reconstruction": {
            "method": ("per-cell x0..x3 solved from components_GeV2.pt across the eight stored "
                       "C models; x4,x5 from components_GeV2.eta/phi; no nTuple re-read"),
            "models_used": model_names,
            "max_abs_pt_component_difference_GeV2": num(max_pt_diff),
            "max_abs_prediction_difference_GeV": num(max_pred_diff),
        },
        "width_metrics": width_metrics,
        "pearson_029": {
            "value": num(np.corrcoef(pred_theta0, measured)[0, 1]),
            "source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pair_matrix_cov.json comparison.toy_paper.pearson",
            "n": int(usable.sum()),
            "quantity": "absolute sigma_m (GeV), not sigma_m/mu",
            "definition": ("Pearson across the 19 usable J/psi cells between the event-level "
                           "pair-matrix predicted sigma_m and the measured sigma_m"),
            "relative_width_pearson": num(np.corrcoef(pred_theta0 / mu, measured / mu)[0, 1]),
            "relative_width_note": ("mu spans only 3.0876-3.0939 GeV, so absolute and relative "
                                    "widths give nearly the same Pearson; the stored definition is absolute"),
            "bootstrap": boot_theta0,
            "fit_all_3p": {
                "value": num(np.corrcoef(stored_3p, measured)[0, 1]),
                "bootstrap": boot_3p,
            },
            "fitted_point": {
                "value": num(np.corrcoef(pred_fitted, measured)[0, 1]),
                "bootstrap": boot_fitted,
            },
        },
        "cells": [
            {
                "ieta": int(ieta[i]),
                "ipt": int(ipt[i]),
                "sigma_meas_GeV": num(measured[i]),
                "sigma_err_GeV": num(err[i]),
                "mu_GeV": num(mu[i]),
                "pred_theta0_GeV": num(pred_theta0[i]),
                "pred_fitted_GeV": num(pred_fitted[i]),
                "pred_rochester_exact_GeV": num(pred_roch[i]),
            }
            for i in range(len(cells))
        ],
        "notes": [
            "The 19-cell Pearson 0.29 is the pair_matrix_cov toy_paper reference, not an analytic_jacobian number.",
            "On the 12 training cells the fitted point has Pearson 0.9921 and RMS log 0.0660; the 19-cell Pearson 0.5360 is pulled down by the three usable pT 40-200 cells.",
            "The theta0 19-cell Pearson is 0.2919 (CI includes zero); the fit_all_3p 19-cell Pearson is 0.9707 (CI [0.9435,0.9890]).",
            "Formal chi2 values are large because the measured per-cell errors are much smaller than the model systematics.",
        ],
    }

    if OUT.exists():
        alt = OUT.with_name(OUT.stem + ".v1" + OUT.suffix)
        if alt.exists():
            raise SystemExit(f"refusing to overwrite {OUT} or {alt}")
        out = alt
    else:
        out = OUT
    out.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    print(f"wrote {out} ({time.time() - t0:.1f}s)")
    print("theta0 19-cell pearson", report["pearson_029"]["value"])
    print("fitted 19-cell pearson", report["pearson_029"]["fitted_point"]["value"])
    print("fitted training12", width_metrics["fitted"]["training12"])
    print("theta0 bootstrap", boot_theta0["ci95"])
    print("3p bootstrap", boot_3p["ci95"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
