# -*- coding: utf-8 -*-
"""T8a-r V2: free-Crystal-Ball shape from the fsr_v2 simulation, then the
12-cell data anchor tables for J/psi and psi(2S).

Simulation side (V2): fsr_v2 biased sample -> gen muons after FSR -> one B0
copy -> acceptance (pT>3.5, |eta|<2.4) -> 12 onia cells merged -> free Crystal
Ball fit (alpha, n free) with the V4 weighted Pearson objective.  If a
parameter hits a bound or an error is NaN the pre-registered fallback applies:
n is fixed to the Upsilon(1S) value 29.853843142828072 and only alpha is free.
If the fallback still degenerates the state stays BLOCKED.

Data side (U4 repeat): the same 12 cells on the 2012 data, Crystal Ball with
alpha/n fixed from the simulation, quadratic background, binned Poisson
deviance, nominal window plus the window narrowed by 10% on both sides.

Writes work/anchors/anchors_v2_{jpsi,psi2s}.csv and
verify/T8a-r/V2_alpha_n.json.

Usage:
    python code/t8a_r_v2_fit.py [--sigma-lo 0.001] [--sigma-hi 0.2]
                                [--states jpsi,psi2s] [--no-data]
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT / "repo"
if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from otus_fastsim.anchors import cells as grid  # noqa: E402
from otus_fastsim.anchors import fit as af  # noqa: E402

SHAPE_NPZ = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r_v2") / "v2_shape_%s.npz"
SHAPE_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r_v2") / "v2_shape_%s.json"
DATA_HIST = Path(r"D:\otus_program_data\otus_fastsim\anchors") / "data_hist_v2.npz"
OUT_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r" / "V2_alpha_n.json"
OUT_DIR = Path(r"D:\otus_program_data\otus_fastsim\anchors")

# fallback value fixed by the task book (T8a-r V2), do not change
N_FALLBACK = 29.853843142828072
SIGMA0_STARTS = (0.02, 0.05, 0.10, 0.20)
ALPHA0_STARTS = (1.2, 2.5)
NARROW_FRACTION = 0.10
N_EFF_TARGET = 2000.0
DEFAULT_SIGMA_BOUNDS = (0.05, 5.0)  # fit.py module default (Z scale)


def _finite_all(arr) -> bool:
    return bool(np.all(np.isfinite(np.asarray(arr, dtype=np.float64))))


def _fit_dict(names, params, errors, chi2, ndf, converged, at_bound, objective,
              nll, extra) -> dict:
    params = np.asarray(params, dtype=np.float64)
    errors = np.asarray(errors, dtype=np.float64)
    return {
        "params": {k: float(v) for k, v in zip(names, params)},
        "errors": {k: float(v) for k, v in zip(names, errors)},
        "chi2": float(chi2),
        "ndf": int(ndf),
        "chi2_ndf": float(chi2 / ndf) if ndf > 0 else float("nan"),
        "nll": float(nll),
        "objective": float(objective),
        "converged": bool(converged),
        "at_bound": [str(k) for k, v in at_bound.items() if v],
        "errors_finite": _finite_all(errors),
        **extra,
    }


def default_bounds_attempt(counts, sumw2, region) -> dict:
    """Reproduce fit.py's default-bounds call (sigma_bounds 0.05-5.0, sigma0 0.05)."""
    res = af.fit_free_crystal_ball(counts, region, sumw2=sumw2)
    return _fit_dict(
        res.names, res.params, res.errors, res.chi2, res.ndf,
        res.converged, res.at_bound, res.objective, res.nll,
        {"kind": res.kind, "statistic": res.extra.get("statistic"),
         "weight_scale": float(res.extra.get("weight_scale", float("nan"))),
         "sigma_bounds": [float(b) for b in DEFAULT_SIGMA_BOUNDS],
         "sigma0": 0.05, "note": "fit.py default call, single start"})


def _sanitize(obj):
    """Replace non-finite floats by None so the JSON is strict."""
    if isinstance(obj, dict):
        return {k: _sanitize(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    return obj


def fit_fixed_n(counts, sumw2, region, n_fix=N_FALLBACK,
                sigma_bounds=(0.001, 0.2), sigma0s=(0.02, 0.05, 0.10),
                alpha0s=ALPHA0_STARTS, maxiter=40000):
    """Free-alpha Crystal Ball with n fixed to n_fix (V2 fallback)."""
    lo, hi, width = af.WINDOWS[region]
    x = af.bin_centers(lo, hi, width)
    counts = np.asarray(counts, dtype=np.float64)
    vs = np.asarray(sumw2, dtype=np.float64)
    xs, ys = x, counts
    x0 = float(np.mean(xs))
    bkg = af.QuadraticBackground(x0)

    def shape(xx, mu, sigma, alpha):
        return af.CrystalBall(alpha, n_fix, af.MASSES[region])(xx, mu, sigma)

    def model(p):
        return (p[0] * shape(xs, p[1], p[2], p[3])
                + bkg(xs, p[4], p[5], p[6]))

    A0, mu0, base = af._initial_peak(xs, ys)
    lo_b = [0.0, lo, sigma_bounds[0], 0.3, 0.0, -np.inf, -np.inf]
    hi_b = [np.inf, hi, sigma_bounds[1], 5.0, np.inf, np.inf, np.inf]
    bounds = list(zip(lo_b, hi_b))
    names = ["A", "mu", "sigma", "alpha", "b0", "b1", "b2"]

    objective, weight_scale, objective_kind = af._weighted_objective(
        ys, vs, model, "pearson")

    best = None
    for s0 in sigma0s:
        for a0 in alpha0s:
            p0 = [A0, mu0, float(s0), float(a0), base, 0.0, 0.0]
            res = af._minimise(objective, p0, bounds, maxiter)
            p = np.asarray(res.x, dtype=np.float64)
            fun = float(objective(p))
            if best is None or (math.isfinite(fun) and fun < best[0]):
                best = (fun, res)
    fun, res = best
    p = np.asarray(res.x, dtype=np.float64)
    ndf = int(np.count_nonzero(vs > 0) - p.size)
    mu_model = np.maximum(model(p), 1e-12)
    return _fit_dict(
        names, p, af._hessian_errors(objective, p), objective(p), ndf,
        bool(res.success), af._bound_flags(p, bounds), fun,
        af.poisson_deviance(ys, mu_model),
        {"kind": "fixed_n_cb_weighted", "n_fixed": float(n_fix),
         "statistic": "pearson", "weight_scale": float(weight_scale),
         "objective_kind": objective_kind, "window": [float(lo), float(hi)],
         "n_bins": int(xs.size), "sigma_bounds": [float(b) for b in sigma_bounds],
         "p0_grid": {"sigma0": list(sigma0s), "alpha0": list(alpha0s)}})


def free_fit(counts, sumw2, region, sigma_bounds) -> dict:
    res = af.multi_start(af.fit_free_crystal_ball, counts, region,
                         sumw2=sumw2, sigma_bounds=sigma_bounds,
                         sigma0s=SIGMA0_STARTS)
    return _fit_dict(
        res.names, res.params, res.errors, res.chi2, res.ndf,
        res.converged, res.at_bound, res.objective, res.nll,
        {"kind": res.kind, "statistic": res.extra.get("statistic"),
         "weight_scale": float(res.extra.get("weight_scale", float("nan"))),
         "objective_kind": res.extra.get("objective"),
         "window": list(res.extra.get("window", [])),
         "n_bins": int(res.extra.get("n_bins", 0)),
         "sigma_bounds": [float(b) for b in sigma_bounds],
         "sigma0_starts": list(SIGMA0_STARTS),
         "sigma0_best": float(res.extra.get("sigma0_best", float("nan"))),
         "message": res.extra.get("message")})


def narrow_range(region: str, fraction: float = NARROW_FRACTION):
    lo, hi, _ = af.WINDOWS[region]
    cut = fraction * (hi - lo)
    return (lo + cut, hi - cut)


def fit_data_cells(region: str, hist: np.ndarray, alpha: float, n: float) -> dict:
    cells = {}
    rows = []
    stability = {}
    for (ieta, ipt) in grid.ONIA_CELLS:
        idx = int(grid.cell_index(ieta, ipt))
        label = grid.cell_label(ieta, ipt)
        counts = hist[idx]
        n_win = float(counts.sum())
        entry = {"ieta": ieta, "ipt": ipt, "n_window": n_win}
        if n_win < 500:
            entry.update({"converged": False, "at_bound": [],
                          "usable": False, "reason": "n_window<500"})
            cells[label] = entry
            continue
        try:
            res = af.fit_poisson_data(counts, region, alpha=alpha, n=n,
                                      background="quadratic")
            narrow = af.fit_poisson_data(counts, region, alpha=alpha, n=n,
                                         background="quadratic",
                                         fit_range=narrow_range(region))
            atb = [k for k, v in res.at_bound.items() if v]
            entry.update({
                "converged": res.converged,
                "at_bound": atb,
                "nominal": res.as_dict(),
                "narrow": narrow.as_dict(),
                "usable": bool(res.converged and not atb
                               and np.all(np.isfinite(res.errors))),
                "usable_note": ("converged and no parameter at a bound and "
                                "finite mu/sigma errors"),
            })
            p = dict(zip(res.names, res.params))
            e = dict(zip(res.names, res.errors))
            rows.append({
                "region": region, "cell": label, "ieta": ieta, "ipt": ipt,
                "n_window": n_win,
                "mu_MeV": p["mu"] * 1e3, "mu_err_MeV": e["mu"] * 1e3,
                "sigma_MeV": p["sigma"] * 1e3,
                "sigma_err_MeV": e["sigma"] * 1e3,
                "chi2_ndf": res.chi2_ndf, "converged": res.converged,
                "at_bound": ";".join(k for k, v in res.at_bound.items() if v),
            })
            stability[label] = {
                "d_mu_MeV": (narrow.params[1] - res.params[1]) * 1e3,
                "d_sigma_MeV": (narrow.params[2] - res.params[2]) * 1e3,
                "d_mu_over_sigma_MeV": ((narrow.params[1] - res.params[1])
                                        / max(res.params[2], 1e-12)) * 1e3,
                "narrow_converged": narrow.converged,
            }
        except Exception as exc:  # noqa: BLE001 - recorded, not swallowed
            entry.update({"converged": False, "usable": False,
                          "error": "%s: %s" % (type(exc).__name__, exc)})
        cells[label] = entry
        if entry.get("converged"):
            pn = entry["nominal"]["params"]
            print("%-6s %-6s n=%9.0f -> mu=%.4f sig=%.4f chi2/ndf=%.2f"
                  % (region, label, n_win, pn["mu"] * 1e3,
                     pn["sigma"] * 1e3, entry["nominal"]["chi2_ndf"]))
        else:
            print("%-6s %-6s n=%9.0f -> %s"
                  % (region, label, n_win,
                     entry.get("error", entry.get("reason"))))
    return {"cells": cells, "rows": rows, "stability": stability}


def write_csv(path: Path, rows: list) -> None:
    cols = ["cell", "ieta", "ipt", "n_window", "mu_MeV", "mu_err_MeV",
            "sigma_MeV", "sigma_err_MeV", "chi2_ndf", "converged", "at_bound"]
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in cols})


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--sigma-lo", type=float, default=0.001)
    ap.add_argument("--sigma-hi", type=float, default=0.2)
    ap.add_argument("--states", default="jpsi,psi2s")
    ap.add_argument("--out-json", default=str(OUT_JSON))
    ap.add_argument("--out-dir", default=str(OUT_DIR))
    ap.add_argument("--data-hist", default=str(DATA_HIST))
    ap.add_argument("--no-data", action="store_true",
                    help="only the simulation-side shape fits")
    args = ap.parse_args(argv)

    sigma_bounds = (float(args.sigma_lo), float(args.sigma_hi))
    states = [s.strip() for s in args.states.split(",") if s.strip()]
    t0 = time.time()

    payload = {
        "task": "T8a-r V2",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "estimator": {
            "simulation_side": ("free Crystal Ball (alpha, n free) + quadratic "
                                "background; V4 weighted Pearson chi2 on the "
                                "sum(w) histogram, per-bin variance "
                                "scale*max(mu,1e-6*max|mu|), scale=sum(w^2)/sum(w); "
                                "bins with sumw2==0 dropped"),
            "data_side": ("Crystal Ball with alpha/n fixed from the simulation + "
                          "quadratic background; binned Poisson deviance on the "
                          "data counts"),
            "sigma_bounds_note": (
                "The task book V2 specifies a free Crystal Ball and the fallback "
                "rule but no parameter bounds. fit.py's module default "
                "sigma_bounds=(0.05,5.0) GeV is scaled for the Z (it pins the "
                "onia width at the 50 MeV floor); V2 uses the onia-scale bounds "
                "in settings.sigma_bounds_GeV instead. This is a numerical "
                "setting approved by the Lead (not a task-book requirement): "
                "only the bounds and the optimiser start change, the objective "
                "(V4 weighted Pearson) is unchanged. The default-bounds attempt "
                "is recorded per state in states.<state>.default_sigma_bounds_attempt "
                "and summarised in settings.default_bounds_attempt."),
        },
        "settings": {
            "sigma_bounds_GeV": [float(sigma_bounds[0]), float(sigma_bounds[1])],
            "sigma0_starts": list(SIGMA0_STARTS),
            "n_fix_fallback": float(N_FALLBACK),
            "narrow_fraction": float(NARROW_FRACTION),
            "n_eff_target": float(N_EFF_TARGET),
            "fit_window": "full region window (af.WINDOWS)",
            "seed_note": ("V2 shape histograms built by code/t8a_r_v2_hist.py with "
                          "seed 20261108 (R7' default; task book fixes no seed)"),
        },
        "states": {},
        "data_tables": {},
        "blocked_states": [],
    }

    data = None if args.no_data else np.load(args.data_hist)

    for state in states:
        region = state
        print("== %s: simulation-side free Crystal Ball" % state)
        shape_npz = Path(str(SHAPE_NPZ) % state)
        shape_json = Path(str(SHAPE_JSON) % state)
        z = np.load(shape_npz)
        info = json.loads(shape_json.read_text(encoding="utf-8"))
        counts, sumw2 = z["counts"], z["sumw2"]
        wall0 = time.time()

        primary = free_fit(counts, sumw2, region, sigma_bounds)
        default_attempt = default_bounds_attempt(counts, sumw2, region)
        n_eff = float(info["n_eff_within_window"])
        passed_neff = bool(n_eff >= N_EFF_TARGET)
        block = {
            "region": region,
            "sample": {
                "path": info["source"]["path"],
                "n_rows": int(info["source"]["n_rows"]),
                "sumw": float(info["source"]["sumw"]),
                "source_json": str(shape_json),
                "npz": str(shape_npz),
            },
            "acceptance": {
                "n_os": int(info["n_os"]),
                "rng_seed": int(info["rng_seed"]),
                "window": [float(v) for v in info["window"]],
                "bin_width": float(info["bin_width"]),
                "n_bins": int(info["n_bins"]),
                "n_accepted_within_window": float(info["n_accepted_within_window"]),
                "sumw_within_window": float(info["sumw_within_window"]),
                "sumw2_within_window": float(info["sumw2_within_window"]),
                "n_eff_within_window": n_eff,
                "n_eff_target": float(N_EFF_TARGET),
                "n_eff_pass": passed_neff,
                "per_cell": info.get("per_cell_neff"),
            },
            "free_fit": primary,
            "default_sigma_bounds_attempt": {
                "result": default_attempt,
                "degenerate": bool(default_attempt["at_bound"]
                                   or not default_attempt["errors_finite"]),
                "note": ("fit.py module default sigma_bounds=(0.05,5.0) GeV; "
                         "kept here only as a record, not used for V2"),
            },
        }
        if not passed_neff:
            block.update({"status": "BLOCKED", "reason": "n_eff<2000"})
            payload["blocked_states"].append(state)
            payload["states"][state] = block
            print("%s: BLOCKED n_eff=%.1f < %.0f" % (state, n_eff, N_EFF_TARGET))
            continue

        at_bound = list(primary["at_bound"])
        errors_finite = bool(primary["errors_finite"])
        fallback_reason = None
        if at_bound or not errors_finite:
            bits = []
            if at_bound:
                bits.append("parameter at bound: " + ",".join(at_bound))
            if not errors_finite:
                bits.append("Hessian errors contain NaN")
            fallback_reason = "; ".join(bits)
        block["fallback_trigger"] = fallback_reason
        block["fallback_used"] = bool(fallback_reason)

        final = {"alpha": primary["params"]["alpha"],
                 "alpha_err": primary["errors"]["alpha"],
                 "n": primary["params"]["n"],
                 "n_err": primary["errors"]["n"],
                 "mu": primary["params"]["mu"],
                 "sigma": primary["params"]["sigma"],
                 "source": "primary"}
        if fallback_reason:
            print("   fallback -> %s" % fallback_reason)
            fb = fit_fixed_n(counts, sumw2, region, n_fix=N_FALLBACK,
                             sigma_bounds=sigma_bounds)
            block["fallback_fit"] = fb
            if fb["at_bound"] or not fb["errors_finite"]:
                block.update({"status": "BLOCKED",
                              "reason": "fallback still degenerate: at_bound=%s "
                                        "errors_finite=%s"
                                        % (fb["at_bound"], fb["errors_finite"])})
                payload["blocked_states"].append(state)
                payload["states"][state] = block
                print("%s: BLOCKED (fallback degenerate)" % state)
                continue
            final = {"alpha": fb["params"]["alpha"],
                     "alpha_err": fb["errors"]["alpha"],
                     "n": float(N_FALLBACK), "n_err": float("nan"),
                     "mu": fb["params"]["mu"], "sigma": fb["params"]["sigma"],
                     "source": "fallback_fixed_n"}
        block["final"] = final
        block["status"] = "OK"
        block["wall_s"] = time.time() - wall0

        if data is not None:
            hist = data["hist_%s" % region]
            print("== %s: data-side 12 cells (alpha=%.6f n=%.6f from %s)"
                  % (state, final["alpha"], final["n"], final["source"]))
            tbl = fit_data_cells(region, hist, final["alpha"], final["n"])
            rows = tbl["rows"]
            path = Path(args.out_dir) / ("anchors_v2_%s.csv" % region)
            write_csv(path, rows)
            fitted = [lab for lab, e in tbl["cells"].items() if e.get("converged")]
            atb = {lab: e["at_bound"] for lab, e in tbl["cells"].items()
                   if e.get("at_bound")}
            payload["data_tables"][state] = {
                "csv": str(path),
                "cells": tbl["cells"],
                "stability": tbl["stability"],
                "n_cells": len(tbl["cells"]),
                "n_fitted": len(fitted),
                "n_skipped": len(tbl["cells"]) - len(fitted),
                "at_bound_cells": atb,
            }
            print("wrote %s (%d/%d cells fitted)"
                  % (path, len(fitted), len(tbl["cells"])))
        payload["states"][state] = block

    payload["settings"]["default_bounds_attempt"] = {
        st: {
            "sigma_bounds_GeV": list(DEFAULT_SIGMA_BOUNDS),
            "params": blk["default_sigma_bounds_attempt"]["result"]["params"],
            "errors": blk["default_sigma_bounds_attempt"]["result"]["errors"],
            "chi2_ndf": blk["default_sigma_bounds_attempt"]["result"]["chi2_ndf"],
            "at_bound": blk["default_sigma_bounds_attempt"]["result"]["at_bound"],
            "errors_finite": blk["default_sigma_bounds_attempt"]["result"]["errors_finite"],
            "degenerate": blk["default_sigma_bounds_attempt"]["degenerate"],
        }
        for st, blk in payload["states"].items()
        if "default_sigma_bounds_attempt" in blk
    }
    payload["settings"]["default_bounds_consequence"] = (
        "With the module default bounds both states hit a parameter bound "
        "(J/psi sigma at the 0.05 GeV floor, psi(2S) sigma at the floor and "
        "alpha at the 5.0 ceiling); the J/psi still qualifies for the fallback, "
        "but the psi(2S) fallback then pushes alpha to its ceiling and would "
        "have to stay BLOCKED under the task-book rule. Hence the onia-scale "
        "bounds, not the module default, are used for the V2 shape fit.")
    for st, blk in payload["states"].items():
        fin = blk.get("final")
        if fin and fin.get("n_err") is not None and fin["n"]:
            fin["n_rel_err"] = float(fin["n_err"] / abs(fin["n"]))
    payload["wall_s"] = time.time() - t0
    out = Path(args.out_json)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(_sanitize(payload), indent=2, allow_nan=False),
                   encoding="utf-8")
    print("wall %.1f s -> %s" % (payload["wall_s"], out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
