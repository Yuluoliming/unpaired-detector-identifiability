"""Aggregate the FSR-dressed truth study.

Reads the FSR kernel, the histogram closure and soft-estimator rerun, the
five-parameter refit, the peak-shift study, and the Fisher re-evaluation at
the shifted point; writes one JSON record.  All inputs are produced with
new flags, so the delivered chain is unchanged.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ML = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
REGIONS = ("jpsi", "psi2s", "ups1s")
PARAM_NAMES = ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")


def load(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def q_at(kernel_region, q):
    grid = np.asarray(kernel_region["quantile_grid"], dtype=float)
    x = np.asarray(kernel_region["x"], dtype=float)
    if grid.size != x.size:
        raise ValueError("quantile grid and x differ in length")
    return float(np.interp(q, grid, x))


def kernel_summary(path):
    data = load(path)
    out = {
        "path": str(path),
        "sha256": sha256(path),
        "raw_csv": data.get("raw_csv"),
        "raw_csv_sha256": data.get("raw_csv_sha256"),
        "sample": data.get("sample"),
        "generator": data.get("generator"),
        "regions": {},
    }
    for region, entry in data["regions"].items():
        indep = entry.get("independence", {})
        out["regions"][region] = {
            "n_events": entry["n_events"],
            "n_muons": entry["n_muons"],
            "invalid_x": entry.get("invalid_x"),
            "p1": q_at(entry, 0.01),
            "p5": q_at(entry, 0.05),
            "p50": q_at(entry, 0.50),
            "p95": q_at(entry, 0.95),
            "p99": q_at(entry, 0.99),
            "independence": {
                "bins": indep.get("bins", []),
                "median_range": indep.get("median_range"),
                "p5_range": indep.get("p5_range"),
                "p5_cis_overlap": indep.get("p5_cis_overlap"),
            },
        }
    return out


def closure_rows(doc):
    rows = {}
    for region in REGIONS:
        for row in doc["regions"][region]["rows"]:
            rows[(region, row["ieta"], row["ipt"])] = row
    return rows


def closure_summary(base_path, fsr_path):
    base = load(base_path)
    fsr = load(fsr_path)
    out = {
        "baseline": str(base_path),
        "fsr": str(fsr_path),
        "overall": {},
        "regions": {},
    }
    for key, doc in (("baseline", base), ("fsr", fsr)):
        out["overall"][key] = {
            "n_pass": doc.get("overall_primary", {}).get("n_pass"),
            "n": doc.get("overall_primary", {}).get("n_bins"),
            "pass_fraction": doc.get("overall_primary", {}).get("pass_fraction"),
        }
    for region in REGIONS:
        out["regions"][region] = {}
        for key, doc in (("baseline", base), ("fsr", fsr)):
            entry = doc["regions"][region]
            out["regions"][region][key] = {
                "n_bins": entry.get("n_bins"),
                "n_pass": entry.get("n_pass"),
                "median_ratio": entry.get("median_ratio"),
            }
    base_rows = closure_rows(base)
    fsr_rows = closure_rows(fsr)
    per_slice = []
    for key in sorted(set(base_rows) & set(fsr_rows)):
        b = base_rows[key]
        f = fsr_rows[key]
        per_slice.append({
            "region": key[0],
            "ieta": key[1],
            "ipt": key[2],
            "ratio_base": b.get("ratio"),
            "ratio_fsr": f.get("ratio"),
            "delta_ratio": (f.get("ratio") - b.get("ratio")) if (f.get("ratio") is not None and b.get("ratio") is not None) else None,
        })
    out["per_slice"] = per_slice
    for region in REGIONS:
        vals = [r["delta_ratio"] for r in per_slice if r["region"] == region and r["delta_ratio"] is not None]
        out["regions"][region]["n_slices"] = len(vals)
        out["regions"][region]["median_delta_ratio"] = float(np.median(vals)) if vals else None
        out["regions"][region]["n_up"] = int(sum(v > 0 for v in vals))
        out["regions"][region]["n_down"] = int(sum(v < 0 for v in vals))
    return out


def soft_summary(base_path, fsr_path):
    base = load(base_path)
    fsr = load(fsr_path)
    out = {
        "baseline": str(base_path),
        "fsr": str(fsr_path),
        "closure": {},
        "closure_by_region": {},
        "benchmark_table": {},
    }
    for key in ("ratio_fit_fit", "ratio_soft_fit"):
        out["closure"][key] = {
            "baseline": base["closure"][key],
            "fsr": fsr["closure"][key],
            "delta_n_pass": fsr["closure"][key]["n_pass"] - base["closure"][key]["n_pass"],
            "delta_median_ratio": fsr["closure"][key]["median_ratio"] - base["closure"][key]["median_ratio"],
        }
    for region in REGIONS:
        out["closure_by_region"][region] = {}
        for key in ("ratio_fit_fit", "ratio_soft_fit"):
            out["closure_by_region"][region][key] = {
                "baseline": base["closure_by_region"][region][key],
                "fsr": fsr["closure_by_region"][region][key],
            }
    for family in ("family", "network_soft", "network_old"):
        b = base.get("benchmark_table", {}).get(family)
        f = fsr.get("benchmark_table", {}).get(family)
        if b is None or f is None:
            continue
        out["benchmark_table"][family] = {
            "baseline_out_of_sample": b.get("out_of_sample"),
            "fsr_out_of_sample": f.get("out_of_sample"),
            "baseline_in_sample": b.get("in_sample"),
            "fsr_in_sample": f.get("in_sample"),
        }
    return out


def refit_summary(base_path, fsr_path):
    base = load(base_path)
    fsr = load(fsr_path)
    out = {"baseline": str(base_path), "fsr": str(fsr_path), "seeds": []}
    base_by_seed = {int(f["seed"]): f for f in base.get("fits", [])}
    for fit in fsr.get("fits", []):
        seed = int(fit["seed"])
        b = base_by_seed.get(seed)
        row = {
            "seed": seed,
            "fsr": {k: fit["params"][k] for k in PARAM_NAMES},
            "loss_per_cell": fit.get("loss_per_cell"),
            "soft": fit.get("soft"),
            "hist": fit.get("hist"),
            "train_residual_median_pct": fit.get("train_residual_median_pct"),
            "train_residual_max_pct": fit.get("train_residual_max_pct"),
        }
        if b:
            row["baseline"] = {k: b["params"][k] for k in PARAM_NAMES}
            row["ratio_fsr_over_baseline"] = {
                k: (fit["params"][k] / b["params"][k] if b["params"][k] else None) for k in PARAM_NAMES
            }
        out["seeds"].append(row)
    for key in ("table1_family", "table1_network", "soft", "hist", "paired", "old_published_version"):
        if key in fsr:
            out[key] = fsr[key]
    return out


def fixed_total(refit, sc_max):
    vals = [row["fsr"]["a0"] for row in refit["seeds"] if row.get("fsr", {}).get("a0")]
    a0 = float(np.median(vals)) if vals else None
    if a0 is None:
        return None
    lo = float(np.sqrt(max(a0 * a0 - 2.0 * sc_max * sc_max, 0.0)))
    return {
        "a0_GeV": a0,
        "a0_pct": 100.0 * a0,
        "sigma_c_max": sc_max,
        "sigma_c_max_pct": 100.0 * sc_max,
        "a0_lo_pct": 100.0 * lo,
        "a0_hi_pct": 100.0 * a0,
        "note": "a0 is the median over the FSR refit seeds; the interval uses the delivered-fit SC_MAX from results/ml/fisher_common_mode.json fixed_total",
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernel", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\tmp_round_runs\fsr_kernel_partial.json")))
    ap.add_argument("--closure", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\tmp_round_runs\closure_fsr_k20") / "hist_validation.json"))
    ap.add_argument("--baseline-closure", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"))
    ap.add_argument("--rerun", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\tmp_round_runs\fsr_rerun_partial.json")))
    ap.add_argument("--baseline-rerun", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "same_estimator_rerun.json"))
    ap.add_argument("--refit", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\tmp_round_runs\fsr_refit_partial.json")))
    ap.add_argument("--baseline-refit", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "protocol_matched_benchmark.json"))
    ap.add_argument("--peak", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\tmp_round_runs\fsr_peak_shift_partial.json")))
    ap.add_argument("--fisher", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\tmp_round_runs\fsr_fisher_prelim.json")))
    ap.add_argument("--fisher-base", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fisher_common_mode.json"))
    ap.add_argument("--out", default=str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_dressed_truth_check.json"))
    args = ap.parse_args()

    kernel = kernel_summary(Path(args.kernel))
    closure = closure_summary(Path(args.baseline_closure), Path(args.closure))
    soft = soft_summary(Path(args.baseline_rerun), Path(args.rerun))
    refit = refit_summary(Path(args.baseline_refit), Path(args.refit))
    peak = load(Path(args.peak))
    fisher = load(Path(args.fisher))
    fbase = load(Path(args.fisher_base))
    sc_max = float(fbase["fixed_total"]["sigma_c_max"])
    record = {
        "note": "FSR dressing is applied to simulated truth only; the delivered chain is unchanged because every flag defaults to off.",
        "kernel": kernel,
        "closure": closure,
        "soft_estimator": soft,
        "refit": refit,
        "peak_shift": {
            "path": str(args.peak),
            "n": peak.get("n"),
            "seed": peak.get("seed"),
            "regions": peak.get("regions"),
        },
        "fisher": {
            "path": str(args.fisher),
            "n_cells": fisher.get("n_cells"),
            "baseline": fisher.get("baseline"),
            "shifted": fisher.get("shifted"),
            "delivered": {
                "fixed_total": fbase.get("fixed_total"),
                "profile": fbase.get("profile"),
            },
        },
        "fixed_total": fixed_total(refit, sc_max),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(record, fh, indent=1)
    print("wrote", out)
    print("kernel p5", {k: round(v["p5"], 4) for k, v in kernel["regions"].items()})
    print("closure", closure["overall"])
    print("soft", {k: (v["baseline"]["n_pass"], v["fsr"]["n_pass"]) for k, v in soft["closure"].items()})
    print("seeds", len(refit["seeds"]), "fixed_total", record["fixed_total"])


if __name__ == "__main__":
    main()
