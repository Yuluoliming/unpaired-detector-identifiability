"""Rerun the closure and the family/network benchmark with matched width estimators.

WHY
---
The delivered training loss compares a soft-core width of the simulated mass
distribution with the Gaussian-fit width of the measured anchor.  The delivered
closure compares Gaussian-fit widths on both sides.  The two choices are not the
same estimator, so a training-vs-closure residual can be an estimator artefact.

This script keeps the production artifacts untouched and recomputes, on the same
simulated events:

  * fit/fit   -- the delivered closure (Gaussian fit on both sides)
  * soft/fit  -- training-like simulation estimator against the anchor target
  * soft/soft -- soft-core on both sides (data side sampled from the stored
                 histogram, background included; reported as a cross-check)
  * fit/soft  -- the remaining combination

It also recomputes the 12 training-cell closure/training slope, and the
five-parameter family versus the network on the common benchmark cells using the
soft-core estimator for both simulation rows.

Run:
  python src/dimuon_anchor/rerun_same_estimator.py --n-resample 120000
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

from dimuon_anchor.paths import (REPO_ROOT as ROOT, DATA as DATA_ROOT, OUT as OUT_ROOT, MODELS, PAPER_NUMBERS)

from dimuon_anchor import validate_hist as vh  # noqa: E402
from dimuon_anchor.neural_response import soft_core_sigma  # noqa: E402
from dimuon_anchor.validate_perbin import fit_peak  # noqa: E402

OUT = OUT_ROOT / "ml" / "same_estimator_rerun.json"
TRAIN_REPORT = OUT_ROOT / "ml" / "fit_report_v26_meanlim.json"
HIST_VALIDATION = OUT_ROOT / "ml" / "v26_meanlim" / "hist_validation.json"
BENCH = OUT_ROOT / "ml" / "baseline_benchmark.json"
TOL = 0.10
DATA_SOFT_N = 200_000
DATA_SOFT_SEED = 777


def soft_width(mass: np.ndarray, m0: float) -> float:
    t = torch.as_tensor(np.asarray(mass, dtype=np.float64), dtype=torch.float32)
    return float(soft_core_sigma(t, float(m0))[0])


def soft_width_hist(counts: np.ndarray, centers: np.ndarray, m0: float,
                    rng: np.random.Generator, n: int = DATA_SOFT_N) -> float | None:
    total = float(counts.sum())
    if total <= 0:
        return None
    p = counts.astype(np.float64) / total
    take = rng.choice(centers.size, size=n, p=p)
    width = float(centers[1] - centers[0])
    mass = centers[take] + (rng.random(n) - 0.5) * width
    return soft_width(mass, m0)


def slope(x: np.ndarray, y: np.ndarray) -> dict:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    if x.size < 2:
        return {"slope": float("nan"), "slope_err": float("nan"), "n": int(x.size)}
    p, cov = np.polyfit(x, y, 1, cov=True)
    return {"slope": float(p[0]), "intercept": float(p[1]),
            "slope_err": float(np.sqrt(max(cov[0, 0], 0.0))), "n": int(x.size)}


def summarize(rows: list[dict], key: str) -> dict:
    vals = [r[key] for r in rows if r.get(key) is not None]
    passes = [abs(v - 1.0) <= TOL for v in vals]
    return {"n": len(vals), "n_pass": int(sum(passes)),
            "pass_fraction": float(np.mean(passes)) if vals else float("nan"),
            "median_ratio": float(np.median(vals)) if vals else float("nan")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(OUT_ROOT / "ml" / "neural_response_v26_meanlim.pt"))
    ap.add_argument("--n-resample", type=int, default=vh.N_RESAMPLE)
    ap.add_argument("--out", default=str(OUT))
    args = ap.parse_args()

    sim = vh.FastSimulator(args.ckpt, device="cpu", seed=vh.SIM_SEED)
    hz = np.load(vh.HISTS)
    rng = np.random.default_rng(vh.RNG_SEED)
    rng_data = np.random.default_rng(DATA_SOFT_SEED)
    summary = json.loads((OUT_ROOT / "anchoring" / "summary.json")
                         .read_text(encoding="utf-8"))
    anchor_sigma = {}
    for region, spec in summary["regions"].items():
        for s in spec["slices"]:
            if not s.get("usable"):
                continue
            ie = int(np.clip(np.searchsorted(vh.ETA_EDGES,
                       0.5 * (s["abseta"][0] + s["abseta"][1]), side="right") - 1, 0, 3))
            ip = int(np.clip(np.searchsorted(vh.PT_EDGES,
                       0.5 * (s["apt"][0] + s["apt"][1]), side="right") - 1, 0, 4))
            anchor_sigma[(region, ie, ip)] = s["fit"]["sigma"]

    rows: list[dict] = []
    gated_out: list[dict] = []
    for region in ("jpsi", "psi2s", "ups1s"):
        h = hz[f"h_{region}"]
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m0 = vh.RESONANCES[region].mass
        fit_w = vh.ANCHOR_FIT[region]
        kin = vh.load_kinematics(float(edges[0]), float(edges[-1]), vh.KIN_LOAD_CAP)
        abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
        apt = 0.5 * (kin["pt1"] + kin["pt2"])
        for ie in range(len(vh.ETA_EDGES) - 1):
            for ip in range(len(vh.PT_EDGES) - 1):
                hd = h[:, ie, ip].astype(np.float64)
                n_data = int(hd.sum())
                if n_data < vh.MIN_DATA:
                    continue
                idx = np.flatnonzero((abseta >= vh.ETA_EDGES[ie])
                                     & (abseta < vh.ETA_EDGES[ie + 1])
                                     & (apt >= vh.PT_EDGES[ip])
                                     & (apt < vh.PT_EDGES[ip + 1]))
                if idx.size < 200:
                    continue
                fd = fit_peak(hd, centers, *fit_w, m0)
                if fd is None:
                    gated_out.append({"region": region, "ieta": ie, "ipt": ip,
                                      "reason": "data fit failed"})
                    continue
                a_sig = anchor_sigma.get((region, ie, ip))
                if a_sig is None or abs(fd["sigma"] / a_sig - 1.0) > 0.10:
                    gated_out.append({"region": region, "ieta": ie, "ipt": ip,
                                      "reason": "anchor gate",
                                      "sigma_data_MeV": fd["sigma"] * 1000,
                                      "anchor_MeV": None if a_sig is None else a_sig * 1000})
                    continue
                r = vh.simulate_slice(sim, kin, idx, m0, args.n_resample, rng)
                mass_sim = np.asarray(r["m"], dtype=np.float64)
                hs = np.histogram(mass_sim, bins=edges)[0].astype(np.float64)
                nb = hd.size
                kk = max(3, int(0.15 * nb))
                bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
                signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
                hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
                fs_fit = fit_peak(hs, centers, *fit_w, m0)
                s_fit = float(fs_fit["sigma"]) if fs_fit is not None else None
                s_soft_sim = soft_width(mass_sim, m0)
                s_soft_data = soft_width_hist(hd, centers, m0, rng_data)
                row = {
                    "region": region, "ieta": ie, "ipt": ip,
                    "abseta": [float(vh.ETA_EDGES[ie]), float(vh.ETA_EDGES[ie + 1])],
                    "apt": [float(vh.PT_EDGES[ip]), float(vh.PT_EDGES[ip + 1])],
                    "n_data": n_data, "n_kin": int(idx.size),
                    "sigma_data_fit_MeV": float(fd["sigma"] * 1000),
                    "sigma_sim_fit_MeV": float(s_fit * 1000) if s_fit is not None else None,
                    "sigma_sim_soft_MeV": float(s_soft_sim * 1000),
                    "sigma_data_soft_MeV": float(s_soft_data * 1000) if s_soft_data is not None else None,
                    "ratio_fit_fit": (s_fit / fd["sigma"]) if s_fit is not None else None,
                    "ratio_soft_fit": s_soft_sim / fd["sigma"],
                    "ratio_soft_soft": (s_soft_sim / s_soft_data) if s_soft_data else None,
                    "ratio_fit_soft": (s_fit / s_soft_data) if (s_fit is not None and s_soft_data) else None,
                }
                rows.append(row)
        print(f"{region}: {sum(1 for x in rows if x['region'] == region)} cells")

    keys = ("ratio_fit_fit", "ratio_soft_fit", "ratio_soft_soft", "ratio_fit_soft")
    closure = {k: summarize(rows, k) for k in keys}
    by_region = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        rr = [x for x in rows if x["region"] == region]
        by_region[region] = {k: summarize(rr, k) for k in keys}

    # 12 training cells: compare training simulation width with the closure
    # simulation widths, and with the anchor target.
    train = json.loads(TRAIN_REPORT.read_text(encoding="utf-8"))["per_bin"]
    train_by_cell = {(x["region"], x["ieta"], x["ipt"]): x for x in train}
    slope_rows = []
    for x in rows:
        k = (x["region"], x["ieta"], x["ipt"])
        if k not in train_by_cell:
            continue
        t = train_by_cell[k]
        eta_mid = 0.5 * (x["abseta"][0] + x["abseta"][1])
        slope_rows.append({
            "cell": k, "eta_mid": eta_mid,
            "train_soft_MeV": float(t["sigma_sim"] * 1000),
            "train_meas_MeV": float(t["sigma_meas"] * 1000),
            "closure_fit_MeV": x["sigma_sim_fit_MeV"],
            "closure_soft_MeV": x["sigma_sim_soft_MeV"],
            "anchor_MeV": x["sigma_data_fit_MeV"],
            "log_closure_fit_over_train_soft": float(np.log(x["sigma_sim_fit_MeV"] / (t["sigma_sim"] * 1000))),
            "log_closure_soft_over_train_soft": float(np.log(x["sigma_sim_soft_MeV"] / (t["sigma_sim"] * 1000))),
            "log_closure_soft_over_anchor": float(np.log(x["sigma_sim_soft_MeV"] / x["sigma_data_fit_MeV"])),
            "log_closure_fit_over_anchor": float(np.log(x["sigma_sim_fit_MeV"] / x["sigma_data_fit_MeV"])) if x["sigma_sim_fit_MeV"] else None,
        })
    slopes = {}
    for key in ("log_closure_fit_over_train_soft", "log_closure_soft_over_train_soft",
                "log_closure_soft_over_anchor", "log_closure_fit_over_anchor"):
        vals = [x for x in slope_rows if x.get(key) is not None]
        slopes[key] = slope(np.array([x["eta_mid"] for x in vals]),
                            np.array([x[key] for x in vals]))

    # Benchmark: family rows are already soft-core; replace the network row with
    # the soft-core network width generated on the same cells.
    hist = json.loads(HIST_VALIDATION.read_text(encoding="utf-8"))
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    hist_rows = {}
    for region, blk in hist["regions"].items():
        for x in blk.get("rows", []):
            hist_rows[(region, x["ieta"], x["ipt"])] = x
    soft_rows = {(x["region"], x["ieta"], x["ipt"]): x for x in rows}
    family_cells = bench["cells"]["roch-full"]
    old_network_cells = bench["cells"]["neural"]
    new_net = {}
    common = {}
    for region, entries in family_cells.items():
        common[region] = []
        for e in entries:
            k = (region, e["ieta"], e["ipt"])
            if k not in hist_rows or k not in soft_rows:
                continue
            data = hist_rows[k]["sigma_data_MeV"]
            s = soft_rows[k]["sigma_sim_soft_MeV"]
            abslog = abs(float(np.log(s / data)))
            dev = abs(float(s / data - 1.0))
            new_net.setdefault(region, []).append({
                "ieta": e["ieta"], "ipt": e["ipt"],
                "pass": bool(dev <= TOL), "abs_log_ratio": abslog,
                "sigma_sim_soft_MeV": s, "sigma_data_MeV": data})
            common[region].append((e["ieta"], e["ipt"]))
    table = {}
    for name, cells in (("family", family_cells), ("network_soft", new_net),
                        ("network_old", old_network_cells)):
        oos = [x for reg in ("psi2s", "ups1s") for x in cells.get(reg, [])]
        ins = cells.get("jpsi", [])
        def agg(xx):
            if not xx:
                return {"n": 0, "n_pass": 0, "pass_fraction": float("nan"),
                        "median_abs_log": float("nan"), "mean_log_sq": float("nan")}
            p = [bool(x["pass"]) for x in xx]
            lr = np.array([float(x["abs_log_ratio"]) for x in xx])
            return {"n": len(xx), "n_pass": int(sum(p)),
                    "pass_fraction": float(np.mean(p)),
                    "median_abs_log": float(np.median(lr)),
                    "mean_log_sq": float(np.mean(lr ** 2))}
        table[name] = {"out_of_sample": agg(oos), "in_sample": agg(ins)}
    report = {
        "checkpoint": Path(args.ckpt).name,
        "n_resample": args.n_resample,
        "simulator_seed": vh.SIM_SEED,
        "rng_seed": vh.RNG_SEED,
        "data_soft_seed": DATA_SOFT_SEED,
        "tolerance": TOL,
        "note": ("fit/fit is the delivered closure; soft/fit is the training-like "
                 "simulation estimator; soft/soft also uses a histogram-sampled data "
                 "soft-core width (background included) and is a cross-check, not the "
                 "calibration target."),
        "closure": closure,
        "closure_by_region": by_region,
        "gated_out": gated_out,
        "rows": rows,
        "train12_slopes": slopes,
        "train12_rows": slope_rows,
        "benchmark_common_cells": {r: len(v) for r, v in common.items()},
        "benchmark_table": table,
        "benchmark_note": ("family rows are the existing soft-core roch-full rows; "
                           "network_soft is recomputed on the same cells with soft-core; "
                           "network_old is the delivered hist-fit row."),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, allow_nan=False), encoding="utf-8")
    print("\nclosure:")
    for k, v in closure.items():
        print(f"  {k:15s} {v['n_pass']:2d}/{v['n']:<2d} median {v['median_ratio']:.3f}")
    print("\ntrain12 slopes:")
    for k, v in slopes.items():
        print(f"  {k:38s} {v['slope']:+.5f} +/- {v['slope_err']:.5f} (n={v['n']})")
    print("\nbenchmark:")
    for name, blk in table.items():
        o = blk["out_of_sample"]; i = blk["in_sample"]
        print(f"  {name:12s} OOS {o['n_pass']:2d}/{o['n']:<2d} "
              f"median {o['median_abs_log']:.4f} meanlog2 {o['mean_log_sq']:.5f} | "
              f"in {i['n_pass']:2d}/{i['n']:<2d}")
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
