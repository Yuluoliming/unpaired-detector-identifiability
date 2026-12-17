"""Injection test for the histogram width estimator (Round 9, J3).

For each closure/held-out slice we build a Poisson pseudodata histogram from a
large simulated sample (scaled to the data signal and the fitted data
background), then apply the three estimator variants.  Truths are (i) no FSR
and (ii) the Round-8 nominal FSR kernel.  The test answers whether an estimator
returns ratio one when simulation and pseudodata share the same truth, and how
much the old flat-background recipe is biased by the non-Gaussian tail.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import ml.validate_hist as vh
import ml.hist_estimator as he
import ml.fsr as fsr_mod
from ml.fastsim import FastSimulator

ROOT = Path(__file__).resolve().parents[2]
HISTS = Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
KERNEL = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fsr_kernel_round8_nominal.json"
RERUN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "same_estimator_rerun.json"
BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "hist_estimator_injection_round9.json"
FIGDIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "figures" / "round9"

N_REP = 20
N_SIM = 120_000
SIM_SEED = 31415
RNG_SEED = 2024
N_STARTS = 3


def _cell_index(abseta, apt, ie, ip):
    return np.flatnonzero(
        (abseta >= vh.ETA_EDGES[ie]) & (abseta < vh.ETA_EDGES[ie + 1])
        & (apt >= vh.PT_EDGES[ip]) & (apt < vh.PT_EDGES[ip + 1])
    )


def _signal_and_bkg(hist, centers, region):
    """Fitted quadratic background and signal (window total minus bkg)."""
    lo, hi = vh.ANCHOR_FIT[region]
    m0 = vh.RESONANCES[region].mass
    try:
        fd = he.fit_peak_full(hist, centers, lo, hi, m0, shape="gauss",
                              n_starts=N_STARTS)
    except Exception:
        fd = vh.fit_peak(hist, centers, lo, hi, m0, n_starts=N_STARTS)
        fd = dict(fd)
        fd["b0"] = 0.0
        fd["b1"] = 0.0
        fd["b2"] = 0.0
        fd["x0"] = float(np.mean(centers))
        fd["window"] = [lo, hi]
        fd["model"] = "gauss"
    d = centers - fd["x0"]
    bkg = fd["b0"] + fd["b1"] * d + fd["b2"] * d * d
    sel = (centers >= lo) & (centers <= hi)
    signal = float(hist[sel].sum() - bkg[sel].sum())
    if not np.isfinite(signal) or signal <= 0:
        signal = float(hist[sel].sum())
    return fd, signal, np.maximum(bkg, 0.0)


def _fit_ratio(sim_masses, pseudo, edges, region, bkg_mode, shape, cb_tail):
    try:
        res = he.hist_width_ratio(
            np.asarray(sim_masses, dtype=np.float64), pseudo.astype(np.float64), edges, region,
            bkg=bkg_mode, shape=shape, fit_window=vh.ANCHOR_FIT[region],
            cb_tail=cb_tail, n_starts=N_STARTS,
        )
        if res is None:
            return None
        return res["ratio"]
    except Exception:
        return None


def _summarise(values):
    vals = np.asarray([v for v in values if v is not None and np.isfinite(v)],
                      dtype=float)
    if vals.size == 0:
        return {"n": 0, "median": None, "q16": None, "q84": None,
                "min": None, "max": None}
    return {"n": int(vals.size), "median": float(np.median(vals)),
            "q16": float(np.percentile(vals, 16)),
            "q84": float(np.percentile(vals, 84)),
            "min": float(vals.min()), "max": float(vals.max())}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default=str(CKPT))
    ap.add_argument("--n-sim", type=int, default=N_SIM)
    ap.add_argument("--n-rep", type=int, default=N_REP)
    ap.add_argument("--out", default=str(OUT))
    ap.add_argument("--figdir", default=str(FIGDIR))
    ap.add_argument("--max-cells", type=int, default=0,
                    help="debug: limit the number of unique cells (0 = all)")
    ap.add_argument("--kin-cap", type=int, default=4_000_000,
                    help="pairs loaded per region for the truth pool")
    args = ap.parse_args()

    out = Path(args.out)
    figdir = Path(args.figdir)
    figdir.mkdir(parents=True, exist_ok=True)

    sim = FastSimulator(args.ckpt, device="cpu", seed=SIM_SEED)
    kernel = fsr_mod.load_kernel(str(KERNEL))
    hz = np.load(HISTS)

    rerun = json.loads(RERUN.read_text(encoding="utf-8"))
    closure = [(r["region"], int(r["ieta"]), int(r["ipt"])) for r in rerun["rows"]]
    bench = json.loads(BENCH.read_text(encoding="utf-8"))
    heldout = []
    for region in ("psi2s", "ups1s"):
        for cell in bench["cells"]["neural"][region]:
            heldout.append((region, int(cell["ieta"]), int(cell["ipt"])))

    # 56 entries expected by the task book.  The 20 held-out cells are a subset
    # of the 36 closure cells, so 20 entries are duplicates; we keep them for
    # the prescribed denominator and also report the unique-cell count.
    entries = [("closure", c) for c in closure] + [("heldout", c) for c in heldout]
    unique_cells = sorted(set(closure) | set(heldout), key=lambda x: (x[0], x[1], x[2]))
    if args.max_cells:
        unique_cells = unique_cells[:args.max_cells]
    print(f"closure {len(closure)} heldout {len(heldout)} entries {len(entries)} "
          f"unique {len(unique_cells)}")

    # global CB tails: one per region, boundary is expected (J2 stop condition).
    cb_tails = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        if f"h_{region}" in hz:
            cb_tails[region] = he.global_cb_tail(
                hz[f"h_{region}"], hz[f"m_edges_{region}"], region, n_starts=6)
            g = cb_tails[region]
            print(f"cb {region} alpha {g['alpha']:.6f} n {g['n']:.6f} "
                  f"boundary {g['boundary']} converged {g['converged']}")

    truths = [("no_fsr", None), ("fsr_nominal", kernel)]
    results = {}
    cache = {}
    for region in ("jpsi", "psi2s", "ups1s"):
        cells = [c for c in unique_cells if c[0] == region]
        if not cells:
            continue
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m0 = vh.RESONANCES[region].mass
        # load all pairs in the region once
        kin = vh.load_kinematics(float(edges[0]), float(edges[-1]),
                                 cap=args.kin_cap, split="all")
        abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
        apt = 0.5 * (kin["pt1"] + kin["pt2"])
        h = hz[f"h_{region}"]
        for (r, ie, ip) in cells:
            hd = h[:, ie, ip].astype(np.float64)
            n_data = int(hd.sum())
            idx = _cell_index(abseta, apt, ie, ip)
            print(f"{region} eta{ie} pt{ip}: data {n_data} truth {idx.size}")
            if idx.size == 0:
                cache[(r, ie, ip)] = None
                continue
            fd, signal, bkg = _signal_and_bkg(hd, centers, region)
            cell = {"region": region, "ieta": ie, "ipt": ip,
                    "n_data": n_data, "n_truth": int(idx.size),
                    "signal_data": signal, "bkg_integral": float(bkg[(centers >= vh.ANCHOR_FIT[region][0]) & (centers <= vh.ANCHOR_FIT[region][1])].sum())}
            for truth_name, kern in truths:
                rng_a = np.random.default_rng([SIM_SEED, 1 if kern else 0, ie, ip])
                ra = vh.simulate_slice(sim, kin, idx, m0, args.n_sim, rng_a,
                                       fsr_kernel=kern, region=region)
                hs_a = np.histogram(ra["m"], bins=edges)[0].astype(np.float64)
                win = (centers >= vh.ANCHOR_FIT[region][0]) & (
                    centers <= vh.ANCHOR_FIT[region][1])
                sw = float(hs_a[win].sum())
                if sw <= 0:
                    cell[truth_name] = {"error": "empty simulation"}
                    continue
                hs_exp = hs_a * (signal / sw) + bkg
                rng_p = np.random.default_rng([RNG_SEED, 1 if kern else 0, ie, ip])
                pseudo = rng_p.poisson(np.maximum(hs_exp, 0.0),
                                       size=(args.n_rep, hs_exp.size)).astype(np.float64)
                rng_b = np.random.default_rng([SIM_SEED, 101 if kern else 100, ie, ip])
                rb = vh.simulate_slice(sim, kin, idx, m0, args.n_sim, rng_b,
                                       fsr_kernel=kern, region=region)
                rb_m = rb["m"]
                hs_b = np.histogram(rb_m, bins=edges)[0].astype(np.float64)
                tcell = {"n_sim_a": int(hs_a.sum()), "n_sim_b": int(hs_b.sum()),
                         "estimators": {}}
                for est_name, bkg_mode, shape in (
                        ("old_flat_gauss", "flat", "gauss"),
                        ("A_fitted_gauss", "fitted", "gauss"),
                        ("B_fitted_cb", "fitted", "cb")):
                    tail = cb_tails.get(region) if shape == "cb" else None
                    ratios = [_fit_ratio(rb_m, pseudo[k], edges, region,
                                         bkg_mode, shape, tail)
                              for k in range(args.n_rep)]
                    tcell["estimators"][est_name] = {
                        "ratios": ratios,
                        "summary": _summarise(ratios),
                    }
                tcell["first_pseudo"] = pseudo[0].tolist()
                tcell["sim_b"] = hs_b.tolist()
                tcell["scaled_a"] = (hs_a * (signal / sw) + bkg).tolist()
                cell[truth_name] = tcell
            cache[(r, ie, ip)] = cell

    # expand unique cells to the prescribed 56 entries
    slices = []
    for kind, (r, ie, ip) in entries:
        cell = cache.get((r, ie, ip))
        if cell is None:
            continue
        row = {"kind": kind, "region": r, "ieta": ie, "ipt": ip,
               "n_data": cell["n_data"], "n_truth": cell["n_truth"],
               "truths": {}}
        for truth_name, _k in truths:
            t = cell.get(truth_name, {})
            row["truths"][truth_name] = {
                "estimators": {k: v["summary"] for k, v in t.get("estimators", {}).items()},
                "ratios": {k: v["ratios"] for k, v in t.get("estimators", {}).items()},
            }
        slices.append(row)

    summary = {}
    for truth_name, _k in truths:
        summary[truth_name] = {}
        for est in ("old_flat_gauss", "A_fitted_gauss", "B_fitted_cb"):
            med = [s["truths"][truth_name]["estimators"][est]["median"]
                   for s in slices]
            med = [m for m in med if m is not None]
            pooled = []
            for s in slices:
                pooled.extend([x for x in s["truths"][truth_name]["ratios"][est]
                               if x is not None])
            if not med:
                continue
            med = np.asarray(med)
            by_region = {}
            for region in ("jpsi", "psi2s", "ups1s"):
                vals = [s["truths"][truth_name]["estimators"][est]["median"]
                        for s in slices if s["region"] == region]
                vals = [v for v in vals if v is not None]
                if vals:
                    by_region[region] = {"n": len(vals),
                                         "median": float(np.median(vals))}
            unique_med = []
            seen = set()
            for s in slices:
                key = (s["region"], s["ieta"], s["ipt"])
                if key in seen:
                    continue
                seen.add(key)
                m = s["truths"][truth_name]["estimators"][est]["median"]
                if m is not None:
                    unique_med.append(m)
            summary[truth_name][est] = {
                "n_slices": int(med.size),
                "n_unique_cells": len(unique_med),
                "median_of_slice_medians": float(np.median(med)),
                "pooled_median": float(np.median(pooled)) if pooled else None,
                "n_dev_gt_5pct": int(np.sum(np.abs(med - 1.0) > 0.05)),
                "n_dev_gt_5pct_unique": int(np.sum(
                    np.abs(np.asarray(unique_med) - 1.0) > 0.05)),
                "by_region": by_region,
                "unbiased_1pct_3of56": bool(
                    abs(np.median(med) - 1.0) <= 0.01
                    and int(np.sum(np.abs(med - 1.0) > 0.05)) <= 3),
            }

    payload = {
        "generated_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "checkpoint": Path(args.ckpt).name,
        "checkpoint_sha256": __import__("hashlib").sha256(
            Path(args.ckpt).read_bytes()).hexdigest(),
        "fsr_kernel": str(KERNEL),
        "n_sim": args.n_sim, "n_rep": args.n_rep, "n_starts": N_STARTS,
        "sim_seed": SIM_SEED, "rng_seed": RNG_SEED,
        "n_entries": len(entries), "n_unique_cells": len(unique_cells),
        "note": ("20 held-out cells are a subset of the 36 closure cells; "
                 "the prescribed 56 entries therefore contain 20 duplicates. "
                 "Both the 56-entry and unique-cell counts are reported."),
        "cb_tails": {k: {"alpha": v["alpha"], "n": v["n"],
                         "boundary": v["boundary"],
                         "converged": v["converged"]}
                     for k, v in cb_tails.items()},
        "summary": summary,
        "slices": slices,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print("wrote", out)

    # overlay figures for the three largest |median-1| under A / no-FSR (fallback
    # to the FSR truth if needed)
    key = "A_fitted_gauss"
    def _worst(truth_name):
        cand = []
        for kind, (r, ie, ip) in entries:
            cell = cache.get((r, ie, ip))
            if cell is None:
                continue
            t = cell.get(truth_name, {})
            m = t.get("estimators", {}).get(key, {}).get("summary", {}).get("median")
            if m is not None:
                cand.append((abs(m - 1.0), r, ie, ip, cell))
        return sorted(cand, key=lambda x: -x[0])

    worst = _worst("no_fsr")
    if not worst:
        worst = _worst("fsr_nominal")
    for n, (dev, r, ie, ip, cell) in enumerate(worst[:3], start=1):
        truth_name = "no_fsr" if cell.get("no_fsr") else "fsr_nominal"
        t = cell[truth_name]
        edges = hz[f"m_edges_{r}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        fig, ax = plt.subplots(figsize=(7.2, 4.4))
        ax.step(centers, t["first_pseudo"], where="mid", color="black", lw=0.9,
                label="pseudodata (Poisson)")
        ax.step(centers, t["scaled_a"], where="mid", color="tab:blue", lw=1.0,
                label="sim A (scaled)")
        ax.step(centers, t["sim_b"], where="mid", color="tab:orange", lw=0.8,
                alpha=0.7, label="sim B")
        ax.set_xlabel("m (GeV)")
        ax.set_ylabel("pairs / bin")
        ax.set_title(f"{r} |eta| {ie} pT {ip}  A median ratio "
                     f"{t['estimators'][key]['summary']['median']:.3f}")
        ax.legend(fontsize=8)
        fig.tight_layout()
        fig.savefig(figdir / f"injection_worst{n}_{r}_{ie}_{ip}.png", dpi=130)
        plt.close(fig)
    print("figures", figdir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
