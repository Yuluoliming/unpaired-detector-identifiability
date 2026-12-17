
"""High-pT anchor-cell closure for the 40 retrained seeds (review item 2 follow-up).

validate_hist.py skips the four pT in [40, 200] GeV cells because MIN_DATA=20000
and their stored histograms have 8k-20k entries.  This script reuses the *same*
estimator (full-statistics stored histogram, Gaussian+quadratic background,
120k truth resamples, 10% data-vs-anchor gate) and computes only those cells.
The existing hist_validation.json files are not modified; each seed gets a
separate hist_validation_highpt.json.  (3,4) has no usable anchor (summary.json
stores a 0.5 MeV placeholder), so 19 cells at most are available, not 20.

Run: py -3.10 code/ml/closure_highpt_seed40.py --jobs 4
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

import numpy as np  # noqa: E402
import importlib.util  # noqa: E402

_spec = importlib.util.spec_from_file_location("vh", Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code") / "ml" / "validate_hist.py")
vh = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vh)
from ml.fastsim import FastSimulator  # noqa: E402

N_RESAMPLE = 120_000
KIN_CAP = 16_000_000
MIN_DATA_HIGHPT = 5_000
ETA_EDGES = vh.ETA_EDGES
PT_EDGES = vh.PT_EDGES
M0 = vh.RESONANCES["jpsi"].mass
FIT_W = vh.ANCHOR_FIT["jpsi"]
TOL = vh.TOLERANCE

G = {}


def _load_anchor_sigma():
    summ = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json").read_text(encoding="utf-8"))
    out = {}
    for region, sp in summ["regions"].items():
        for s in sp["slices"]:
            if not s.get("usable"):
                continue
            ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * (s["abseta"][0] + s["abseta"][1]), side="right") - 1, 0, 3))
            ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * (s["apt"][0] + s["apt"][1]), side="right") - 1, 0, 4))
            out[(region, ie, ip)] = float(s["fit"]["sigma"])
    return out


def init_worker():
    import torch
    torch.set_num_threads(1)
    hz = np.load(Path(r"D:\otus_program_data\dimuon_anchor\hists") / "anchor_mass_hists.npz")
    G["h"] = hz["h_jpsi"]
    G["edges"] = hz["m_edges_jpsi"]
    G["centers"] = 0.5 * (G["edges"][:-1] + G["edges"][1:])
    G["anchor"] = _load_anchor_sigma()
    t0 = time.time()
    G["kin"] = vh.load_kinematics(float(G["edges"][0]), float(G["edges"][-1]), KIN_CAP, "all")
    print(f"[worker {__import__('os').getpid()}] kin {G['kin']['pt1'].size} pairs in {time.time()-t0:.1f}s", flush=True)


def run_seed(seed):
    t0 = time.time()
    ckpt = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"neural_response_seed40_{seed}.pt"
    sim = FastSimulator(str(ckpt), device="cpu", seed=vh.SIM_SEED)
    kin = G["kin"]
    abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
    apt = 0.5 * (kin["pt1"] + kin["pt2"])
    rng = np.random.default_rng(vh.RNG_SEED + seed)
    rows, gated = [], []
    for ie in range(len(ETA_EDGES) - 1):
        ip = 4
        hd = G["h"][:, ie, ip].astype(np.float64)
        n_data = int(hd.sum())
        if n_data < MIN_DATA_HIGHPT:
            gated.append({"ieta": ie, "ipt": ip, "reason": f"n_data {n_data} < {MIN_DATA_HIGHPT}"})
            continue
        idx = np.flatnonzero((abseta >= ETA_EDGES[ie]) & (abseta < ETA_EDGES[ie + 1])
                             & (apt >= PT_EDGES[ip]) & (apt < PT_EDGES[ip + 1]))
        if idx.size < 200:
            gated.append({"ieta": ie, "ipt": ip, "reason": f"n_kin {idx.size} < 200"})
            continue
        fd = vh.fit_peak(hd, G["centers"], *FIT_W, M0)
        a_sig = G["anchor"].get(("jpsi", ie, ip))
        if fd is None or a_sig is None or abs(fd["sigma"] / a_sig - 1.0) > 0.10:
            gated.append({"ieta": ie, "ipt": ip,
                          "sigma_data_MeV": None if fd is None else fd["sigma"] * 1000,
                          "anchor_MeV": None if a_sig is None else a_sig * 1000,
                          "reason": "data gate failed"})
            continue
        r = vh.simulate_slice(sim, kin, idx, M0, N_RESAMPLE, rng, 0.0)
        hs = np.histogram(r["m"], bins=G["edges"])[0].astype(np.float64)
        nb = hd.size
        kk = max(3, int(0.15 * nb))
        bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
        signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
        hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
        fs = vh.fit_peak(hs, G["centers"], *FIT_W, M0)
        if fs is None:
            gated.append({"ieta": ie, "ipt": ip, "reason": "sim fit failed"})
            continue
        rows.append({"ieta": ie, "ipt": ip,
                     "abseta": [float(ETA_EDGES[ie]), float(ETA_EDGES[ie + 1])],
                     "apt": [float(PT_EDGES[ip]), float(PT_EDGES[ip + 1])],
                     "n_data": n_data, "n_kin": int(idx.size),
                     "sigma_data_MeV": fd["sigma"] * 1000,
                     "sigma_sim_MeV": fs["sigma"] * 1000,
                     "ratio": fs["sigma"] / fd["sigma"],
                     "dev": abs(fs["sigma"] / fd["sigma"] - 1.0)})
    out = {"checkpoint": ckpt.name,
           "ckpt_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
           "n_resample": N_RESAMPLE, "kin_cap": KIN_CAP,
           "simulator_seed": vh.SIM_SEED, "rng_seed": vh.RNG_SEED + seed,
           "min_data_highpt": MIN_DATA_HIGHPT, "tolerance": TOL,
           "rows": rows, "gated_out": gated,
           "elapsed_s": round(time.time() - t0, 2)}
    d = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / f"closure_seed40_{seed}"
    d.mkdir(parents=True, exist_ok=True)
    (d / "hist_validation_highpt.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return {"seed": seed, "rows": rows, "gated": gated, "elapsed_s": out["elapsed_s"]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="100-139")
    ap.add_argument("--jobs", type=int, default=4)
    args = ap.parse_args()
    lo, hi = [int(x) for x in args.seeds.split("-")]
    seeds = list(range(lo, hi + 1))
    t0 = time.time()
    results = []
    if args.jobs <= 1:
        init_worker()
        for s in seeds:
            results.append(run_seed(s))
    else:
        with ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker) as ex:
            futs = {ex.submit(run_seed, s): s for s in seeds}
            for f in as_completed(futs):
                results.append(f.result())
    results.sort(key=lambda r: r["seed"])
    summary = {"n_seeds": len(results), "cells": [f"{ie},4" for ie in range(4)],
               "note": "ipt=4 (40-200 GeV); (3,4) has no usable anchor and is gated out",
               "elapsed_s": round(time.time() - t0, 1), "results": results}
    outdir = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "closure_highpt_seed40"
    outdir.mkdir(parents=True, exist_ok=True)
    (outdir / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({"n_seeds": len(results), "elapsed_s": summary["elapsed_s"],
                      "rows_per_seed": [len(r["rows"]) for r in results[:5]]}, indent=1))


if __name__ == "__main__":
    main()
