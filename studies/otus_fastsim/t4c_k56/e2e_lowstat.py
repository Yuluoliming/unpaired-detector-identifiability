# -*- coding: utf-8 -*-
"""Low-statistics end-to-end test of the K6/K5 code paths.

Builds a fake K4-like biased prior for J/psi with the K4 storage filter and a
pT tilt (to mimic the phase-space bias), split into ~750 batches with the same
seeds on the noFSR and FSR sides, then runs the production K6 and K5 code with
patched input globals.  The FSR side is the same underlying event with a
mean -5e-4 relative momentum shift plus small independent per-muon noise, so
the true Delta mu/mu is -5e-4.

This is a mechanics/occupancy test only: no number here is a physics result.
Outputs stay under work/t4c_k56_work/ (plus the K6 figure path).
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "code"))
import t4c_k6_common as K
import t4c_k6_run as R
import t4c_k5_run as K5
import t4b_g4_common as C

FAKE = os.path.join(HERE, "fake_lowstat")
STATE = "jpsi"
COLS = tuple(C.PRIOR_COLS)
EXTRA = ("m_onium", "n_fsr_gamma", "e_fsr_gamma_sum")
ALL_COLS = COLS + EXTRA
SEED0 = 20261501


def log(msg):
    print(msg, flush=True)


def _save_npz(path, cols, weight):
    save = {}
    for c in ALL_COLS:
        save[c] = np.asarray(cols[c], dtype=np.float64)
        save["%s__%s" % (STATE, c)] = save[c]
    save["weight"] = np.asarray(weight, dtype=np.float64)
    save["%s__weight" % STATE] = save["weight"]
    np.savez_compressed(path, **save)


def build_side(subset, base, weight, n_rows, n_batches, extra):
    tag = "%s_%s_biased_v1" % (STATE, subset)
    npz = os.path.join(FAKE, tag + ".npz")
    _save_npz(npz, base, weight)
    n_base = n_rows // n_batches
    sizes = [n_base] * (n_batches - 1)
    sizes.append(n_rows - n_base * (n_batches - 1))
    rows = []
    off = 0
    for i, n in enumerate(sizes):
        seed = SEED0 + i
        rows.append({
            "tag": "t4c_%s_%s_%08d" % (subset, STATE, seed),
            "seed": seed, "events": 6000, "stored": int(n),
            "csv": "D:/otus_program_data/otus_fastsim/priors/biased_v1/raw/%s_%s/%s.csv"
                   % (STATE, subset, "t4c_%s_%s_%08d" % (subset, STATE, seed)),
            "csv_rows": int(n),
        })
        off += n
    assert off == n_rows, (off, n_rows)
    with open(os.path.join(FAKE, tag + "_batches.json"), "w", encoding="utf-8") as f:
        json.dump({"task": "T4c K4", "state": STATE, "fsr": subset == "fsr",
                   "batches": rows}, f)
    man = {"task": "T4c K4", "state": STATE, "fsr": subset == "fsr",
           "qc": {"n_rows": int(n_rows), "n_incomplete_csv_lines_skipped": 0},
           "production": {"n_batches": int(n_batches),
                          "seeds": [SEED0, SEED0 + n_batches - 1],
                          "events_per_batch": 6000},
           "npz": {"path": npz, "sha256": K.sha256_file(npz)}}
    with open(os.path.join(FAKE, tag + "_manifest.json"), "w", encoding="utf-8") as f:
        json.dump(man, f)
    log("wrote %s rows=%d batches=%d size=%.1f MB"
        % (npz, n_rows, n_batches, os.path.getsize(npz) / 1e6))
    return npz


def build_fake(tilt, n_draw, n_batches, seed):
    os.makedirs(FAKE, exist_ok=True)
    p = K.load_prior(K.ZPRIOR, STATE)
    pt = np.asarray(p["pt"], dtype=np.float64)
    rng = np.random.default_rng(seed)
    w_tilt = np.exp(tilt * (pt - 3.0))
    w_tilt = w_tilt / w_tilt.sum()
    idx = rng.choice(pt.size, size=n_draw, replace=True, p=w_tilt)
    base = {c: np.asarray(p[c], dtype=np.float64)[idx] for c in COLS}
    storage = ((base["pt1"] > 2.5) & (np.abs(base["eta1"]) < 2.5) &
               (base["pt2"] > 2.5) & (np.abs(base["eta2"]) < 2.5))
    base = {c: v[storage] for c, v in base.items()}
    n = int(base["pt"].size)
    log("tilt=%.2f draw=%d stored=%d" % (tilt, n_draw, n))
    w = np.exp(0.08 * (base["pt"] - 3.0))
    w = np.clip(w, 0.2, 8.0)
    w = w / float(np.mean(w))
    log("weights: min=%.3f median=%.3f max=%.3f n_eff=%.0f"
        % (w.min(), np.median(w), w.max(), w.sum() ** 2 / np.sum(w * w)))
    no = dict(base)
    no["m_onium"] = base["m"].copy()
    no["n_fsr_gamma"] = np.zeros(n)
    no["e_fsr_gamma_sum"] = np.zeros(n)
    delta = rng.normal(-5.0e-4, 2.0e-4, size=n)
    fs = dict(base)
    fs["pt1"] = base["pt1"] * (1.0 + delta + rng.normal(0.0, 2.0e-4, size=n))
    fs["pt2"] = base["pt2"] * (1.0 + delta + rng.normal(0.0, 2.0e-4, size=n))
    s = 1.0 + delta
    fs["pt"] = base["pt"] * s
    fs["m"] = base["m"] * s
    fs["m_onium"] = fs["m"].copy()
    fs["n_fsr_gamma"] = rng.poisson(0.3, size=n).astype(np.float64)
    fs["e_fsr_gamma_sum"] = rng.exponential(0.01, size=n)
    nofsr = build_side("nofsr", no, w, n, n_batches, None)
    fsr = build_side("fsr", fs, w, n, n_batches, None)
    return nofsr, fsr, n


def patch(nofsr, fsr):
    K.BIAS_DIR = FAKE
    R.K.BIAS_DIR = FAKE
    K.BIAS_STATES[STATE] = {"label": K.REF_STATES[STATE]["label"],
                            "noFSR": [nofsr], "FSR": [fsr],
                            "region": K.REF_STATES[STATE]["region"]}
    log("patched BIAS_DIR -> %s" % FAKE)


def _rng(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return None
    return {"min": float(min(vals)), "max": float(max(vals)),
            "median": float(np.median(vals)), "n": len(vals)}


def summarise_k6(rec):
    cells = rec["cells"]
    eff = [min(c["n_eff_noFSR"], c["n_eff_FSR"]) for c in cells]
    out = {
        "status": rec["status"],
        "n_events": [rec["n_events_noFSR"], rec["n_events_FSR"]],
        "timing_s": rec.get("timing_s"),
        "cell_status_counts": rec["summary"]["cell_status_counts"],
        "n_eff": {"min": float(min(eff)), "median": float(np.median(eff)),
                  "max": float(max(eff)),
                  "n_ge_200": int(sum(1 for e in eff if e >= 200)),
                  "n_ge_200_and_lt_2000": int(sum(1 for e in eff if 200 <= e < 2000))},
        "paired_fit": rec["summary"]["paired_err_available"],
        "paired_boot": rec["summary"].get("paired_boot_available"),
        "bootstrap": rec.get("bootstrap"),
        "paired_moments": {
            "dmu": sum(1 for c in cells
                       if c["moments"]["dmu_over_mu"]["err_paired"] is not None),
            "dsigma": sum(1 for c in cells
                          if c["moments"]["dsigma_over_sigma"]["err_paired"] is not None),
        },
        "pooled_dmu": {}, "pooled_dsigma": {},
        "cell_dmu_range_ok": {}, "cell_dsigma_range_ok": {},
        "examples": [],
    }
    for tier in rec["pooled"]:
        out["pooled_dmu"][tier["tier"]] = {
            m: tier["dmu_over_mu"][m]["value"] for m in R.MODELS}
        out["pooled_dsigma"][tier["tier"]] = {
            m: tier["dsigma_over_sigma"][m]["value"] for m in R.MODELS}
    for name, key in (("cell_dmu_range_ok", "dmu_over_mu"),
                      ("cell_dsigma_range_ok", "dsigma_over_sigma")):
        for m in R.MODELS:
            vals = [c[key][m]["value"] for c in cells
                    if c["status"] == "ok" and c[key][m]["value"] is not None]
            out[name][m] = _rng(vals)
    for c in cells:
        if c["status"] == "ok" or c["n_eff_noFSR"] >= 200:
            out["examples"].append({
                "label": c["label"], "status": c["status"],
                "n": [c["n_noFSR"], c["n_FSR"]],
                "n_eff": [c["n_eff_noFSR"], c["n_eff_FSR"]],
                "dmu_A": c["dmu_over_mu"]["modelA"]["value"],
                "dmu_A_err": c["dmu_over_mu"]["modelA"]["err"],
                "dmu_A_paired": c["dmu_over_mu"]["modelA"].get("err_paired"),
                "dmu_A_mom_paired": c["moments"]["dmu_over_mu"].get("err_paired"),
                "dmu_A_err_boot": c["dmu_over_mu"]["modelA"].get("err_paired_boot"),
                "dmu_A_boot_n_ok": (c["dmu_over_mu"]["modelA"].get("paired_boot") or {}).get("n_ok"),
                "dsigma_A": c["dsigma_over_sigma"]["modelA"]["value"],
                "dsigma_A_paired": c["dsigma_over_sigma"]["modelA"].get("err_paired"),
                "dsigma_A_mom_paired": c["moments"]["dsigma_over_sigma"].get("err_paired"),
                "dsigma_A_err_boot": c["dsigma_over_sigma"]["modelA"].get("err_paired_boot"),
                "dsigma_A_boot_n_ok": (c["dsigma_over_sigma"]["modelA"].get("paired_boot") or {}).get("n_ok"),
            })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tilt", type=float, default=0.30)
    ap.add_argument("--draw", type=int, default=500000)
    ap.add_argument("--n-batches", type=int, default=750)
    ap.add_argument("--seed", type=int, default=20261107)
    ap.add_argument("--bootstrap", type=int, default=0,
                    help="batch-resampled paired bootstrap replicates per cell")
    ap.add_argument("--bootstrap-seed", type=int, default=20261109)
    ap.add_argument("--reuse", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    nofsr = os.path.join(FAKE, "%s_nofsr_biased_v1.npz" % STATE)
    fsr = os.path.join(FAKE, "%s_fsr_biased_v1.npz" % STATE)
    if args.reuse and os.path.isfile(nofsr) and os.path.isfile(fsr):
        log("reusing %s" % FAKE)
    else:
        nofsr, fsr, n = build_fake(args.tilt, args.draw, args.n_batches, args.seed)
    patch(nofsr, fsr)

    log("== K6 ==")
    t = time.time()
    rec = R.run_k6_state(STATE, use_cache=True, bootstrap=args.bootstrap,
                         bootstrap_seed=args.bootstrap_seed)
    k6s = summarise_k6(rec)
    k6s["wall_s"] = round(time.time() - t, 1)
    log("K6 status=%s wall=%.1fs cells=%s"
        % (rec["status"], k6s["wall_s"], k6s["cell_status_counts"]))
    log("K6 n_eff min/med/max = %.0f / %.0f / %.0f ; n_eff>=200: %d"
        % (k6s["n_eff"]["min"], k6s["n_eff"]["median"], k6s["n_eff"]["max"],
           k6s["n_eff"]["n_ge_200"]))
    log("K6 paired fit: %s" % json.dumps(k6s["paired_fit"]))
    log("K6 paired moments: %s" % json.dumps(k6s["paired_moments"]))
    log("K6 pooled dmu: %s" % json.dumps(k6s["pooled_dmu"], default=str))
    for ex in k6s["examples"][:4]:
        log("  cell %s %s n_eff=%.0f/%.0f dmuA=%s +- %s (mom +- %s)"
            % (ex["label"], ex["status"], ex["n_eff"][0], ex["n_eff"][1],
               ex["dmu_A"], ex["dmu_A_err"], ex["dmu_A_mom_paired"]))

    log("== K5 ==")
    t = time.time()
    ks = K5.run_ks_state(STATE)
    k5s = {"wall_ks_s": round(time.time() - t, 1),
           "max_D": {}, "max_D_var": {}, "max_median_shift": {}}
    for side in ("noFSR", "FSR"):
        vv = ks["sides"][side]["variables"]
        best = max(((v, vv[v]["D"]) for v in vv if vv[v].get("D") is not None),
                   key=lambda x: x[1])
        shifts = [(v, abs(vv[v]["median_shift"]["value"]))
                  for v in vv if vv[v].get("median_shift")]
        k5s["max_D"][side] = best[1]
        k5s["max_D_var"][side] = best[0]
        k5s["max_median_shift"][side] = max(shifts, key=lambda x: x[1]) if shifts else None
    t = time.time()
    pk = K5.run_peaks_state(STATE)
    k5s["wall_peaks_s"] = round(time.time() - t, 1)
    k5s["peaks_status"] = pk.get("status")
    k5s["peaks_summary"] = pk.get("summary")
    log("K5 max D: %s" % json.dumps(k5s["max_D"]))
    log("K5 peak status=%s summary=%s"
        % (pk.get("status"), json.dumps(pk.get("summary"), default=str)[:500]))

    log("== figure ==")
    fig = R.make_figure(STATE, rec)
    k6s["figure"] = fig
    k6s["figure_bytes"] = os.path.getsize(fig)

    out = {"test": "low-statistics synthetic end-to-end test (mechanics only)",
           "tilt": args.tilt, "draw": args.draw, "n_batches": args.n_batches,
           "seed": args.seed, "bootstrap_n_boot": args.bootstrap,
           "bootstrap_seed": args.bootstrap_seed,
           "wall_total_s": round(time.time() - t0, 1),
           "K6": k6s, "K5": k5s}
    path = os.path.join(HERE, "e2e_lowstat_summary.json")
    K.write_json(path, out)
    log("wrote %s ; total %.1fs" % (path, time.time() - t0))


if __name__ == "__main__":
    main()
