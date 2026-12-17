# -*- coding: utf-8 -*-
"""Probe (sandbox; numbers not quotable): g3fit3_gpu against g3fit3 with the same random numbers.

usage: check_gpu.py equal            the functions agree (small samples; light on the CPU)
       check_gpu.py time [n]         n whole pseudo-experiments of configuration K on the GPU (default 3), timed
       check_gpu.py time-cpu         one whole pseudo-experiment on the CPU, the same seed as the first GPU one

Expected, written before the first run:
  equal: residual, centre, reconstructed eta of a chunk agree to 1e-6 (float32 inside the kernel); bin, class
         and phi bin of at most a few pairs in a million differ; sums agree to 1e-5 relative in the populated
         bins; the statistics differ by less than 1e-3 of their statistical error.
  time:  a pseudo-experiment in 3 to 8 seconds on the GPU (23 s on the CPU alone), most of it the random
         numbers made on the CPU.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-22_g3_fit_sandbox"))
sys.stdout.reconfigure(encoding="utf-8")

import torch  # noqa: E402
import g3fit as G  # noqa: E402
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import run_sandbox3 as R  # noqa: E402

SEED = 73900000
OUT = os.path.join(HERE, "check_gpu.json")


def npy(x):
    return x.detach().cpu().numpy()


def chunk_case(res, pool, P, n, seed, fullsim=False):
    idx = np.random.default_rng(seed + [50]).integers(0, pool["n"], n)
    a = G3.make_chunk(res, pool, idx, seed, fullsim)
    b = GG.make_chunk(res, P, idx, seed, fullsim)
    out = {"n_pairs": n}
    for k in ("r", "center", "eta_r", "cdphi"):
        d = np.abs(a[k] - npy(b[k]))
        out["max_abs_diff_" + k] = float(d.max())
    d = np.abs(a["r"] - npy(b["r"]))
    out["abs_diff_r_quantiles_50_99_99.99"] = [float(v) for v in np.quantile(d, [0.5, 0.99, 0.9999])]
    out["n_abs_diff_r_above_1e-5"] = int(np.count_nonzero(d > 1.0e-5))
    out["max_abs_diff_cosh"] = float(np.abs(a["cosh"] - np.cosh(npy(b["eta_r"]))).max())
    for k in ("j", "cls", "pos1"):
        out["n_diff_" + k] = int(np.count_nonzero(np.asarray(a[k]).astype(np.int64) != npy(b[k]).astype(np.int64)))
    for k in ("q", "pt", "eta", "phi"):
        out["n_diff_" + k] = int(np.count_nonzero(a[k] != npy(b[k])))
    return out


def sums_case(res, pool, P, n_pairs, n_rep, piece, seed, thetas, forms):
    idx = np.random.default_rng(seed + [51]).integers(0, pool["n"], n_pairs)
    wts = pool["w"][idx] if "w" in pool and not np.all(pool["w"] == 1.0) else None
    G3.PIECE = piece
    t0 = time.time()
    mc = G3.make_model(res, pool, idx, seed, n_rep=n_rep, groups=True, weights=wts)
    t1 = time.time()
    mg = GG.make_model(res, P, idx, seed, n_rep=n_rep, groups=True, weights=wts, piece=piece)
    torch.cuda.synchronize()
    t2 = time.time()
    out = {"n_pairs": n_pairs, "n_rep": n_rep, "piece": piece, "chunks": len(mc["chunks"]), "build_cpu_s": t1 - t0, "build_gpu_s": t2 - t1,
           "cases": []}
    for name, th, fc, fg in [("theta", th, None, None) for th in thetas] + [(k, None, fc, fg) for k, fc, fg in forms]:
        t0 = time.time()
        sc = G3.model_sums(mc, th, fc)
        t1 = time.time()
        sg = GG.model_sums(mg, th, fg)
        t2 = time.time()
        pop = sc[:, 9] >= 100
        with np.errstate(divide="ignore", invalid="ignore"):
            stc, covc = G3.stats3(res, sc)
            stg, _ = G3.stats3(res, sg)
            err = np.sqrt(np.stack([covc[:, i, i] for i in range(3)], axis=1) / sc[:, [9]])
            rel = np.abs(sg - sc)[pop] / np.maximum(np.abs(sc[pop]), 1e-300)
            dst = np.abs(stg - stc)[pop] / err[pop]
        out["cases"].append({"case": name, "theta": None if th is None else np.asarray(th).tolist(), "entries": float(sc[:, 9].sum()),
                             "entries_gpu_minus_cpu": float(sg[:, 9].sum() - sc[:, 9].sum()),
                             "bins_with_other_count": int(np.count_nonzero(sg[:, 9] != sc[:, 9])), "populated_bins": int(pop.sum()),
                             "max_rel_diff_sums": float(rel.max()), "max_diff_statistics_in_errors": float(np.nanmax(dst)),
                             "eval_cpu_s": t1 - t0, "eval_gpu_s": t2 - t1})
    th = thetas[-1]
    a, b = G3.model_sums(mc, th, split=True), GG.model_sums(mg, th, split=True)
    out["split_shape"] = list(a.shape)
    out["split_max_abs_diff_counts"] = float(np.abs(a[..., 9] - b[..., 9]).max())
    out["split_total_equal_to_plain"] = float(np.abs(b.sum(axis=(0, 1)) - GG.model_sums(mg, th)).max())
    GG.free(mg)
    return out


def run_equal():
    GG.setup(threads=2)
    pools = R.pools()
    P = {res: GG.pool_to_device(pools[res]) for res in pools}
    prior = R.prior()
    rng = np.random.default_rng([SEED, 3])
    thetas = [np.zeros(12), 0.3 * prior * rng.standard_normal(12)]
    out = {"device": torch.cuda.get_device_name(0), "chunks": {}, "sums": {}}
    out["chunks"]["Z"] = chunk_case("Z", pools["Z"], P["Z"], 200000, [SEED, 1])
    out["chunks"]["Z_fullsim"] = chunk_case("Z", pools["Z"], P["Z"], 200000, [SEED, 2], fullsim=True)
    out["chunks"]["J"] = chunk_case("J", pools["J"], P["J"], 200000, [SEED, 3])
    for k, v in out["chunks"].items():
        print("chunk", k, json.dumps(v))
    hw = np.array([0.0132, 0.0230])
    forms = [(k, G3.make_form(k, a, hw), GG.make_form(k, a, hw)) for k, a in
             (("a", 0.168), ("b", 0.00427), ("c", 1.0), ("d", np.array([0.937, 0.918])))]
    out["sums"]["Z"] = sums_case("Z", pools["Z"], P["Z"], 60000, 16, 250000, [SEED, 11], thetas, forms)
    out["sums"]["J"] = sums_case("J", pools["J"], P["J"], 4000, 300, 250000, [SEED, 12], thetas, forms)
    for res in ("Z", "J"):
        s = out["sums"][res]
        print("sums", res, {k: v for k, v in s.items() if k != "cases"})
        for c in s["cases"]:
            print("   ", json.dumps({k: (round(v, 9) if isinstance(v, float) else v) for k, v in c.items() if k != "theta"}))
    out["gpu_memory_peak_gb"] = torch.cuda.max_memory_allocated() / 2 ** 30
    json.dump(out, open(OUT, "w", encoding="utf-8"), indent=1)
    print("peak GPU memory %.2f GB; written %s" % (out["gpu_memory_peak_gb"], OUT))


def run_rng():
    """The random numbers made on the device (RNG = "torch"): the laws g3fit3 draws from, pair by pair."""
    from scipy import stats as sps
    GG.setup(threads=2)
    GG.RNG = "torch"
    n = 2000000
    rot, fe, swap, tz = GG.random_inputs(n, [SEED, 70], True)
    rot2, fe2, swap2, tz2 = GG.random_inputs(n, [SEED, 70], True)
    rot3 = GG.random_inputs(n, [SEED, 71], True)[0]
    r, fz, sw, z = npy(rot), npy(fe), npy(swap), npy(tz).astype(np.float64)
    sub = np.random.default_rng([SEED, 72]).integers(0, n, 200000)
    out = {"n_pairs": n,
           "same_for_the_two_muons": bool(np.array_equal(r[:n], r[n:]) and np.array_equal(fz[:n], fz[n:]) and np.array_equal(sw[:n], sw[n:])),
           "same_seed_same_numbers": bool(torch.equal(rot, rot2) and torch.equal(fe, fe2) and torch.equal(swap, swap2) and torch.equal(tz, tz2)),
           "other_seed_other_numbers": bool(not torch.equal(rot, rot3)),
           "rotation_inside_0_2pi": bool(r.min() >= 0.0 and r.max() < 2.0 * np.pi),
           "rotation_ks_p": float(sps.kstest(r[sub] / (2.0 * np.pi), "uniform").pvalue),
           "reflection_values": sorted(set(np.unique(fz).tolist())), "swap_values": sorted(set(np.unique(sw).tolist())),
           "reflection_plus_z": float((np.count_nonzero(fz[:n] > 0) - 0.5 * n) / np.sqrt(0.25 * n)),
           "swap_plus_z": float((np.count_nonzero(sw[:n] > 0) - 0.5 * n) / np.sqrt(0.25 * n)),
           "reflection_swap_correlation_z": float(np.mean(fz[:n] * sw[:n]) * np.sqrt(n)),
           "normal_ks_p": [float(sps.kstest(z[sub, i], "norm").pvalue) for i in range(3)],
           "normal_mean_z": [float(z[:, i].mean() * np.sqrt(2 * n)) for i in range(3)],
           "normal_variance_z": [float((z[:, i].var() - 1.0) / np.sqrt(2.0 / (2 * n))) for i in range(3)],
           "normal_columns_correlation_z": [float(np.mean(z[:, i] * z[:, j]) * np.sqrt(2 * n)) for i, j in ((0, 1), (0, 2), (1, 2))],
           "normal_two_muons_correlation_z": [float(np.mean(z[:n, i] * z[n:, i]) * np.sqrt(n)) for i in range(3)],
           "normal_rotation_correlation_z": float(np.mean(z[:n, 0] * (r[:n] - np.pi)) / (np.pi / np.sqrt(3.0)) * np.sqrt(n))}
    zs = [abs(out[k]) for k in ("reflection_plus_z", "swap_plus_z", "reflection_swap_correlation_z", "normal_rotation_correlation_z")]
    zs += [abs(v) for k in ("normal_mean_z", "normal_variance_z", "normal_columns_correlation_z", "normal_two_muons_correlation_z") for v in out[k]]
    ps = [out["rotation_ks_p"]] + out["normal_ks_p"]
    # 17 z-scores and 4 p-values, 21 tests at 99.7 per cent together: |z| below 3.8, p above 1.4e-4
    out["largest_abs_z"], out["smallest_p"] = float(max(zs)), float(min(ps))
    out["pass"] = bool(out["same_for_the_two_muons"] and out["same_seed_same_numbers"] and out["other_seed_other_numbers"]
                       and out["rotation_inside_0_2pi"] and out["reflection_values"] == [-1, 1] and out["swap_values"] == [-1, 1]
                       and max(zs) < 3.8 and min(ps) > 1.4e-4)
    print(json.dumps(out, indent=1))
    json.dump(out, open(os.path.join(HERE, "check_rng.json"), "w", encoding="utf-8"), indent=1)


def run_time(n):
    GG.setup()
    GG.RNG = os.environ.get("G3FIT3_GPU_RNG", "numpy")
    print("random numbers:", GG.RNG, "; chunk:", GG.PIECE)
    pools = R.pools()
    P = {res: GG.pool_to_device(pools[res]) for res in pools}
    cfg = R.load_cfg("K")
    rows = []
    for i in range(n):
        timer = []
        torch.cuda.reset_peak_memory_stats()
        t0 = time.time()
        r = GG.one_pe(cfg, P, np.zeros(12), [SEED, 900, i], timer=timer)
        torch.cuda.synchronize()
        row = dict(timer[0])
        row.update({"total_s": time.time() - t0, "n_fits": int(r["n_fits"]), "chi2": float(r["chi2"]), "converged": bool(r["converged"]),
                    "pull_like": (np.asarray(r["theta_hat"]) / cfg["err"]).round(3).tolist(), "gpu_peak_gb": torch.cuda.max_memory_allocated() / 2 ** 30})
        rows.append(row)
        print(json.dumps(row))
    json.dump(rows, open(os.path.join(HERE, "time_gpu_%s_piece%d.json" % (GG.RNG, GG.PIECE)), "w", encoding="utf-8"), indent=1)


def run_time_cpu():
    G3.setup(int(os.environ.get("G3FIT3_THREADS", "24")))
    G3.PIECE = int(os.environ.get("G3FIT3_PIECE", "60000"))
    pools = R.pools()
    cfg = R.load_cfg("K")
    timer = []
    t0 = time.time()
    r = G3.one_pe(cfg, pools, np.zeros(12), [SEED, 900, 0], timer=timer)
    row = dict(timer[0])
    row.update({"total_s": time.time() - t0, "n_fits": int(r["n_fits"]), "chi2": float(r["chi2"]), "piece": G3.PIECE,
                "pull_like": (np.asarray(r["theta_hat"]) / cfg["err"]).round(3).tolist()})
    print(json.dumps(row))
    json.dump(row, open(os.path.join(HERE, "time_cpu_piece%d.json" % G3.PIECE), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "equal"
    if what == "equal":
        run_equal()
    elif what == "rng":
        run_rng()
    elif what == "time":
        run_time(int(sys.argv[2]) if len(sys.argv) > 2 else 3)
    elif what == "time-cpu":
        run_time_cpu()
    else:
        raise SystemExit(__doc__)
