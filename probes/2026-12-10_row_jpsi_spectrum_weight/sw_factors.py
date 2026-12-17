# -*- coding: utf-8 -*-
"""Per-pair factors of the J/psi model pairs of the chain cache for the one-sigma directions of the spectrum weight
(probe; CPU; no data are read).  Design, known answers and predictions: DESIGN.md of this folder.

The chain cache (j_chain[_smoke].npz, nj_extract.py) keeps the pairs of the loose JPG2 pool that pass a selection made
after the kernel, in the pool's order.  It does not keep pT_onium and y_onium.  Here the pool is rebuilt on the CPU
with the project's loader (jsa_common.load_loose; the same files, cut and multiplier as nj_extract.py) and every cache
pair is matched to its pool row by the two generated muon pT (exact float64 values, hashed).
Factor per pair and direction: exp(dlns_row(x, ipar, sigma_node[ipar])) with x = ln(pT_onium / 30); dlns_row is the
function of probes/2026-11-29_fit_library/ktruth.py (its source is executed here; importing that module would start
the kernel on the GPU).

usage: [SW_SMOKE=1] python -B sw_factors.py -> sw_factors[_smoke].npz, sw_factors[_smoke].json
"""
import json
import os
import sys
import time

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
import numpy as np  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
FIT = os.path.join(PROBES, "2026-11-29_fit_library")
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_jpsi_step_after_kernel"))
sys.stdout.reconfigure(encoding="utf-8")
_argv = sys.argv[:]
sys.argv = [_argv[0]]                         # kpool_compare imports kv5, which reads argv[1]
import jsa_common as C  # noqa: E402

SMOKE = os.environ.get("SW_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
N_HI, N_LO = (3, 2) if SMOKE else (40, 10)    # nj_extract.py
CUT = (7.0, 12.0)                             # nj_extract.py: E.blocks_from_files(files, rec5, (7.0, 12.0), ...)
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/j_chain%s.npz" % TAG
XL = float(np.log(22.0 / 30.0))
DIRS = (("norm", 0), ("index", 1), ("curv", 2))


def dlns_row_of_ktruth():
    src = open(os.path.join(FIT, "ktruth.py"), encoding="utf-8").read()
    a = src.index("def dlns_row(")
    b = src.index("def dlns(", a)
    ns = {"np": np, "XL": XL}
    exec(src[a:b], ns)
    return ns["dlns_row"]


def hash2(a, b):
    """One uint64 per pair from the two generated muon pT, independent of their order."""
    lo = np.minimum(a, b).view(np.uint64)
    hi = np.maximum(a, b).view(np.uint64)
    with np.errstate(over="ignore"):
        return (lo * np.uint64(0x9E3779B97F4A7C15)) ^ (hi * np.uint64(0xC2B2AE3D27D4EB4F)) ^ (hi >> np.uint64(29))


def one_file(path, rec5):
    """load_loose's rows of one file, with |y_onium|.  The loader is called as it is; its dictionary M is seen through
    a wrapper around weights_loose, and the last three lines of the loader are repeated to know which rows it kept."""
    seen = {}
    orig = C.weights_loose

    def spy(M, r5, mode):
        seen["M"] = M
        return orig(M, r5, mode)

    C.weights_loose = spy
    try:
        r = C.load_loose(path, rec5, CUT)
    finally:
        C.weights_loose = orig
    if r is None:
        return None
    pool, w1, w2, pto = r
    M = seen["M"]
    a1, ab = orig(M, rec5, "W1")
    a2, _ = orig(M, rec5, "W2")
    keep = np.flatnonzero((a1 > 0) | (a2 > 0) | ab)
    same = bool(keep.size == pto.size and np.array_equal(M["pt_onium"][keep], pto) and np.array_equal(a1[keep], w1))
    n = int(pool["n"])
    return {"g1": np.asarray(pool["gpt"][:n], dtype=np.float64), "g2": np.asarray(pool["gpt"][n:], dtype=np.float64), "w1": np.asarray(w1, dtype=np.float64),
            "pto": np.asarray(pto, dtype=np.float64), "absy": np.abs(np.asarray(M["y_onium"][keep], dtype=np.float64)), "same": same}


def main():
    t0 = time.time()
    rec5 = np.load(C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    hi, lo = C.files(N_HI, N_LO)
    mult = (len(lo) * C.RHO + len(hi)) / (len(lo) * C.RHO) if lo else 1.0      # jtc_build_ref.mult_for
    parts, replica_ok = [], True
    for path, is_lo in [(p, False) for p in hi] + [(p, True) for p in lo]:
        r = one_file(path, rec5)
        if r is None:
            continue
        replica_ok &= r.pop("same")
        if is_lo:
            r["w1"] = np.where(r["pto"] < 20.0, r["w1"] * mult, r["w1"])
        parts.append(r)
        print("  %s: %d pool pairs   (%.0f s)" % (os.path.basename(path), r["g1"].size, time.time() - t0), flush=True)
    P = {k: np.concatenate([p[k] for p in parts]) for k in ("g1", "g2", "w1", "pto", "absy")}
    del parts
    n_pool = int(P["g1"].size)
    z = np.load(CACHE)
    gp, gn, wc = np.asarray(z["gpt_p"], dtype=np.float64), np.asarray(z["gpt_n"], dtype=np.float64), np.asarray(z["w"], dtype=np.float64)
    n = int(wc.size)
    hp, hc = hash2(P["g1"], P["g2"]), hash2(gp, gn)
    # the cache is a subsequence of the pool: the pool rows whose hash occurs in the cache, in the pool's order
    cand = np.flatnonzero(np.isin(hp, hc))
    info = {"label": "probe; factors of the spectrum-weight directions for the J/psi pairs of the chain cache", "smoke": SMOKE, "cache": CACHE,
            "files": [len(hi), len(lo)], "multiplier_of_the_lo_files": mult, "pool_pairs": n_pool, "cache_pairs": n, "candidates": int(cand.size)}
    if cand.size != n or not np.array_equal(hp[cand], hc):
        # a pool row outside the cache shares a hash with a cache pair, or the order differs: match one by one through a sort
        order = np.argsort(hp, kind="stable")
        pos = np.searchsorted(hp[order], hc)
        pos = np.clip(pos, 0, n_pool - 1)
        cand = order[pos]
        info["matched_through_a_sort"] = True
    idx = cand
    exact = bool(np.array_equal(np.minimum(P["g1"][idx], P["g2"][idx]), np.minimum(gp, gn)) and np.array_equal(np.maximum(P["g1"][idx], P["g2"][idx]), np.maximum(gp, gn)))
    increasing = bool(np.all(np.diff(idx) > 0))
    rel = float(np.max(np.abs(P["w1"][idx] - wc) / np.maximum(np.abs(wc), 1e-300)))
    T = info["tests"] = {}
    T["KW1"] = {"every_cache_pair_matched_with_equal_muon_pT": exact, "matched_rows_increasing": increasing, "largest_relative_difference_of_the_weight": rel,
                "pass": bool(exact and increasing and rel < 1e-12)}
    T["KW2"] = {"replica_of_the_loader_rows_equal_in_every_file": bool(replica_ok), "pass": bool(replica_ok)}
    if not SMOKE:
        T["KW3"] = {"pool_pairs": n_pool, "nj_extract_json": 14575575, "pass": bool(n_pool == 14575575)}
    spec = json.load(open(os.path.join(FIT, "kspec_sigma.json"), encoding="utf-8"))
    edges = np.array(spec["y_edges"], dtype=np.float64)
    assert np.allclose(edges, [0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4])
    pto, absy = P["pto"][idx], P["absy"][idx]
    jb = np.clip(np.searchsorted(edges, absy, side="right") - 1, 0, edges.size - 2)
    x = np.log(pto / 30.0)
    f = dlns_row_of_ktruth()
    sig = np.array([spec["nodes"][j]["sigma"] for j in range(7)], dtype=np.float64)          # [node, (norm, index, curv)]
    out = {"idx": idx.astype(np.int64), "pt_onium": pto, "absy_onium": absy, "node": jb.astype(np.int8)}
    info["sigma_per_node"] = sig.tolist()
    info["pairs_per_node"] = np.bincount(jb, minlength=7).tolist()
    info["weight_share_per_node"] = (np.bincount(jb, weights=wc, minlength=7) / wc.sum()).tolist()
    info["factors"] = {}
    for name, ip in DIRS:
        fac = np.exp(f(x, ip, sig[jb, ip]))
        out["fac_" + name] = fac
        mean = float((wc * fac).sum() / wc.sum())
        info["factors"][name] = {"weighted_mean": mean, "min": float(fac.min()), "max": float(fac.max()),
                                 "weighted_rms_of_ln": float(np.sqrt((wc * np.log(fac) ** 2).sum() / wc.sum())),
                                 "weighted_mean_pT_onium_GeV_before_after": [float((wc * pto).sum() / wc.sum()), float((wc * fac * pto).sum() / (wc * fac).sum())]}
    want = float((wc * np.expm1(sig[jb, 0])).sum() / wc.sum())
    got = info["factors"]["norm"]["weighted_mean"] - 1.0
    T["KW5"] = {"weighted_mean_of_the_norm_factor_minus_one": got, "from_the_nodes_sigma": want, "pass": bool(abs(got - want) < 1e-4)}
    info["pT_onium_quantiles_GeV_weighted"] = [float(v) for v in np.interp([0.05, 0.5, 0.95], np.cumsum(wc[np.argsort(pto)]) / wc.sum(), np.sort(pto))]
    np.savez(os.path.join(HERE, "sw_factors%s.npz" % TAG), **out)
    info["wall_s"] = time.time() - t0
    json.dump(info, open(os.path.join(HERE, "sw_factors%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    print(json.dumps({k: info[k] for k in ("pool_pairs", "cache_pairs", "candidates", "pairs_per_node", "factors")}, indent=1), flush=True)
    print("tests: " + json.dumps(T), flush=True)


if __name__ == "__main__":
    main()
