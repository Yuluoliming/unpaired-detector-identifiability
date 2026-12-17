# -*- coding: utf-8 -*-
"""Known answers of otus_analysis.kernel (GPU).  Skipped without a CUDA device or without the pools on D:.

K1  probes/2026-11-29_fit_library/kbackend_theta0.json, cells.Z/J.moments: Z unit weights and the J/psi pool of
    bg_layer.pools() with its step4 weights; theta 0, stride 1, n_rep 1, seed [20261129], std6 per cell.
K2  probes/2026-12-03_tables_at_solution/zt_theta0.json, cells.Z.moments: the same Z pool and draws, weights A x T x U
    of zt_build_ref.build_pool(), theta_ref.
K3  probes/2026-12-03_tables_at_solution/jtc_table_smoke.json (and jtc_table.json with KERNEL_TEST_FULL=1), theta0:
    loose J/psi pool of jtc_engine.blocks_from_files, W1, the step cut after the kernel, 5M-pair blocks with seed
    lists [seed, block], theta_ref given as theta_ref (theta None).
K4  probes/2026-12-03_phi_binning/phi_model_Z.npz, sums: fine6 sums at its 50 thetas, the Z pass of K1/K2.
Also: the pool reader gives the arrays of bg_layer.pools() and of zt_build_ref.build_pool() exactly.

All anchors were made with g3fit3_gpu.RNG = "torch" (bg_layer's setdefault) and PIECE 2,000,000.  The inputs of the
anchors (pools, weights) are made by the probe code that made them, loaded by load_frozen with pinned sha256; while
such a module loads, sys.argv is cut to its first entry (kv5, imported on the way, reads sys.argv[1] as a number).
GPU sums are not bit-reproducible: the line is a relative difference of 1e-9 (charge: 1e-9 of sqrt(q2); K4: 1e-9 of
the largest entry of the same theta and column).  Run with -s to see the numbers; KERNEL_TEST_REPORT=<file> also
writes them as JSON.
"""
import json
import os
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "src"))          # the pattern of tests/test_codemap.py

from otus_analysis import kernel as K  # noqa: E402
from otus_analysis import paths  # noqa: E402
from otus_analysis.taskkit.taskkit import load_frozen, load_json, sha256_file  # noqa: E402

try:
    import torch
    HAVE_CUDA = bool(torch.cuda.is_available())
except ImportError:
    HAVE_CUDA = False

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

LINE = 1e-9
SEED_K1 = [20261129]
ANCHORS = {
    "K1": (("probes", "2026-11-29_fit_library", "kbackend_theta0.json"),
           "5882b3cea87f9b372c842565f338819d6b30f0650acbb025c3924306f31feec4"),
    "K2": (("probes", "2026-12-03_tables_at_solution", "zt_theta0.json"),
           "b9684f02017a9aa54848e557c1fa1e4d51e8ed279f664445343355aac712470d"),
    "K3_smoke": (("probes", "2026-12-03_tables_at_solution", "jtc_table_smoke.json"),
                 "e416f0131ab07f2f53c9f0ede402fccfaeb1368989de909b04af70bb47f75bb5"),
    "K3": (("probes", "2026-12-03_tables_at_solution", "jtc_table.json"),
           "e569f84519b2d86238695d2ef4c0b37f2291716069c42d17cbe42cfd23c5d0aa"),
    "K4": (("probes", "2026-12-03_phi_binning", "phi_model_Z.npz"),
           "e36d4c86370a391b9dab1cce536799cdcbf1684035fabe5bc8623d8ec3516f40"),
}
PROBE_CODE = {
    "bg_layer": (("probes", "2026-11-29_background_layer", "bg_layer.py"),
                 "74433e2a2cc5b4117fc1acfaa39db27aefd8fa35c30aaadc097f04eb08c50b1f"),
    "zt_build_ref": (("probes", "2026-12-03_tables_at_solution", "zt_build_ref.py"),
                     "8d7782ac5d152f96e9db943e55ee140d55824a2a31d32c6842f45aaa8845826d"),
    "jtc_build_ref": (("probes", "2026-12-03_tables_at_solution", "jtc_build_ref.py"),
                      "b88f650f8f6839fab62936d7a577d60345c170c8513217072b51c9466386f01a"),
}
NEEDS = (("d_data", "ZTG1-r"), ("d_data", "JPG2"),
         ("d_data", "probe_cache", "jpsi_weights_2026-11-28", "model_hi_000_100.npz"))
HAVE_POOLS = all(os.path.exists(paths.loc(*p)) for p in NEEDS)
pytestmark = [pytest.mark.skipif(not HAVE_CUDA, reason="no CUDA device"),
              pytest.mark.skipif(not HAVE_POOLS, reason="the pools on D: are missing")]
REPORT = {}


# ----------------------------------------------------------------------------- helpers
def anchor(name):
    parts, sha = ANCHORS[name]
    path = paths.loc(*parts)
    assert sha256_file(path) == sha, "anchor {} changed".format(path)
    return np.load(path) if path.endswith(".npz") else load_json(path)


def load_probe(name, env=None):
    """A probe module by sha256 (kept if it is already loaded from the same file)."""
    parts, sha = PROBE_CODE[name]
    path = paths.loc(*parts)
    mod = sys.modules.get(name)
    if mod is not None:
        assert os.path.realpath(mod.__file__) == os.path.realpath(path) and sha256_file(path) == sha
        return mod
    argv, old = list(sys.argv), {k: os.environ.get(k) for k in (env or {})}
    sys.argv[:] = argv[:1]
    os.environ.update(env or {})
    try:
        return load_frozen(name, path, sha)
    finally:
        sys.argv[:] = argv
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v


def compare_cells(got, ref, keys):
    """{key: largest relative difference over the cells, its cell}; charge relative to sqrt(q2) of `got`.
    An anchor value None (or absent) is an empty window (kbackend wrote None for nan): ours must be nan there."""
    out = {}
    for k in keys:
        worst, at = 0.0, None
        for c, r in ref.items():
            g = got[int(c)]
            if r.get(k) is None:
                if np.isfinite(g[k]):
                    worst, at = float("inf"), int(c)
                continue
            scale = np.sqrt(g["q2"]) if k == "charge" else abs(r[k])
            d = abs(g[k] - r[k]) / scale if scale > 0 else abs(g[k] - r[k])
            if d >= worst:
                worst, at = float(d), int(c)
        out[k] = {"max_rel": worst, "cell": at}
    return out


def record(name, diffs, seconds, extra=None):
    REPORT[name] = {"diffs": diffs, "seconds": seconds, **(extra or {})}
    worst = max(v["max_rel"] for v in diffs.values())
    sys.stdout.write("\n{}: largest relative difference {:.3e} ({:.1f} s) {}\n".format(
        name, worst, seconds, json.dumps(diffs)))
    return worst


@pytest.fixture(scope="module", autouse=True)
def report_file():
    yield
    path = os.environ.get("KERNEL_TEST_REPORT")
    if path and REPORT:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(REPORT, f, indent=1)


@pytest.fixture(scope="module")
def engine():
    t0 = time.time()
    eng = K.Engine(rng="torch", piece=2000000)
    REPORT["engine"] = {"record": eng.record(), "setup_seconds": time.time() - t0}
    return eng


@pytest.fixture(scope="module")
def bl_pools(engine):
    """bg_layer.pools(): the Z pool of 24 part files, the J/psi pool and its weights (K1's inputs)."""
    return load_probe("bg_layer").pools()


@pytest.fixture(scope="module")
def z_pass(engine, bl_pools):
    """One Z pass on the pool reader's pool: K1 (unit, theta 0), K2 (ATU, theta_ref), K4 (ATU, fine6, 50 thetas)."""
    t0 = time.time()
    pool = K.read_ztg1r_pool(K.ztg1r_part_files(24))
    zb = load_probe("zt_build_ref", {"ZT_MODE": "real"})
    zpool, W, nf = zb.build_pool()
    same = {"bg_layer": all(np.array_equal(pool[k], bl_pools[0][k]) for k in K.pools.POOL_KEYS)
            and pool["n"] == bl_pools[0]["n"],
            "zt_build_ref": all(np.array_equal(pool[k], zpool[k]) for k in K.pools.POOL_KEYS) and pool["n"] == zpool["n"]}
    del zpool
    t_in = time.time() - t0
    k4 = anchor("K4")
    tref = np.asarray(anchor("K2")["theta_ref"], dtype=np.float64)
    thetas = {"zero": None, "tref": tref}
    jobs = {"zero": ["unit.none.all.cell.std6"], "tref": ["ATU.none.all.cell.std6"]}
    for i, th in enumerate(k4["thetas"]):
        thetas["phi%d" % i], jobs["phi%d" % i] = th, ["ATU.none.all.fine.fine6"]
    t1 = time.time()
    out = engine.run("Z", [(pool, {"ATU": W["ATU"]}, SEED_K1)], thetas, jobs)
    return {"out": out, "same": same, "inputs_s": t_in, "pass_s": time.time() - t1, "n_pairs": int(pool["n"]),
            "nf": nf}


# ----------------------------------------------------------------------------- the checks
def test_pool_reader(z_pass):
    REPORT["pool_reader"] = {"same_arrays": z_pass["same"], "n_pairs": z_pass["n_pairs"], "files": z_pass["nf"],
                             "inputs_seconds": z_pass["inputs_s"], "z_pass_seconds": z_pass["pass_s"]}
    assert z_pass["same"]["bg_layer"] and z_pass["same"]["zt_build_ref"]


def test_k1_z(z_pass):
    out = z_pass["out"]
    got = K.cell_table(out["sums"][("zero", K.spec("unit.none.all.cell.std6"))], out["cells"])
    ref = anchor("K1")["cells"]["Z"]["moments"]
    worst = record("K1_Z", compare_cells(got, ref, ("fw", "n", "mean", "var", "charge", "q2")), z_pass["pass_s"],
                   {"cell4_fw": got[4]["fw"], "anchor_cell4_fw": ref["4"]["fw"]})
    assert worst <= LINE


def test_k2(z_pass):
    out = z_pass["out"]
    got = K.cell_table(out["sums"][("tref", K.spec("ATU.none.all.cell.std6"))], out["cells"])
    ref = anchor("K2")["cells"]["Z"]["moments"]
    worst = record("K2", compare_cells(got, ref, ("fw", "n", "mean", "var", "charge", "q2")), z_pass["pass_s"],
                   {"cell4_mean": got[4]["mean"], "anchor_cell4_mean": ref["4"]["mean"]})
    assert worst <= LINE


def test_k4(z_pass):
    out, k4 = z_pass["out"], anchor("K4")
    assert tuple(int(c) for c in k4["cells"]) == out["cells"]
    names = K.engine.SUM_NAMES["fine6"]
    worst = {n: {"max_rel": 0.0, "theta": None} for n in names}
    for i in range(k4["thetas"].shape[0]):
        g, r = out["sums"][("phi%d" % i, K.spec("ATU.none.all.fine.fine6"))], k4["sums"][i]
        for j, n in enumerate(names):
            d = float(np.max(np.abs(g[..., j] - r[..., j])) / np.max(np.abs(r[..., j])))
            if d >= worst[n]["max_rel"]:
                worst[n] = {"max_rel": d, "theta": str(k4["ids"][i])}
    assert record("K4", worst, z_pass["pass_s"], {"n_thetas": int(k4["thetas"].shape[0])}) <= LINE


def test_k1_j(engine, bl_pools):
    _, j, wj = bl_pools
    t0 = time.time()
    out = engine.run("J", [(j, {"W": wj}, SEED_K1)], {"zero": None}, {"zero": ["W.none.all.cell.std6"]})
    got = K.cell_table(out["sums"][("zero", K.spec("W.none.all.cell.std6"))], out["cells"])
    ref = anchor("K1")["cells"]["J"]["moments"]
    worst = record("K1_J", compare_cells(got, ref, ("fw", "n", "mean", "var", "charge", "q2")), time.time() - t0,
                   {"n_pairs": int(j["n"])})
    assert worst <= LINE


def run_k3(engine, name, n_hi, n_lo, seed):
    jb = load_probe("jtc_build_ref")
    tab = anchor(name)
    tref = np.asarray(tab["theta_ref"], dtype=np.float64)
    rec5 = np.load(jb.C.REC5)
    rec5 = {k: rec5[k] for k in rec5.files}
    files, hi, lo = jb.file_list(n_hi, n_lo)
    gen = jb.E.blocks_from_files(files, rec5, (7.0, 12.0), 5000000, jb.mult_for(hi, lo), seed)
    blocks = ((p, {"W1": ex["w1"]}, sl) for p, ex, sl in gen)
    t0 = time.time()
    sp = K.spec("W1.after.all.cell.std6")
    out = engine.run("J", blocks, {"t0": None}, {"t0": [sp]}, theta_ref=tref)
    got = K.cell_table(out["sums"][("t0", sp)], out["cells"])
    ref = tab["theta0"]
    worst = record(name, compare_cells(got, ref, ("fw", "n", "mean", "var", "charge")), time.time() - t0,
                   {"blocks": len(out["record"]["blocks"]), "n_pairs": sum(b["n_pairs"] for b in out["record"]["blocks"]),
                    "cell2_n": got[2]["n"], "anchor_cell2_n": ref["2"]["n"]})
    assert worst <= LINE


def test_k3_smoke(engine):
    run_k3(engine, "K3_smoke", 3, 2, 20261299)


@pytest.mark.skipif(os.environ.get("KERNEL_TEST_FULL") != "1", reason="250 files; set KERNEL_TEST_FULL=1")
def test_k3_full(engine):
    run_k3(engine, "K3", 200, 50, 20261204)
