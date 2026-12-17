# -*- coding: utf-8 -*-
"""IDN-B3-r driver -- the five-parameter family under an anchor-statistics loss, with seeds, batch size and steps.

Run only as: "<PY>" -B "<OUT>\\idn_b3r.py" --step <S1 | smoke | S2_01 ... S2_14 | S3>
Rerun of IDN-B3 with the same runs and seeds; the training step is split into 14 short steps.
Reads the simulated Z pairs of world F, the installed kernel and layer, idn_lib.py and idn_train_v13.py.
Writes S1_checks.json, S2_smoke.json, S2_runs.json, S3_summary.json and the closing block next to itself.
"""
import functools
import math
import os
import sys
import time

import numpy as np
import torch

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

P_REPO = os.path.join(ROOT, "otus_fastsim", "repo")
P_SRC = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")
P_LIB = os.path.join(ROOT, "task_book", "idn", "idn_lib.py")
P_TRN = os.path.join(P_HERE, "idn_train_v13.py")
P_F6B = os.path.join(ROOT, "_audit", "FND6b", "fnd6b.py")
P_CZ = os.path.join(ROOT, "studies", "otus_fastsim", "closure", "cz_pseudo_val.npz")
P_SIM = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")

P_INPUTS = (
    ("LIB", P_LIB, "9d35d79eea5aba3c1c1b17df62f8a9a5664ced3ef216d9578b43f50e48452bad"),
    ("F6B", P_F6B, "c5f2dd93ea8ae633b8dfe01edf0abafde5e09b7c51c8ba384e6c7f0f469bf584"),
    ("KMOD", os.path.join(P_SRC, "otus_fastsim", "models", "b0s_contwidth.py"),
     "21ea9a809f9a038589e53c706d8fe995074f5c855ec28ba797196939ab3481f2"),
    ("KNPZ", os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"),
     "edcf095c49ea6a1cfd1e5335980155f8f3df2412f86397da728cab4056e8b5aa"),
    ("KJSON", os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.json"),
     "6e028f748b9dbedc0af720eeaca7b4642b4aa6202aaae63cba30ef73cc3693de"),
    ("CMOD", os.path.join(P_SRC, "otus_fastsim", "models", "b0s_correction.py"),
     "63f3c2dc19ef94400b263b1a0b75b208e30cc53c07b0091dd4fbaec62a8f09c1"),
    ("CELLPY", os.path.join(P_SRC, "otus_fastsim", "anchors", "cells.py"),
     "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
    ("CZ", P_CZ, "30121b7cdedf2fabd26f31b75a8fd4fc2b684e0243194d9af5a4e11538bde327"),
    ("SIM", os.path.join(P_SIM, "manifest.json"), "85e623cde8d5ea22e0433d28fcaed90d469db259c26255d58fff32e2877eb323"),
)

TASK = T.Task("IDN-B3-r", P_HERE, [os.path.abspath(__file__), P_TRN])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
P_RUNS = TASK.path("S2_runs.json")
P_SUM = TASK.path("S3_summary.json")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED_AUX = 40261000          # kernel draw j of the family uses SEED_AUX + j (the draws of IDN-B1c)
N_AUX = 4
SEEDS = (40264001, 40264002, 40264003)
LR = 0.02
W_ANC = 0.05                 # weight of the anchor term next to the nine one-dimensional distances
START = {"zero": {}, "moved": {"a": 2.0e-3, "kappa": 0.2, "c": 2.0e-3, "d": 8.0e-3}}
CONFIGS = (
    ("w1_hl_b4k", {"mode": "unpaired", "terms": {"w1_hl": 1.0}}, 4096),
    ("w1_hl_b16k", {"mode": "unpaired", "terms": {"w1_hl": 1.0}}, 16384),
    ("anc_b16k", {"mode": "unpaired", "terms": {"anc": 1.0}}, 16384),
    ("w1_hl+anc_b16k", {"mode": "unpaired", "terms": {"w1_hl": 1.0, "anc": W_ANC}}, 16384),
)
PAIRED = ("paired_b4k", {"mode": "paired"}, 4096)
PARAMS = ("a", "kappa", "c", "s", "d")
SIGMA = {"a": 7.0e-5, "kappa": 1.1e-2, "c": 1.0e-4, "s": 1.0e-4, "d": 5.0e-4}   # reference errors (task book 2.4)
PROBES = ("med_m", "s68_m", "mcos", "msin", "asym_pt")
N_WORLD_F, N2_WORLD_F = 438168, 385185
PARTS_F = [154147, 153873, 77165]
STACK = {}
WORLDS = {}


def stack():
    """The two IDN modules, the frozen FND6b module, the grid, the layer module and the kernel, loaded once."""
    if not STACK:
        sys.path.insert(0, P_SRC)
        sha = {row[0]: row[2] for row in P_INPUTS}
        lib = T.load_frozen("idn_lib", P_LIB, sha["LIB"])
        trn = T.load_frozen("idn_train_v13", P_TRN, TASK.hashes()["idn_train_v13.py"])
        mod_f = T.load_frozen("fnd6b_mod", P_F6B, sha["F6B"])
        from otus_fastsim.anchors import cells as grid_mod
        from otus_fastsim.models.b0s_contwidth import from_artifacts
        from otus_fastsim.models import b0s_correction as mc_mod
        with np.load(P_CZ) as z:
            cz = {k: z[k] for k in z.files}
        nmu = mod_f.nmuon_by_event(P_SIM, int(cz["event_id"].max()) + 1)[cz["event_id"].astype(np.int64)]
        STACK.update({"L": lib, "TR": trn, "F": mod_f, "grid": grid_mod, "MC": mc_mod,
                      "kernel": from_artifacts().eval(), "cz": cz, "nmu": nmu})
    return STACK


def world(stride):
    """World F at the given stride: {"W", "E", "aux", "data"}, built once per stride."""
    if stride not in WORLDS:
        s = stack()
        lib = s["L"]
        w = lib.world_f(s["F"], s["cz"], s["nmu"], s["grid"], stride)
        ev = lib.make_events(w)
        center = lib.kernel_center(s["MC"], s["kernel"], w)
        aux = lib.make_aux(ev, w, [lib.kernel_draw(s["kernel"], w, SEED_AUX + j) for j in range(N_AUX)], center)
        WORLDS[stride] = {"W": w, "E": ev, "aux": aux, "data": s["TR"].make_data(ev, aux, DEV)}
    return WORLDS[stride]


def plan(smoke):
    """The list of runs: (name, cfg, batch, seed, start, steps)."""
    if smoke:
        return [(n, c, 1024, SEEDS[0], st, 50) for n, c, _ in CONFIGS + (PAIRED,) for st in ("zero", "moved")]
    runs = [(n, c, b, seed, st, 3000) for seed in SEEDS for n, c, b in CONFIGS for st in ("zero", "moved")]
    runs += [(n, c, b, SEEDS[0], st, 12000) for n, c, b in CONFIGS for st in ("zero", "moved")]
    runs += [(PAIRED[0], PAIRED[1], PAIRED[2], SEEDS[0], st, 3000) for st in ("zero", "moved")]
    return runs


def one_run(wd, run, full):
    """Train the family once and score it.  Returns the record of the run."""
    name, cfg0, batch, seed, start, steps = run
    trn = stack()["TR"]
    cfg = dict(cfg0)
    cfg.update({"steps": steps, "batch": batch, "seed": seed, "every": max(1, steps // 20), "lr": LR})
    gen = trn.build("fam5", seed)
    trn.set_theta(gen, START[start])
    t0 = time.time()
    hist = trn.train(gen, wd["data"], cfg)
    sc = trn.score(gen, wd["data"], wd["E"], seed + 1000, 0, full)
    theta = trn.theta_of(gen)
    rec = {"config": name, "batch": batch, "seed": seed, "start": start, "steps": steps, "theta": theta,
           "hist_first": hist[0], "hist_last": hist[-1], "test": sc["test"], "n_invalid": sc["n_invalid"],
           "seconds": time.time() - t0}
    if full:
        rec["loss_t"] = {k: v["t"] for k, v in sc["blocks"]["loss"].items()}
        rec["probe_z"] = {k: sc["blocks"]["probe"][k]["z"] for k in PROBES}
    return rec


def finite(rec):
    vals = [v for p in PARAMS for v in rec["theta"][p]] + list(rec["hist_last"])
    return bool(all(math.isfinite(float(v)) for v in vals))


def run_s1():
    t0 = time.time()
    s = stack()
    lib, trn = s["L"], s["TR"]
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "torch")), "device": DEV, "train_version": trn.TRAIN_VERSION}
    out["K1"] = T.check_inputs(P_INPUTS)
    wd = world(1)
    parts = [int(np.count_nonzero(wd["E"]["part"] == k)) for k in (0, 1, 2)]
    k2 = {"n_world": int(wd["W"]["n_world"]), "n": int(wd["W"]["n"]), "n_same_sign": int(wd["E"]["n_same_sign"]),
          "parts": parts}
    k2["pass"] = bool(k2["n_world"] == N_WORLD_F and k2["n"] == N2_WORLD_F and k2["n_same_sign"] == 0
                      and parts == PARTS_F)
    out["K2"] = k2
    st_lib, st_trn = lib.self_test(), trn.self_test()
    out["K3"] = {"idn_lib": bool(st_lib["all_pass"]), "idn_train": bool(st_trn["all_pass"]),
                 "n_items": len(st_trn) - 1, "failing": {k: v for k, v in st_trn.items() if k != "all_pass" and not v[3]},
                 "pass": bool(st_lib["all_pass"] and st_trn["all_pass"])}
    w20 = world(20)
    st_real = trn.self_test(w20["E"], w20["aux"], DEV)
    out["K4"] = {"items": T.plain(st_real), "pass": bool(st_real["all_pass"])}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={} 设备={}".format(out["all_pass"], out["criteria"], DEV)}


def run_smoke():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    wd = world(20)
    recs = []
    for i, run in enumerate(plan(True)):
        recs.append(one_run(wd, run, full=(i == 0)))
        print("smoke {} {} {} finite={}".format(i + 1, run[0], run[4], finite(recs[-1])))
    ok = bool(all(finite(r) for r in recs) and "probe_z" in recs[0])
    out = {"runs": T.plain(recs), "n": len(recs), "pass": ok, "device": DEV,
           "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_SMOKE, out)
    if not ok:
        raise RuntimeError("smoke: a run is not finite")
    return {"json": P_SMOKE, "summary": "pass={} 共 {} 次".format(ok, len(recs))}


# The 34 runs in 14 steps of a few minutes each: five steps of the 3000-step runs, one step per
# 12000-step run, one step for the two paired runs.
CHUNKS = (tuple((i, min(i + 5, 24)) for i in range(0, 24, 5)) + tuple((i, i + 1) for i in range(24, 32))
          + ((32, 34),))


def run_chunk(k):
    """Runs CHUNKS[k] of the plan, appended to S2_runs.json; the earlier chunks must be complete."""
    t0 = time.time()
    TASK.freeze_check(P_S1)
    if not T.load_json(P_SMOKE)["pass"]:
        raise RuntimeError("smoke did not pass")
    lo, hi = CHUNKS[k]
    runs = plan(False)
    recs = T.load_json(P_RUNS)["runs"] if os.path.exists(P_RUNS) else []
    if len(recs) != lo:
        raise RuntimeError("step {} starts at run {} but {} runs are recorded".format(k + 1, lo + 1, len(recs)))
    wd = world(1)
    for i in range(lo, hi):
        recs.append(T.plain(one_run(wd, runs[i], full=True)))
        if not finite(recs[-1]):
            raise RuntimeError("run {} is not finite: {}".format(i + 1, runs[i][0]))
        T.write_json(P_RUNS, {"runs": recs, "n_planned": len(runs), "device": DEV,
                              "script_sha256": TASK.script_sha256(),
                              "wall_s": float(sum(r["seconds"] for r in recs))})
        print("run {}/{} {} b{} seed {} {} steps {} ({:.0f} s)".format(
            i + 1, len(runs), runs[i][0], runs[i][2], runs[i][3], runs[i][4], runs[i][5], recs[-1]["seconds"]))
    return {"json": P_RUNS, "summary": "第 {} 到 {} 次完成，累计 {} 次，本步 {:.0f} s".format(
        lo + 1, hi, len(recs), time.time() - t0)}


def summary_rows(recs):
    """Per (config, steps): for each parameter and |eta| group, the end points of the two starts over the seeds."""
    rows = []
    keys = sorted({(r["config"], r["steps"]) for r in recs}, key=lambda k: (k[1], k[0]))
    for config, steps in keys:
        sel = [r for r in recs if r["config"] == config and r["steps"] == steps]
        row = {"config": config, "steps": steps, "n_seeds": len({r["seed"] for r in sel}), "params": {}}
        for p in PARAMS:
            cell = {}
            for g, gname in enumerate(("bar", "end")):
                z = [r["theta"][p][g] for r in sel if r["start"] == "zero"]
                m = [r["theta"][p][g] for r in sel if r["start"] == "moved"]
                cell[gname] = {"zero_mean": float(np.mean(z)), "zero_sd": float(np.std(z)),
                               "moved_mean": float(np.mean(m)), "moved_sd": float(np.std(m)),
                               "zero_over_sigma": float(np.mean(z) / SIGMA[p]),
                               "gap_over_sigma": float(abs(np.mean(m) - np.mean(z)) / SIGMA[p])}
            row["params"][p] = cell
        row["mcos_z_max"] = float(max(abs(r["probe_z"]["mcos"]) for r in sel))
        row["loss_t_max"] = float(max(abs(v) for r in sel for v in r["loss_t"].values() if v is not None))
        rows.append(row)
    return rows


def block_lines(s1, runs, rows):
    lines = ["IDN-B3-r：完成 {}/{}；设备 {}；{}".format(
        len(runs), len(plan(False)), T.get(s1, "device"), T.get(s1, "train_version"))]
    lines.append("S1 判据 {}；idn_train 已知答案 {} 项".format(T.get(s1, "criteria"), T.get(s1, "K3", "n_items")))
    lines.append("每格：零起点的终点 / 参考误差，两起点终点之差 / 参考误差（种子平均；桶部 | 端盖）")
    for row in rows:
        cells = []
        for p in PARAMS:
            c = row["params"][p]
            cells.append("{} {:+.1f} {:.1f} | {:+.1f} {:.1f}".format(
                p, c["bar"]["zero_over_sigma"], c["bar"]["gap_over_sigma"],
                c["end"]["zero_over_sigma"], c["end"]["gap_over_sigma"]))
        lines.append("{} 步 {} 种子 {}：{}；mcos 最大 {:.1f}；损失 t 最大 {:.1f}".format(
            row["config"], row["steps"], row["n_seeds"], "；".join(cells), row["mcos_z_max"], row["loss_t_max"]))
    return lines


def run_s3():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    runs = T.load_json(P_RUNS)["runs"] if os.path.exists(P_RUNS) else []
    rows = summary_rows(runs) if runs else []
    T.write_json(P_SUM, {"rows": rows, "sigma": SIGMA, "n_runs": len(runs), "script_sha256": TASK.script_sha256()})
    lines = block_lines(s1, runs, rows)
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_SUM, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "九项输入 sha256 相符；世界 438168 / 385185、同号 0、三份 154147 / 153873 / 77165；两个模块的已知答案通过；idn_train 在步长 20 的真实世界上的已知答案通过；all_pass 为真",
    "smoke": "步长 20 的世界上 10 次各 50 步，终点与损失都是有限数；第一次带完整打分",
    "S3": "S3_summary.json 与 IDN-B3-r_CLOSING_BLOCK.txt 写出",
}

STEPS = {"S1": run_s1, "smoke": run_smoke}
for _k in range(len(CHUNKS)):
    _name = "S2_{:02d}".format(_k + 1)
    STEPS[_name] = functools.partial(run_chunk, _k)
    EXPECT[_name] = "第 {} 到 {} 次训练完成并写进 S2_runs.json".format(CHUNKS[_k][0] + 1, CHUNKS[_k][1])
STEPS["S3"] = run_s3

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
