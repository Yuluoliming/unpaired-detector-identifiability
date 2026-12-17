# -*- coding: utf-8 -*-
"""IDN-B4 driver -- free networks (MLP of three sizes, per-muon MLP, normalising flow) under paired and
unpaired training in the closed world F, ten seeds.

Run only as: "<PY>" -B "<OUT>\\idn_b4.py" --step <S1 | smoke | S2_01 ... S2_50 | S3>
Reads the simulated Z pairs of world F, the installed kernel and layer, idn_lib.py and idn_train_v14.py.
Writes S1_checks.json, S2_smoke.json, S2_runs.json, S3_summary.json and the closing block next to itself.
"""
import functools
import math
import os
import sys
import time

import numpy as np
from scipy import stats
import torch

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

P_REPO = os.path.join(ROOT, "otus_fastsim", "repo")
P_SRC = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")
P_LIB = os.path.join(ROOT, "task_book", "idn", "idn_lib.py")
P_TRN = os.path.join(P_HERE, "idn_train_v14.py")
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

TASK = T.Task("IDN-B4", P_HERE, [os.path.abspath(__file__), P_TRN])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
P_RUNS = TASK.path("S2_runs.json")
P_SUM = TASK.path("S3_summary.json")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED_AUX = 40261000          # kernel draws for the known answers of the five-parameter family (step S1 only)
N_AUX = 4
SEEDS = tuple(40265001 + i for i in range(10))
LR = 1.0e-3
STEPS_RUN = 4000
W_ANC = 0.05                 # weight of the Z-peak mass statistics next to the nine one-dimensional distances
ARCH_LIST = ("mlp_s", "mlp_m", "mlp_l", "fac_m", "flow_m")
# (name, configuration of idn_train.train, events per batch)
TRAININGS = (
    ("paired", {"mode": "paired"}, 4096),
    ("swd", {"mode": "unpaired", "terms": {"swd": 1.0}, "n_dirs": 128}, 4096),
    ("w1_hl", {"mode": "unpaired", "terms": {"w1_hl": 1.0}}, 16384),
    ("w1_hl+anc", {"mode": "unpaired", "terms": {"w1_hl": 1.0, "anc": W_ANC}}, 16384),
)
FLOW_NLL = ("paired_nll", {"mode": "paired_nll"}, 4096)      # maximum likelihood; a flow only
PROBES = ("med_m", "s68_m", "mcos", "msin", "asym_pt")
READINGS = ("width_ratio", "med_shift", "disp", "corr_pm", "mass_width_ratio", "mass_shift",
            "width_ratio_pos_bar", "width_ratio_pos_end", "width_ratio_neg_bar", "width_ratio_neg_end")
N_WORLD_F, N2_WORLD_F = 438168, 385185
PARTS_F = [154147, 153873, 77165]
STACK = {}
WORLDS = {}


# ----------------------------------------------------------------------------- the rule (frozen with this file)
# Two choices, made by Ziqing on 2026-11-19 before any unpaired network run of this task:
CONF = 0.997                 # confidence level of every line below, two-sided
KAPPA_REF = 1.1e-2           # reference error of the resolution stretch kappa (IDN-B3 task book 2.4)
SIZE_W = 3.0 * KAPPA_REF     # a difference of the single-muon width ratio that matters
# Derived, not chosen.  Widths w times true and a correlation rho of the two muons leave the width of the
# mass unchanged when w^2 (1 + rho) = 1; to first order rho = -2 (w - 1).
SIZE_RHO = 2.0 * SIZE_W
N_BLOCK = 20                 # every z of a sample-only reading is a mean over this many blocks (idn_lib.N_BLOCK)
MIN_RUNS = 3                 # a group needs this many runs for a comparison


def sample_values(rec):
    """The z of the readings of a run that need no pairs: every loss term and every probe."""
    vals = list(rec["loss_t"].values()) + [rec["probe_z"][k] for k in PROBES]
    return [float(v) for v in vals if v is not None]


def sample_z_max(rec):
    return float(max(abs(v) for v in sample_values(rec)))


def sample_line(n_items):
    """The largest |z| of n_items sample-only readings of a correct model stays below this line with
    probability CONF at least: Student t with N_BLOCK - 1 degrees of freedom, the allowed probability
    shared equally among the items."""
    return float(stats.t.ppf(1.0 - (1.0 - CONF) / n_items / 2.0, N_BLOCK - 1))


def compare(u, p, size):
    """Welch comparison of the values u (unpaired runs) with p (paired runs of the same network).
    different: the interval of the difference at level CONF excludes 0 and the difference exceeds size.
    same: the whole interval lies inside +-size.  undetermined: neither."""
    u, p = np.asarray(u, dtype=np.float64), np.asarray(p, dtype=np.float64)
    diff = float(u.mean() - p.mean())
    a, b = float(u.var(ddof=1)) / u.size, float(p.var(ddof=1)) / p.size
    half, dof = 0.0, float("inf")
    if a + b > 0.0:
        dof = (a + b) ** 2 / (a * a / (u.size - 1) + b * b / (p.size - 1))
        half = float(stats.t.ppf(1.0 - (1.0 - CONF) / 2.0, dof)) * math.sqrt(a + b)
    if abs(diff) > half and abs(diff) > size:
        verdict = "different"
    elif abs(diff) + half < size:
        verdict = "same"
    else:
        verdict = "undetermined"
    return {"diff": diff, "half_interval": half, "dof": dof, "size": size, "verdict": verdict}


def claim_reading(unpaired, paired):
    """What one network under one unpaired training says, from its runs over the seeds and the runs of the
    same network trained with pairs.  The verdict is one of
      "not_a_test"         -- fewer than MIN_RUNS runs pass the sample-only checks (largest |z| below
                              sample_line): the training did not do its own job.  A run whose width ratio
                              or correlation is not a finite number (a response of zero width) does not pass;
      "response_not_found" -- among the runs that pass, the single-muon width ratio or the correlation of the
                              two muons differs from the paired runs (compare: "different");
      "response_found"     -- both are the same as in the paired runs (compare: "same");
      "undetermined"       -- neither can be established with the seeds at hand."""
    def readable(r):      # a value that is not finite is stored as null in the JSON
        return all(r["test"][k] is not None and math.isfinite(float(r["test"][k])) for k in ("width_ratio", "corr_pm"))

    paired = [r for r in paired if readable(r)]
    ok = [r for r in unpaired if readable(r) and sample_z_max(r) <= sample_line(len(sample_values(r)))]
    out = {"n_runs": len(unpaired), "n_pass_sample": len(ok), "n_paired": len(paired),
           "n_not_readable": len([r for r in unpaired if not readable(r)])}
    if len(paired) < MIN_RUNS:
        out["verdict"] = "no_paired_reference"
    elif len(ok) < MIN_RUNS:
        out["verdict"] = "not_a_test"
    else:
        out["width"] = compare([r["test"]["width_ratio"] for r in ok],
                               [r["test"]["width_ratio"] for r in paired], SIZE_W)
        out["corr"] = compare([r["test"]["corr_pm"] for r in ok], [r["test"]["corr_pm"] for r in paired], SIZE_RHO)
        both = (out["width"]["verdict"], out["corr"]["verdict"])
        out["verdict"] = ("response_not_found" if "different" in both else
                          "response_found" if both == ("same", "same") else "undetermined")
    return out


def rule_self_test():
    """Known answers of the rule.  (a) sample_line: of 400000 correct models with 20 independent readings,
    the fraction above the line is 1 - CONF.  (b) compare: of 20000 pairs of groups of five from one normal
    distribution, the fraction whose interval excludes 0 is about 1 - CONF.  (c) four made-up groups give the
    four verdicts."""
    rng = np.random.default_rng(20261119)
    out = {}
    line = sample_line(20)
    frac = float(np.mean(np.abs(rng.standard_t(N_BLOCK - 1, size=(400000, 20))).max(axis=1) > line))
    out["sample_line_20"] = [line, 4.717, 2e-3, bool(abs(line - 4.717) <= 2e-3)]
    out["sample_line_rate"] = [frac, 1.0 - CONF, 6e-4, bool(abs(frac - (1.0 - CONF)) <= 6e-4)]
    x = rng.normal(1.0, 0.01, size=(20000, 2, 5))
    miss = float(np.mean([abs(c["diff"]) > c["half_interval"] for c in (compare(r[0], r[1], 1.0) for r in x)]))
    out["compare_rate"] = [miss, 1.0 - CONF, 3e-3, bool(abs(miss - (1.0 - CONF)) <= 3e-3)]

    def run(width, corr, z):
        return {"test": {"width_ratio": width, "corr_pm": corr}, "loss_t": {"a": z, "b": None},
                "probe_z": {k: 0.0 for k in PROBES}}
    tight = (-0.002, -0.001, 0.0, 0.001, 0.002)
    paired = [run(1.0 + e, e, 1.0) for e in tight]
    cases = {"response_found": [run(1.004 + e, e, 2.0) for e in tight],
             "response_not_found": [run(1.3 + e, -0.4 + e, 2.0) for e in tight],
             "undetermined": [run(1.0 + 30 * e, e, 2.0) for e in tight],
             "not_a_test": [run(1.3 + e, e, 9.0) for e in tight[:3]] + [run(1.3, 0.0, 2.0)] * 2}
    for want, group in cases.items():
        got = claim_reading(group, paired)["verdict"]
        out["verdict_" + want] = [float(got == want), 1.0, 0.0, bool(got == want)]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


def stack():
    """The two IDN modules, the frozen FND6b module, the grid, the layer module and the kernel, loaded once."""
    if not STACK:
        sys.path.insert(0, P_SRC)
        sha = {row[0]: row[2] for row in P_INPUTS}
        lib = T.load_frozen("idn_lib", P_LIB, sha["LIB"])
        trn = T.load_frozen("idn_train_v14", P_TRN, TASK.hashes()["idn_train_v14.py"])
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


def world(stride, with_aux):
    """World F at the given stride: {"W", "E", "aux", "data"}.  The kernel draws (aux) are needed only by
    the known answers of the five-parameter family; the networks do not use the kernel."""
    key = (stride, with_aux)
    if key not in WORLDS:
        s = stack()
        lib = s["L"]
        w = lib.world_f(s["F"], s["cz"], s["nmu"], s["grid"], stride)
        ev = lib.make_events(w)
        aux = None
        if with_aux:
            center = lib.kernel_center(s["MC"], s["kernel"], w)
            aux = lib.make_aux(ev, w, [lib.kernel_draw(s["kernel"], w, SEED_AUX + j) for j in range(N_AUX)], center)
        WORLDS[key] = {"W": w, "E": ev, "aux": aux, "data": s["TR"].make_data(ev, aux, DEV)}
    return WORLDS[key]


def trainings_of(arch):
    return TRAININGS + ((FLOW_NLL,) if arch.startswith("flow") else ())


def plan(smoke):
    """The list of runs: (arch, training name, cfg, batch, seed, steps); one seed after the other."""
    if smoke:
        return [(a, n, c, 1024, SEEDS[0], 30) for a in ARCH_LIST for n, c, _ in trainings_of(a)]
    return [(a, n, c, b, seed, STEPS_RUN) for seed in SEEDS for a in ARCH_LIST for n, c, b in trainings_of(a)]


def one_run(wd, run, full):
    """Train one network once and score it.  Returns the record of the run."""
    arch, name, cfg0, batch, seed, steps = run
    trn = stack()["TR"]
    cfg = dict(cfg0)
    cfg.update({"steps": steps, "batch": batch, "seed": seed, "every": max(1, steps // 20), "lr": LR})
    gen = trn.build(arch, seed)
    t0 = time.time()
    hist = trn.train(gen, wd["data"], cfg)
    sc = trn.score(gen, wd["data"], wd["E"], seed + 1000, 0, full)
    rec = {"arch": arch, "training": name, "batch": batch, "seed": seed, "steps": steps,
           "n_params": trn.n_params(gen), "hist_first": hist[0], "hist_last": hist[-1], "test": sc["test"],
           "n_invalid": sc["n_invalid"], "seconds": time.time() - t0}
    if full:
        rec["loss_t"] = {k: v["t"] for k, v in sc["blocks"]["loss"].items()}
        rec["probe_z"] = {k: sc["blocks"]["probe"][k]["z"] for k in PROBES}
    return rec


def finite(rec):
    """The training itself stayed finite.  A reading that is not finite (the correlation of a response of
    zero width) is recorded as it is and handled by claim_reading."""
    return bool(all(math.isfinite(float(v)) for v in rec["hist_last"]))


def run_s1():
    t0 = time.time()
    s = stack()
    lib, trn = s["L"], s["TR"]
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "scipy", "torch")), "device": DEV, "train_version": trn.TRAIN_VERSION}
    out["K1"] = T.check_inputs(P_INPUTS)
    wd = world(1, False)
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
    w20 = world(20, True)
    st_real = trn.self_test(w20["E"], w20["aux"], DEV)
    out["K4"] = {"items": T.plain(st_real), "pass": bool(st_real["all_pass"])}
    st_rule = rule_self_test()
    out["K5"] = {"items": T.plain(st_rule), "n_block_lib": int(lib.N_BLOCK),
                 "pass": bool(st_rule["all_pass"] and int(lib.N_BLOCK) == N_BLOCK)}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={} 设备={}".format(out["all_pass"], out["criteria"], DEV)}


def run_smoke():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    wd = world(20, False)
    recs = []
    for i, run in enumerate(plan(True)):
        recs.append(one_run(wd, run, full=(i == 0)))
        print("smoke {} {} {} finite={}".format(i + 1, run[0], run[1], finite(recs[-1])))
    ok = bool(all(finite(r) for r in recs) and "probe_z" in recs[0])
    out = {"runs": T.plain(recs), "n": len(recs), "pass": ok, "device": DEV,
           "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_SMOKE, out)
    if not ok:
        raise RuntimeError("smoke: a run is not finite")
    return {"json": P_SMOKE, "summary": "pass={} 共 {} 次".format(ok, len(recs))}


def chunks():
    """One step per (seed, network): the index range of its runs in the plan."""
    runs, out, lo = plan(False), [], 0
    for i in range(1, len(runs) + 1):
        if i == len(runs) or (runs[i][0], runs[i][4]) != (runs[lo][0], runs[lo][4]):
            out.append((lo, i))
            lo = i
    return out


CHUNKS = chunks()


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
    wd = world(1, False)
    for i in range(lo, hi):
        recs.append(T.plain(one_run(wd, runs[i], full=True)))
        if not finite(recs[-1]):
            raise RuntimeError("run {} is not finite: {} {}".format(i + 1, runs[i][0], runs[i][1]))
        T.write_json(P_RUNS, {"runs": recs, "n_planned": len(runs), "device": DEV,
                              "script_sha256": TASK.script_sha256(),
                              "wall_s": float(sum(r["seconds"] for r in recs))})
        print("run {}/{} {} {} seed {} ({:.0f} s)".format(
            i + 1, len(runs), runs[i][0], runs[i][1], runs[i][4], recs[-1]["seconds"]))
    return {"json": P_RUNS, "summary": "第 {} 到 {} 次完成，累计 {} 次，本步 {:.0f} s".format(
        lo + 1, hi, len(recs), time.time() - t0)}


def summary_rows(recs):
    """Per (network, training): the readings over the seeds, and for the unpaired trainings the claim reading
    of the group (against the runs of the same network trained with pairs, energy score)."""
    rows = []
    for arch in ARCH_LIST:
        paired = [r for r in recs if r["arch"] == arch and r["training"] == "paired"]
        for name, cfg, _ in trainings_of(arch):
            sel = [r for r in recs if r["arch"] == arch and r["training"] == name]
            if not sel:
                continue
            row = {"arch": arch, "training": name, "n_seeds": len(sel), "n_params": sel[0]["n_params"],
                   "n_invalid_max": int(max(r["n_invalid"] for r in sel)), "readings": {}}
            for key in READINGS:
                v = np.array([r["test"][key] for r in sel], dtype=np.float64)
                v = v[np.isfinite(v)]
                row["readings"][key] = {"n_finite": int(v.size)}
                if v.size:
                    row["readings"][key].update({"mean": float(v.mean()), "sd": float(v.std()),
                                                 "min": float(v.min()), "max": float(v.max())})
            z = [sample_z_max(r) for r in sel]
            row["sample_z_max"] = {"median": float(np.median(z)), "max": float(np.max(z))}
            if cfg["mode"] == "unpaired":
                row["claim"] = claim_reading(sel, paired)
            rows.append(row)
    return rows


def claim_text(row):
    c = row.get("claim")
    if c is None:
        return "-"
    s = "{}（样本检查通过 {}/{}".format(c["verdict"], c["n_pass_sample"], c["n_runs"])
    if "width" in c:
        s += "；宽度比之差 {:+.3f} ± {:.3f}；相关之差 {:+.3f} ± {:.3f}".format(
            c["width"]["diff"], c["width"]["half_interval"], c["corr"]["diff"], c["corr"]["half_interval"])
    return s + "）"


def block_lines(s1, runs, rows):
    lines = ["IDN-B4：完成 {}/{}；设备 {}；{}".format(
        len(runs), len(plan(False)), T.get(s1, "device"), T.get(s1, "train_version"))]
    lines.append("S1 判据 {}；idn_train 已知答案 {} 项".format(T.get(s1, "criteria"), T.get(s1, "K3", "n_items")))
    lines.append("规则：置信水平 {}；宽度比差 {:.3f} 以上算要紧，相关差 {:.3f} 以上算要紧；"
                 "样本检查的线（20 个读数）{:.2f}；S1 里规则的已知答案 {}".format(
                     CONF, SIZE_W, SIZE_RHO, sample_line(20), T.get(s1, "K5", "pass")))
    lines.append("每行：网络 训练方式 种子数 | 单个 μ 响应宽度比（平均 ± 种子间标准差）| 两个 μ 偏移的相关 | "
                 "质量响应宽度比 | 只看样本的读数里最大的 |z|（中位数，最大）| 判读（± 后是区间半宽）")
    nan = float("nan")
    for row in rows:
        rd = row["readings"]
        lines.append("{} {} {} | {:.3f} ± {:.3f} | {:+.3f} | {:.3f} | {:.1f}，{:.1f} | {}".format(
            row["arch"], row["training"], row["n_seeds"], rd["width_ratio"].get("mean", nan),
            rd["width_ratio"].get("sd", nan), rd["corr_pm"].get("mean", nan),
            rd["mass_width_ratio"].get("mean", nan), row["sample_z_max"]["median"],
            row["sample_z_max"]["max"], claim_text(row)))
    return lines


def run_s3():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    runs = T.load_json(P_RUNS)["runs"] if os.path.exists(P_RUNS) else []
    rows = summary_rows(runs) if runs else []
    rule = {"conf": CONF, "size_width": SIZE_W, "size_corr": SIZE_RHO, "sample_line_20": sample_line(20),
            "min_runs": MIN_RUNS, "n_block": N_BLOCK}
    T.write_json(P_SUM, {"rows": rows, "rule": rule, "n_runs": len(runs), "script_sha256": TASK.script_sha256()})
    lines = block_lines(s1, runs, rows)
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_SUM, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "九项输入 sha256 相符；世界 438168 / 385185、同号 0、三份 154147 / 153873 / 77165；两个模块的已知答案通过；idn_train 在步长 20 的真实世界上的已知答案通过；判读规则的已知答案通过；all_pass 为真",
    "smoke": "步长 20 的世界上 21 次各 30 步，读数与损失都是有限数；第一次带完整打分",
    "S3": "S3_summary.json 与 IDN-B4_CLOSING_BLOCK.txt 写出",
}

STEPS = {"S1": run_s1, "smoke": run_smoke}
for _k in range(len(CHUNKS)):
    _name = "S2_{:02d}".format(_k + 1)
    STEPS[_name] = functools.partial(run_chunk, _k)
    EXPECT[_name] = "第 {} 到 {} 次训练完成并写进 S2_runs.json".format(CHUNKS[_k][0] + 1, CHUNKS[_k][1])
STEPS["S3"] = run_s3

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
