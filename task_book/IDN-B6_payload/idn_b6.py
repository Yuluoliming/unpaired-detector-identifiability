# -*- coding: utf-8 -*-
"""IDN-B6 driver -- a network with two physical structures built in (each muon on its own; the width does not
depend on the charge), under paired and unpaired training, read exactly as IDN-B5 read the free networks.

Run only as: "<PY>" -B "<OUT>\\idn_b6.py" --step <S1 | smoke | P_01 P_02 | band | U_01 ... U_06 | S5>
Reads the simulated Z pairs of world F, the installed kernel and layer, idn_lib.py, idn_train_v15.py (the file
of IDN-B5 plus the network sym_m) and, for a comparison only, the idn_train_v14.py that IDN-B5 ran.
Writes S1_checks.json, S2_smoke.json, S2_paired_runs.json, S3_band.json, S4_unpaired_runs.json,
S5_summary.json, models\\*.pt and the closing block next to itself.

Order, fixed by the steps: every paired run -> the tolerance band is written (step band) and never written
again -> the unpaired runs, whose record carries the sha256 of the band file.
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
P_TRN = os.path.join(P_HERE, "idn_train_v15.py")
P_TRN_V14 = os.path.join(ROOT, "studies", "IDN-B5", "idn_train_v14.py")   # the file IDN-B5 ran; comparison only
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
SHA_TRN_B4 = "af7cc58054d74bf6e9841073f4f8fed64c99a989326373d1011c309ec2af8828"   # the file IDN-B4 ran

TASK = T.Task("IDN-B6", P_HERE, [os.path.abspath(__file__), P_TRN])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
P_PAIRED = TASK.path("S2_paired_runs.json")
P_BAND = TASK.path("S3_band.json")
P_UNPAIRED = TASK.path("S4_unpaired_runs.json")
P_SUM = TASK.path("S5_summary.json")
P_MODELS = TASK.path("models")
P_MODELS_SMOKE = TASK.path("models_smoke")

DEV = "cuda" if torch.cuda.is_available() else "cpu"
SEED_AUX = 40281000          # kernel draws for the known answers of the five-parameter family (step S1 only)
N_AUX = 4
SEED_SMOKE = 40284001        # the smoke runs; not a seed of the formal runs
SEEDS_P = tuple(40285001 + i for i in range(10))     # paired runs; none of them is a seed of IDN-B4 or B5
SEEDS_U = tuple(40288001 + i for i in range(30))     # unpaired runs
LR = 1.0e-3
STEPS_RUN = 4000
PER_STEP = 5                 # training runs per command
W_ANC = 0.05                 # weight of the Z-peak mass statistics next to the nine one-dimensional distances
ARCH_LIST = ("sym_m",)
N_UNPAIRED = {"sym_m": 30}
# name -> (configuration of idn_train.train, events per batch); the same as in IDN-B4
CFG = {
    "paired": ({"mode": "paired"}, 4096),                                             # energy score
    "paired_nll": ({"mode": "paired_nll"}, 4096),                                     # maximum likelihood; a flow only
    "unpaired": ({"mode": "unpaired", "terms": {"w1_hl": 1.0, "anc": W_ANC}}, 16384),   # "w1_hl+anc" of IDN-B4
}
PROBES = ("med_m", "s68_m", "mcos", "msin", "asym_pt")
CELLS = ("pos_bar", "neg_bar", "pos_end", "neg_end")
CELL_WORD = {"pos_bar": "桶部正 μ", "neg_bar": "桶部负 μ", "pos_end": "端盖正 μ", "neg_end": "端盖负 μ"}
READINGS = ("width_ratio", "med_shift", "disp", "corr_pm", "mass_width_ratio", "mass_shift") + tuple(
    "width_ratio_" + c for c in CELLS) + tuple("med_shift_" + c for c in CELLS)
N_WORLD_F, N2_WORLD_F = 438168, 385185
PARTS_F = [154147, 153873, 77165]
STACK = {}
WORLDS = {}


# ----------------------------------------------------------------------------- the rule (frozen with this file)
CONF = 0.997                 # confidence level of every line below (Ziqing, 2026-11-19)
KAPPA_REF = 1.1e-2           # reference error of the resolution stretch kappa (IDN-B3 task book 2.4)
SIZE_W = 3.0 * KAPPA_REF     # a difference of a width ratio that matters; the same number as in IDN-B4
N_BLOCK = 20                 # every z of a sample-only reading is a mean over this many blocks (idn_lib.N_BLOCK)
HALF_SHARE = 0.5             # a network "finds the response" when more than this share of its runs do


def cells_of(rec):
    """The four width ratios of a run (network width / true width in each cell); None where not a finite number."""
    out = {}
    for c in CELLS:
        v = rec["test"].get("width_ratio_" + c)
        out[c] = float(v) if v is not None and math.isfinite(float(v)) else None
    return out


def scatter_factor(n):
    """A new run of the same kind as n earlier ones lies within factor * (their standard deviation) of their mean
    in all four cells at once with probability CONF at least: Student t with n - 1 degrees of freedom, the
    allowed probability shared equally among the cells, times sqrt(1 + 1/n) for the error of the mean."""
    return float(stats.t.ppf(1.0 - (1.0 - CONF) / len(CELLS) / 2.0, n - 1) * math.sqrt(1.0 + 1.0 / n))


def band_of(paired, size=SIZE_W):
    """The tolerance band of one network from its paired runs: per cell the centre (mean of the paired runs),
    their standard deviation, and the half-width  size + scatter_factor(n) * sd."""
    vals = [cells_of(r) for r in paired]
    if len(vals) < 3 or any(v[c] is None for v in vals for c in CELLS):
        raise RuntimeError("band_of: needs at least three paired runs with four finite width ratios")
    out = {}
    for c in CELLS:
        x = np.array([v[c] for v in vals], dtype=np.float64)
        sd = float(x.std(ddof=1))
        out[c] = {"center": float(x.mean()), "sd": sd, "half": size + scatter_factor(x.size) * sd, "n": int(x.size)}
    return out


def in_band(rec, band, center=None):
    """All four width ratios of the run are finite and within the half-width of the band's centre
    (or of the given centre: 1.0 asks whether the run is at the true response)."""
    v = cells_of(rec)
    return bool(all(v[c] is not None and abs(v[c] - (band[c]["center"] if center is None else center))
                    <= band[c]["half"] for c in CELLS))


def count_verdict(k, n):
    """k of n runs found the response.  "response_not_found": a share of HALF_SHARE is excluded from above at
    level CONF (the probability of k or fewer successes at that share is below 1 - CONF).
    "response_found": excluded from below.  Otherwise "undetermined"."""
    if n < 1:
        return "no_runs"
    if stats.binom.cdf(k, n, HALF_SHARE) < 1.0 - CONF:
        return "response_not_found"
    if stats.binom.sf(k - 1, n, HALF_SHARE) < 1.0 - CONF:
        return "response_found"
    return "undetermined"


def tally(runs, band, center=None):
    flags = [in_band(r, band, center) for r in runs]
    return {"n": len(flags), "k": int(sum(flags)), "verdict": count_verdict(int(sum(flags)), len(flags)),
            "found": flags}


def sample_values(rec):
    """The z of the readings of a run that need no pairs: every loss term and every probe (as in IDN-B4)."""
    vals = list(rec["loss_t"].values()) + [rec["probe_z"][k] for k in PROBES]
    return [float(v) for v in vals if v is not None]


def sample_z_max(rec):
    return float(max(abs(v) for v in sample_values(rec)))


def sample_line(n_items):
    """The largest |z| of n_items sample-only readings of a correct model stays below this line with
    probability CONF at least (as in IDN-B4)."""
    return float(stats.t.ppf(1.0 - (1.0 - CONF) / n_items / 2.0, N_BLOCK - 1))


def pass_sample(rec):
    return bool(sample_z_max(rec) <= sample_line(len(sample_values(rec))))


def rule_self_test():
    """Known answers of the rule.  (a) scatter_factor(10) is the number written down when this file was made.
    (b) of 200000 made-up networks with ten paired runs and one more run of the same kind, the share whose new
    run leaves the band (size 0) in some cell is 1 - CONF.  (c) count_verdict at the edges for 10 and 30 runs.
    (d) made-up runs: inside the band, one cell outside, one cell not finite, a paired group away from 1."""
    rng = np.random.default_rng(20261121)
    out = {}
    f = scatter_factor(10)
    out["scatter_factor_10"] = [f, 5.2327, 1e-3, bool(abs(f - 5.2327) <= 1e-3)]      # 4.9891 * sqrt(1.1)
    x = rng.normal(1.0, 0.01, size=(200000, 11, len(CELLS)))
    ref = x[:, :10, :]
    miss = np.abs(x[:, 10, :] - ref.mean(axis=1)) > f * ref.std(axis=1, ddof=1)
    rate = float(miss.any(axis=1).mean())
    out["band_rate"] = [rate, 1.0 - CONF, 5e-4, bool(abs(rate - (1.0 - CONF)) <= 5e-4)]
    edges = {(0, 10): "response_not_found", (1, 10): "undetermined", (9, 10): "undetermined",
             (10, 10): "response_found", (7, 30): "response_not_found", (8, 30): "undetermined",
             (22, 30): "undetermined", (23, 30): "response_found", (0, 0): "no_runs"}
    for (k, n), verdict in edges.items():
        got = count_verdict(k, n)
        out["count_{}_of_{}".format(k, n)] = [float(got == verdict), 1.0, 0.0, bool(got == verdict)]

    def run(vals):
        return {"test": {"width_ratio_" + c: v for c, v in zip(CELLS, vals)}}
    tight = (-0.01, -0.005, 0.0, 0.005, 0.01)
    paired = [run((1.0 + e, 1.0 - e, 1.04 + e, 1.04 - e)) for e in tight]
    band = band_of(paired)
    sd = float(np.std(tight, ddof=1))
    half = SIZE_W + scatter_factor(5) * sd
    out["band_half"] = [band["pos_end"]["half"], half, 1e-12, bool(abs(band["pos_end"]["half"] - half) <= 1e-12)]
    out["band_center"] = [band["pos_end"]["center"], 1.04, 1e-12, bool(abs(band["pos_end"]["center"] - 1.04) <= 1e-12)]
    cases = (("inside", run((1.0, 1.0, 1.04, 1.04 + 0.9 * half)), None, True),
             ("one_cell_out", run((1.0, 1.0, 1.04, 1.04 + 1.1 * half)), None, False),
             ("not_finite", run((1.0, float("nan"), 1.04, 1.04)), None, False),
             ("missing", run((1.0, None, 1.04, 1.04)), None, False),
             ("at_truth", run((1.0, 1.0, 1.0 + 0.9 * half, 1.0)), 1.0, True),
             ("away_from_truth", run((1.0, 1.0, 1.04, 1.0 + 1.1 * half)), 1.0, False))
    for name, rec, center, want_flag in cases:
        got = in_band(rec, band, center)
        out["case_" + name] = [float(got), float(want_flag), 0.0, bool(got == want_flag)]
    far = tally([run((1.24 + e, 1.24, 0.93, 0.95)) for e in tight], band, 1.0)
    out["tally_away"] = [float(far["k"]), 0.0, 0.0, bool(far["k"] == 0 and far["n"] == 5)]
    line = sample_line(20)
    out["sample_line_20"] = [line, 4.717, 2e-3, bool(abs(line - 4.717) <= 2e-3)]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


# ----------------------------------------------------------------------------- world and runs
def stack():
    """The two IDN modules, the frozen FND6b module, the grid, the layer module and the kernel, loaded once."""
    if not STACK:
        sys.path.insert(0, P_SRC)
        sha = {row[0]: row[2] for row in P_INPUTS}
        lib = T.load_frozen("idn_lib", P_LIB, sha["LIB"])
        trn = T.load_frozen("idn_train_v15", P_TRN, TASK.hashes()["idn_train_v15.py"])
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


def paired_names(arch):
    return ("paired", "paired_nll") if arch.startswith("flow") else ("paired",)


def plan(phase):
    """The runs of a phase, in order: (arch, training name, seed).  P: every paired run.  U: every unpaired run.
    smoke: one run of every kind."""
    if phase == "smoke":
        return [(a, n, SEED_SMOKE) for a in ARCH_LIST for n in paired_names(a) + ("unpaired",)]
    if phase == "P":
        return [(a, n, s) for a in ARCH_LIST for n in paired_names(a) for s in SEEDS_P]
    if phase == "U":
        return [(a, "unpaired", s) for a in ARCH_LIST for s in SEEDS_U[:N_UNPAIRED[a]]]
    raise ValueError(phase)


def chunks(phase):
    """PER_STEP runs per command: the index ranges in the plan of the phase."""
    n = len(plan(phase))
    return [(lo, min(lo + PER_STEP, n)) for lo in range(0, n, PER_STEP)]


def model_path(folder, run):
    return os.path.join(folder, "{}__{}__{}.pt".format(*run))


def save_model(gen, path):
    """The trained weights, on the CPU.  The file is never overwritten."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        raise RuntimeError("model file exists already: " + path)
    torch.save({k: v.detach().cpu() for k, v in gen.state_dict().items()}, path)
    return {"file": os.path.basename(path), "sha256": T.sha256_file(path), "bytes": int(os.path.getsize(path))}


def load_model(arch, seed, path):
    gen = stack()["TR"].build(arch, seed)
    gen.load_state_dict(torch.load(path, map_location="cpu"))
    return gen


def one_run(wd, run, steps, batch, full, folder):
    """Train one network once, score it and save it.  Returns (record, generator)."""
    arch, name, seed = run
    trn = stack()["TR"]
    cfg = dict(CFG[name][0])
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
    rec["model"] = save_model(gen, model_path(folder, run))
    return rec, gen


def finite(rec):
    """The training itself stayed finite.  A reading that is not finite is recorded as it is; in_band counts
    such a run as one that did not find the response."""
    return bool(all(math.isfinite(float(v)) for v in rec["hist_last"]))


def run_s1():
    t0 = time.time()
    s = stack()
    lib, trn = s["L"], s["TR"]
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "scipy", "torch")), "device": DEV, "train_version": trn.TRAIN_VERSION}
    out["K1"] = T.check_inputs(P_INPUTS)
    out["K1"]["old_train_file_is_the_one_of_b5"] = bool(T.sha256_file(P_TRN_V14) == SHA_TRN_B4)
    out["K1"]["pass"] = bool(out["K1"]["pass"] and out["K1"]["old_train_file_is_the_one_of_b5"])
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
    seeds_b4 = (set(40265001 + i for i in range(10)) | set(40275001 + i for i in range(10))
                | set(40278001 + i for i in range(30)) | {40274001})          # IDN-B4 and IDN-B5
    mine = set(SEEDS_P) | set(SEEDS_U) | {SEED_SMOKE}
    out["K5"] = {"items": T.plain(st_rule), "n_block_lib": int(lib.N_BLOCK),
                 "seeds_new": bool(not (mine & seeds_b4) and len(mine) == 41),
                 "n_planned": [len(plan("P")), len(plan("U"))]}
    out["K5"]["pass"] = bool(st_rule["all_pass"] and int(lib.N_BLOCK) == N_BLOCK and out["K5"]["seeds_new"]
                             and out["K5"]["n_planned"] == [10, 30])
    st_new = structure_checks(trn)
    out["K6"] = {"items": T.plain(st_new), "pass": bool(st_new["all_pass"])}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5", "K6")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={} 设备={}".format(out["all_pass"], out["criteria"], DEV)}


def structure_checks(trn):
    """Known answers of the new network and of the new training file (CPU, made-up inputs).
    (a) sym_m, an event whose two muons have the same truth and the same noise: half the difference of the two
        outputs is the charge-odd part; it is not zero and does not change when the noise changes; half the
        sum is the random part and does change.  The random part is therefore the same for both charges.
    (b) sym_m: the output of one muon does not change when the truth and the noise of the other change.
    (c) the old networks built with one seed under the old and under the new file have the same parameters
        and give the same output."""
    out = {}
    g = torch.Generator().manual_seed(20261122)
    gen = trn.build("sym_m", 11)
    with torch.no_grad():
        for p in gen.parameters():
            p.copy_(0.3 * torch.randn(p.shape, generator=g))
        n = 256
        c4, e1, e2 = torch.randn(n, 4, generator=g), torch.randn(n, 3, generator=g), torch.randn(n, 3, generator=g)
        idx = torch.arange(n)

        def run(ca, cb, ea, eb):
            return gen({"cond": torch.cat([ca, cb], dim=1)}, idx, torch.cat([ea, eb], dim=1))
        o1, o2 = run(c4, c4, e1, e1), run(c4, c4, e2, e2)
        odd1, odd2 = 0.5 * (o1[:, 0] - o1[:, 1]), 0.5 * (o2[:, 0] - o2[:, 1])
        even1, even2 = 0.5 * (o1[:, 0] + o1[:, 1]), 0.5 * (o2[:, 0] + o2[:, 1])
        d_odd = float((odd1 - odd2).abs().max() / odd1.abs().mean())
        out["odd_part_ignores_noise"] = [d_odd, 0.0, 1e-4, bool(d_odd <= 1e-4)]
        size_odd = float(odd1.abs().mean())
        out["odd_part_not_zero"] = [size_odd, 1.0, 0.0, bool(size_odd > 1e-3)]
        d_even = float((even1 - even2).abs().mean())
        out["random_part_follows_noise"] = [d_even, 1.0, 0.0, bool(d_even > 1e-3)]
        other = run(c4, torch.randn(n, 4, generator=g), e1, torch.randn(n, 3, generator=g))
        d_ind = float((other[:, 0] - o1[:, 0]).abs().max())
        out["muon_ignores_partner"] = [d_ind, 0.0, 0.0, bool(d_ind == 0.0)]
        ref = T.load_frozen("idn_train_v14_ref", P_TRN_V14, SHA_TRN_B4)
        cond, eps = torch.randn(n, 8, generator=g), torch.randn(n, 6, generator=g)
        for arch in ("fac_m", "mlp_m", "flow_m"):
            a, b = ref.build(arch, 7), trn.build(arch, 7)
            pa, pb = list(a.parameters()), list(b.parameters())
            same = bool(len(pa) == len(pb) and all(torch.equal(x, y) for x, y in zip(pa, pb))
                        and torch.equal(a({"cond": cond}, idx, eps), b({"cond": cond}, idx, eps)))
            out["same_as_v14_" + arch] = [float(same), 1.0, 0.0, same]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


def same_as_v14(wd):
    """An old network (fac_m) trained for thirty steps under the old and under the new training file, same seed:
    the history and the readings must agree (to 1e-9: the two runs are separate passes on the device)."""
    ref = T.load_frozen("idn_train_v14_ref", P_TRN_V14, SHA_TRN_B4)
    trn = stack()["TR"]
    out = {}
    for name in ("paired", "unpaired"):
        cfg = dict(CFG[name][0])
        cfg.update({"steps": 30, "batch": 1024, "seed": SEED_SMOKE, "every": 1, "lr": LR})
        res = []
        for mod in (ref, trn):
            gen = mod.build("fac_m", SEED_SMOKE)
            hist = mod.train(gen, wd["data"], cfg)
            test = mod.score(gen, wd["data"], wd["E"], SEED_SMOKE + 1000, 0, False)["test"]
            res.append([float(v) for row in hist for v in row] + [float(test[k]) for k in sorted(test)])
        a, b = np.asarray(res[0]), np.asarray(res[1])
        out[name] = bool(a.shape == b.shape and np.all(np.abs(a - b) <= 1e-9 * (1.0 + np.abs(a))))
    return out


def run_smoke():
    """One short run of every kind on the thinned world; every model is saved, loaded again and scored again:
    the readings of the loaded model must be the readings of the trained one."""
    t0 = time.time()
    TASK.freeze_check(P_S1)
    wd = world(20, False)
    trn = stack()["TR"]
    recs, reload_ok = [], []
    for i, run in enumerate(plan("smoke")):
        rec, _ = one_run(wd, run, 30, 1024, i == 0, P_MODELS_SMOKE)
        again = trn.score(load_model(run[0], run[2], model_path(P_MODELS_SMOKE, run)), wd["data"], wd["E"],
                          run[2] + 1000, 0, False)["test"]
        diff = max(abs(float(again[k]) - float(rec["test"][k])) for k in rec["test"]
                   if rec["test"][k] is not None and math.isfinite(float(rec["test"][k])))
        reload_ok.append(bool(diff <= 1e-9))
        rec["reload_max_diff"] = diff
        recs.append(rec)
        print("smoke {} {} {} finite={} reload_diff={:.1e}".format(i + 1, run[0], run[1], finite(rec), diff))
    same = same_as_v14(wd)
    ok = bool(all(finite(r) for r in recs) and "probe_z" in recs[0] and all(reload_ok) and all(same.values()))
    out = {"runs": T.plain(recs), "n": len(recs), "pass": ok, "reload_ok": reload_ok, "device": DEV,
           "old_network_same_under_both_files": same,
           "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_SMOKE, out)
    if not ok:
        raise RuntimeError("smoke: a run is not finite, a saved model does not give back its readings, or an "
                           "old network trains differently under the new file")
    return {"json": P_SMOKE, "summary": "pass={} 共 {} 次；存下的模型读回后读数相同 {} 次；旧网络在新旧训练文件下相同 {}".format(
        ok, len(recs), int(sum(reload_ok)), same)}


def run_chunk(phase, k):
    """Runs chunk k of a phase, appended to the phase's JSON; the earlier chunks must be complete.
    Phase U needs the band file, and stops if the band file is not the one its first chunk saw."""
    t0 = time.time()
    TASK.freeze_check(P_S1)
    if not T.load_json(P_SMOKE)["pass"]:
        raise RuntimeError("smoke did not pass")
    path = P_PAIRED if phase == "P" else P_UNPAIRED
    extra = {}
    if phase == "P" and os.path.exists(P_BAND):
        raise RuntimeError("the band is written already: no paired run after it")
    if phase == "U":
        extra["band_sha256"] = T.sha256_file(P_BAND)
        if os.path.exists(path) and T.load_json(path)["band_sha256"] != extra["band_sha256"]:
            raise RuntimeError("the band file changed after the first unpaired run")
    lo, hi = chunks(phase)[k]
    runs = plan(phase)
    recs = T.load_json(path)["runs"] if os.path.exists(path) else []
    if len(recs) != lo:
        raise RuntimeError("step {}_{:02d} starts at run {} but {} runs are recorded".format(phase, k + 1, lo + 1, len(recs)))
    wd = world(1, False)
    for i in range(lo, hi):
        rec, _ = one_run(wd, runs[i], STEPS_RUN, CFG[runs[i][1]][1], True, P_MODELS)
        recs.append(T.plain(rec))
        if not finite(rec):
            raise RuntimeError("run {} is not finite: {} {}".format(i + 1, runs[i][0], runs[i][1]))
        body = {"runs": recs, "n_planned": len(runs), "device": DEV, "script_sha256": TASK.script_sha256(),
                "wall_s": float(sum(r["seconds"] for r in recs))}
        body.update(extra)
        T.write_json(path, body)
        print("run {}/{} {} {} seed {} ({:.0f} s)".format(i + 1, len(runs), runs[i][0], runs[i][1], runs[i][2],
                                                           rec["seconds"]))
    return {"json": path, "summary": "第 {} 到 {} 次完成，累计 {} 次，本步 {:.0f} s".format(
        lo + 1, hi, len(recs), time.time() - t0)}


def group(recs, arch, name):
    return [r for r in recs if r["arch"] == arch and r["training"] == name]


def run_band():
    """The tolerance bands from the paired runs, written once."""
    TASK.freeze_check(P_S1)
    if os.path.exists(P_BAND):
        raise RuntimeError("the band is written already")
    if os.path.exists(P_UNPAIRED):
        raise RuntimeError("unpaired runs exist before the band")
    recs = T.load_json(P_PAIRED)["runs"]
    if len(recs) != len(plan("P")):
        raise RuntimeError("{} paired runs recorded, {} planned".format(len(recs), len(plan("P"))))
    bands = {a: {n: band_of(group(recs, a, n)) for n in paired_names(a)} for a in ARCH_LIST}
    rule = {"conf": CONF, "size": SIZE_W, "scatter_factor_10": scatter_factor(10), "cells": list(CELLS)}
    T.write_json(P_BAND, {"bands": bands, "rule": rule, "n_paired_runs": len(recs),
                          "paired_runs_sha256": T.sha256_file(P_PAIRED), "script_sha256": TASK.script_sha256()})
    widest = max(b[c]["half"] for a in bands.values() for b in a.values() for c in CELLS)
    return {"json": P_BAND, "summary": "容许带写出：{} 种网络，最宽的半宽 {:.3f}".format(len(bands), widest)}


def spread(recs, key):
    v = np.array([r["test"].get(key) if r["test"].get(key) is not None else float("nan") for r in recs],
                 dtype=np.float64)
    v = v[np.isfinite(v)]
    out = {"n_finite": int(v.size)}
    if v.size:
        out.update({"mean": float(v.mean()), "sd": float(v.std()), "min": float(v.min()), "max": float(v.max())})
    return out


def summary_rows(paired, bands, unpaired):
    """Per network: the band, the paired runs against the truth, the unpaired runs against the band, the
    sample-only checks, the other readings, and one line per unpaired run."""
    rows = []
    for arch in ARCH_LIST:
        band = bands[arch]["paired"]
        u = group(unpaired, arch, "unpaired")
        row = {"arch": arch, "band": band,
               "paired_at_truth": tally(group(paired, arch, "paired"), band, 1.0),
               "unpaired_in_band": tally(u, band),
               "readings": {n: {k: spread(group(paired, arch, n), k) for k in READINGS} for n in paired_names(arch)}}
        row["readings"]["unpaired"] = {k: spread(u, k) for k in READINGS}
        flags = [pass_sample(r) for r in u]
        row["unpaired_sample"] = {"n_pass": int(sum(flags)), "line": sample_line(len(sample_values(u[0]))) if u else None,
                                  "n_pass_and_in_band": int(sum(a and b for a, b in zip(flags, row["unpaired_in_band"]["found"])))}
        if "paired_nll" in bands[arch]:      # recorded next to the verdict; not the verdict
            row["band_paired_nll"] = bands[arch]["paired_nll"]
            row["paired_nll_at_truth"] = tally(group(paired, arch, "paired_nll"), bands[arch]["paired_nll"], 1.0)
            row["unpaired_in_band_paired_nll"] = tally(u, bands[arch]["paired_nll"])
        row["runs"] = [{"seed": r["seed"], "cells": cells_of(r), "in_band": f, "sample_z_max": sample_z_max(r),
                        "pass_sample": p, "model": r["model"]["file"]}
                       for r, f, p in zip(u, row["unpaired_in_band"]["found"], flags)]
        rows.append(row)
    return rows


def block_lines(s1, n_paired, n_unpaired, rows):
    lines = ["IDN-B6：配对 {}/{}，无配对 {}/{}；设备 {}；{}".format(
        n_paired, len(plan("P")), n_unpaired, len(plan("U")), T.get(s1, "device"), T.get(s1, "train_version"))]
    lines.append("S1 判据 {}；idn_train 已知答案 {} 项".format(T.get(s1, "criteria"), T.get(s1, "K3", "n_items")))
    lines.append("规则：置信水平 {}；要紧的大小 {:.3f}；十次配对训练的散布乘 {:.3f}；一种网络过半的训练落在带内算找到"
                 .format(CONF, SIZE_W, scatter_factor(10)))
    lines.append("每种网络三行。第一行：容许带（中心 ± 半宽），顺序 " + "、".join(CELL_WORD[c] for c in CELLS)
                 + "。第二行：配对训练落在真值的带内的次数与判定。第三行：无配对训练落在带内的次数与判定 | "
                 "样本检查通过的次数 | 两者都满足的次数 | 四个格合在一起的宽度比（平均 ± 种子间标准差）")
    nan = float("nan")
    for row in rows:
        lines.append("{} 容许带 {}".format(row["arch"], "，".join(
            "{:.3f} ± {:.3f}".format(row["band"][c]["center"], row["band"][c]["half"]) for c in CELLS)))
        p, u = row["paired_at_truth"], row["unpaired_in_band"]
        lines.append("{} 配对 {}/{} {}".format(row["arch"], p["k"], p["n"], p["verdict"]))
        w = row["readings"]["unpaired"]["width_ratio"]
        lines.append("{} 无配对 {}/{} {} | {} | {} | {:.3f} ± {:.3f}".format(
            row["arch"], u["k"], u["n"], u["verdict"], row["unpaired_sample"]["n_pass"],
            row["unpaired_sample"]["n_pass_and_in_band"], w.get("mean", nan), w.get("sd", nan)))
        if "unpaired_in_band_paired_nll" in row:
            q, v = row["paired_nll_at_truth"], row["unpaired_in_band_paired_nll"]
            lines.append("{} 另记（以最大似然的配对训练为参照，不进判定）：配对 {}/{} {}；无配对 {}/{} {}".format(
                row["arch"], q["k"], q["n"], q["verdict"], v["k"], v["n"], v["verdict"]))
    return lines


def run_s5():
    s1 = T.load_json(P_S1) if os.path.exists(P_S1) else None
    paired = T.load_json(P_PAIRED)["runs"] if os.path.exists(P_PAIRED) else []
    unpaired = T.load_json(P_UNPAIRED) if os.path.exists(P_UNPAIRED) else {"runs": []}
    rows, band_sha = [], None
    if os.path.exists(P_BAND):
        band_sha = T.sha256_file(P_BAND)
        if unpaired["runs"] and unpaired["band_sha256"] != band_sha:
            raise RuntimeError("the band file is not the one the unpaired runs saw")
        rows = summary_rows(paired, T.load_json(P_BAND)["bands"], unpaired["runs"])
    rule = {"conf": CONF, "size": SIZE_W, "scatter_factor_10": scatter_factor(10), "half_share": HALF_SHARE,
            "n_block": N_BLOCK}
    T.write_json(P_SUM, {"rows": rows, "rule": rule, "n_paired": len(paired), "n_unpaired": len(unpaired["runs"]),
                         "band_sha256": band_sha, "script_sha256": TASK.script_sha256()})
    lines = block_lines(s1, len(paired), len(unpaired["runs"]), rows)
    lines.append("模型文件 {} 个，在 models\\ 下（不进 git）".format(
        len([f for f in os.listdir(P_MODELS) if f.endswith(".pt")]) if os.path.isdir(P_MODELS) else 0))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_SUM, "summary": "收尾块写出，共 {} 行".format(len(lines))}


EXPECT = {
    "S1": "九项输入 sha256 相符，对照用的旧训练文件是 IDN-B5 跑过的那一份；新网络的四条已知答案通过，三种旧网络在新旧训练文件下参数与输出相同；世界 438168 / 385185、同号 0、三份 154147 / 153873 / 77165；两个模块的已知答案通过；idn_train 在步长 20 的真实世界上的已知答案通过；判据的已知答案通过，种子不与 IDN-B4、IDN-B5 重复；all_pass 为真",
    "smoke": "步长 20 的世界上 2 次各 30 步，读数与损失都是有限数；第一次带完整打分；每个存下的模型读回后读数相同；旧网络在新旧训练文件下训练结果相同",
    "band": "10 次配对训练都在；S3_band.json 写出（只写这一次）",
    "S5": "S5_summary.json 与 IDN-B6_CLOSING_BLOCK.txt 写出",
}

STEPS = {"S1": run_s1, "smoke": run_smoke}
for _phase, _after in (("P", "band"), ("U", "S5")):
    for _k, (_lo, _hi) in enumerate(chunks(_phase)):
        _name = "{}_{:02d}".format(_phase, _k + 1)
        STEPS[_name] = functools.partial(run_chunk, _phase, _k)
        EXPECT[_name] = "{}第 {} 到 {} 次训练完成并写进 JSON，模型存下".format(
            "配对" if _phase == "P" else "无配对", _lo + 1, _hi)
    STEPS[_after] = run_band if _after == "band" else run_s5

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
