# -*- coding: utf-8 -*-
"""G3 driver -- the injection test of the twelve-parameter fit (pre-registration section 6, frozen 2026-11-26,
with the clarifications K1 to K7 of 2026-11-27).  Everything runs on the graphics card.

Run only as: "<PY>" -B "<OUT>\\g3.py" --step <name>      (the names and their order are in the task book)

Libraries used as they are, by sha256: task_book/G3_payload/g3fit.py, g3fit2.py, g3fit3.py, g3fit3_gpu.py.
New here: g3core.py (beside this file).  Random numbers of the models and pseudo-data are made on the device
(G3FIT3_GPU_RNG = torch); step S1 alone uses numpy numbers, to compare the device with the CPU code.
This is the driver of the rerun G3-r (output folder studies/G3-r).  The first formal run (studies/G3, kept
as a record) stopped in step CEN before any pseudo-experiment.  Deviation D1 of 2026-11-27 (g3core.py) is the
one change of method; by Ziqing's decision the seeds are those of the first formal run, so every step before
CEN and every centre that reaches 1e-3 repeats that run.  No seed of this file is used by a sandbox.
"""
import glob
import json
import os
import sys
import time

import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
P_LIB = os.path.join(ROOT, "task_book", "G3_payload")
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
sys.path.insert(0, P_LIB)
sys.path.insert(0, P_HERE)

# 0: the task.  The author's run-throughs (other seeds): 1 thinned pools and few pseudo-experiments; 2 full pools
# and few; 3 full pools and the full numbers.  Never set in the task.
SANDBOX = int(os.environ.get("G3F_SANDBOX", "0"))
STEP_ARG = sys.argv[sys.argv.index("--step") + 1] if "--step" in sys.argv[:-1] else ""
os.environ["G3FIT3_SMOKE"] = "20" if SANDBOX == 1 else "1"
os.environ["G3FIT3_GPU_RNG"] = "numpy" if STEP_ARG == "S1" else "torch"

import taskkit as T  # noqa: E402
import torch  # noqa: E402
import g3fit as G  # noqa: E402
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import g3core as C  # noqa: E402
from scipy import stats as sps  # noqa: E402

LIBS = (("g3fit.py", "caafb35f8f586225150b72ca6d7053c433485c06beea6888aaefbb5094999128"), ("g3fit2.py", "fa8fbef3e051ab71fb43882732867754f95939d5b88e69a7225d5362f96998ea"), ("g3fit3.py", "272a41bfa41128474e904cf8d7524997128c95aaa5dad433fc5762ba714c9da3"), ("g3fit3_gpu.py", "c03b556b6a7b9416038af63761ae590d04df09d8676ce2d10b603d739590fa41"))
P_FND6B = os.path.join(ROOT, "_audit", "FND6b", "S4_eval.json")
TASK = T.Task("G3-r", P_HERE, [os.path.abspath(__file__), os.path.join(P_HERE, "g3core.py")])
P_PARTS = TASK.path("parts")
P_S1, P_POOL, P_ASM, P_RUNS = TASK.path("S1_checks.json"), TASK.path("S2_pool.json"), TASK.path("S3_assemble.json"), TASK.path("S4_runs.json")
P_FS, P_OOF, P_OOF2, P_VERDICT = TASK.path("S6_fullsim.json"), TASK.path("S7_forms.json"), TASK.path("S8_two_errors.json"), TASK.path("S9_verdict.json")

OFF = 7000000 if SANDBOX else 0
SEED = {k: v + OFF for k, v in {"ka": 81200001, "equal": 81200501, "ref1": 81201001, "ref2": 81202001, "out1": 81203001,
                                "out2": 81204001, "vm": 81210000, "vm_fs": 81215000, "cut": 81220001, "tail": 81230001,
                                "pe": 81300000}.items()}
FULL = SANDBOX in (0, 3)
N200, N50 = (200, 50) if FULL else (8, 4)
N_VM, N_VMF = (200, 100) if FULL else (24, 12)
VM_STEPS = 2
PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")
SIGNS = (1.0, -1.0, 1.0, -1.0)
FS_PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1")
ORIGINAL = (("orig_a", "a", 1.0e-3), ("orig_c", "c", 1.0e-3), ("orig_kappa", "kappa", 0.05))
FORMS = ("a", "b", "c", "d")
FORM_START = {"a": 0.05, "b": 2.0e-4}
EQUAL_LIMIT = 1.0e-3      # device against CPU, in errors of a statistic: one hundredth of the fit's stopping tolerance
RUNS = (["K_zero"] + ["K_{}_{}".format(p, i + 1) for p in PARS for i in range(4)] + ["S_zero"]
        + ["S_{}_{}".format(p, i + 1) for p in ("kappa_g0", "d_g0") for i in range(4)] + ["FAR_{}".format(p) for p in PARS]
        + ["Z_eps_g0_prior", "BEY_a", "BEY_kappa"] + ["OOF_{}".format(k) for k in FORMS])
GROUPS = {"PE_K_zero": [("K_zero", 0, N200)], "PE_S_zero": [("S_zero", 0, N200)], "PE_Z_eps": [("Z_eps_g0_prior", 0, N50)]}
for _p in PARS:
    GROUPS["PE_K_" + _p] = [("K_{}_{}".format(_p, i + 1), 0, N50) for i in range(4)]
for _p in ("kappa_g0", "d_g0"):
    GROUPS["PE_S_" + _p] = [("S_{}_{}".format(_p, i + 1), 0, N50) for i in range(4)]
for _i in range(3):
    GROUPS["PE_FAR_{}".format(_i + 1)] = [("FAR_" + p, 0, N50) for p in PARS[4 * _i:4 * _i + 4]]
for _k in ("a", "kappa"):               # these recompute J in every pseudo-experiment (about 11 s each): three commands
    for _i in range(3):
        GROUPS["PE_BEY_{}_{}".format(_k, _i + 1)] = [("BEY_" + _k, _i * N50 // 3, (_i + 1) * N50 // 3)]
for _k in FORMS:
    GROUPS["PE_OOF_" + _k] = [("OOF_" + _k, 0, N50)]
STACK = {}


# ----------------------------------------------------------------------------- shared pieces
def part(name):
    return os.path.join(P_PARTS, name)


def context(which="ZJ"):
    """Libraries set up, the pools on the device."""
    if "ctx" not in STACK:
        f = GG.setup()
        pools = {}
        if "Z" in which:
            pools["Z"] = G3.load_pool_z(part("pool_Z.npz"))
        if "J" in which:
            pools["J"] = G3.pool_j()
        STACK["ctx"] = {"f": f, "pools": pools, "P": {r: GG.pool_to_device(pools[r]) for r in pools}, "names": list(G.names())}
        if tuple(STACK["ctx"]["names"]) != PARS:
            raise RuntimeError("the parameter order of the library is not the one of this driver")
    return STACK["ctx"]


def prior():
    """Section 4: fsh2's priors with the endcap d widened to 2e-2."""
    return G.prior_sigma({"d_g1": 2.0e-2})


def ref_spec(name):
    return (("Z", "J") if name.startswith("ref") else ("Z",)), [SEED[name]], name.startswith("out")


def ref_models(name, ctx, which=None):
    """The models of a reference, rebuilt from its seed (the same models the REF step used)."""
    res_list, seed, outside = ref_spec(name)
    out = {}
    for i, res in enumerate(res_list):
        if which is None or res in which:
            mask = (~ctx["pools"]["Z"]["inF"]) if (outside and res == "Z") else None
            out[res] = GG.reference_model(res, ctx["P"][res], seed + [i], mask)
    return out


def load_npz(path):
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def load_vm(pattern="vm_*.npz", which="ZJ"):
    acc, idx = {r: [] for r in which}, []
    for p in sorted(glob.glob(part(pattern))):
        z = load_npz(p)
        for r in which:
            acc[r].append(z[r])
        idx.append(z["index"])
    idx = np.concatenate(idx)
    if np.unique(idx).size != idx.size:
        raise RuntimeError("a model index appears twice")
    return {r: np.concatenate(acc[r]) for r in which}, int(idx.size)


def save_cfg(name, cfg):
    keep = {k: v for k, v in cfg.items() if isinstance(v, np.ndarray)}
    np.savez(part("config_{}.npz".format(name)), which=cfg["which"], n_d=json.dumps(cfg["n_d"]), **keep)


def load_cfg(name):
    c = load_npz(part("config_{}.npz".format(name)))
    c["which"], c["n_d"] = str(c["which"]), json.loads(str(c["n_d"]))
    c["used"] = {r: c["used_" + r] for r in c["which"]}
    c["name"] = name
    return c


def n_part():
    return G3.N_F // G3.SMOKE // 10


def lazy_refs(names, ctx, which):
    """() -> the models of two references, built on first use and kept."""
    def get():
        if "refs" not in get.box:
            get.box["refs"] = [ref_models(n, ctx, which) for n in names]
        return get.box["refs"]
    get.box = {}
    return get


def done(*paths):
    for p in paths:
        if not os.path.exists(p):
            raise RuntimeError("an earlier step has not been done: {} is missing".format(os.path.basename(p)))


# ----------------------------------------------------------------------------- S1
def device_against_cpu(ctx_pools):
    """The same small model made by the CPU code and on the device with the same (numpy) random numbers: the
    numbers of entries per bin are identical and the statistics agree within EQUAL_LIMIT of their errors."""
    out, th = {}, np.array([3e-4, 0.04, 2e-4, -3e-4, 5e-4, 1e-3, -2e-4, -0.03, 4e-4, 1e-4, -6e-4, -1.5e-3])
    for i, (res, n_pairs, n_rep) in enumerate((("Z", 12000, 16), ("J", 1500, 300))):
        pool = ctx_pools[res]
        P = GG.pool_to_device(pool)
        seed = [SEED["equal"], i]
        idx = np.random.default_rng(seed + [51]).integers(0, pool["n"], n_pairs)
        wts = pool["w"][idx] if "w" in pool and not np.all(pool["w"] == 1.0) else None
        mc = G3.make_model(res, pool, idx, seed, n_rep=n_rep, groups=True, weights=wts)
        mg = GG.make_model(res, P, idx, seed, n_rep=n_rep, groups=True, weights=wts, piece=G3.PIECE)
        worst, other = 0.0, 0
        for t in (None, th):
            sc, sg = G3.model_sums(mc, t), GG.model_sums(mg, t)
            pop = sc[:, 9] >= 100
            with np.errstate(divide="ignore", invalid="ignore"):
                stc, cov = G3.stats3(res, sc)
                stg = G3.stats3(res, sg)[0]
                err = np.sqrt(np.stack([cov[:, k, k] for k in range(3)], axis=1) / sc[:, [9]])
            worst = max(worst, float(np.nanmax(np.abs(stg - stc)[pop] / err[pop])))
            other += int(np.count_nonzero(sg[:, 9] != sc[:, 9]))
        GG.free(mg)
        out[res] = {"pairs": n_pairs, "draws_per_pair": n_rep, "bins_with_another_count": other,
                    "largest_difference_of_a_statistic_in_errors": worst, "pass": bool(other == 0 and worst <= EQUAL_LIMIT)}
    return out


def run_s1():
    out = {"step": "S1", "sandbox": SANDBOX, "frozen": TASK.hashes(), "env": T.env_versions(("numpy", "scipy", "torch"))}
    out.update(T.check_inputs([(n, os.path.join(P_LIB, n), s) for n, s in LIBS]))
    out["device"] = {"cuda": bool(torch.cuda.is_available()), "name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                     "rng_of_this_step": GG.RNG}
    out["seeds"], out["runs"] = SEED, {r: SEED["pe"] + 1000 * i for i, r in enumerate(RUNS)}
    out["known_answers"] = C.known_answers(SEED["ka"])
    out["lines"] = C.lines_as_computed()
    crit = {"K1_inputs": bool(out["pass"]), "K2_device": bool(out["device"]["cuda"]),
            "K3_known_answers_0a_to_0d": bool(all(v["pass"] for v in out["known_answers"].values()))}
    out["device_against_cpu"] = None
    if all(crit.values()):
        GG.setup()
        out["device_against_cpu"] = device_against_cpu({"Z": G.fsh().world("Z"), "J": G3.pool_j()})
    crit["K4_device_equals_cpu"] = bool(out["device_against_cpu"] is not None and all(v["pass"] for v in out["device_against_cpu"].values()))
    out["criteria"], out["all_pass"] = crit, bool(all(crit.values()))
    T.write_json(P_S1, out)
    if not out["all_pass"]:
        raise RuntimeError("S1 criteria not all passed: {}".format(crit))
    return {"json": P_S1, "summary": "四条判据全过；已知答案 0(a) 到 0(d) 通过；显卡与 CPU 的统计量相差不超过 {:.1e} 倍误差".format(
        max(v["largest_difference_of_a_statistic_in_errors"] for v in out["device_against_cpu"].values()))}


# ----------------------------------------------------------------------------- pool, references, V_m
def run_pool():
    TASK.freeze_check(P_S1)
    os.makedirs(P_PARTS, exist_ok=True)
    f = GG.setup()
    pool, info = G3.build_pool_z()
    W, F = f.world("Z"), G3.sub_pool(pool, pool["inF"])
    info.update({"n_pool": int(pool["n"]), "n_inF": int(pool["inF"].sum()),
                 "world_F_identical": bool(all(np.array_equal(F[k], W[k]) for k in ("q", "pt", "gpt", "eta", "phi", "rpt", "reta", "rphi")))})
    G3.save_pool(part("pool_Z.npz"), pool)
    j = G3.pool_j()
    info["jpsi_pool"] = {"pairs": int(j["n"]), "effective_pairs": float(j["w"].sum() ** 2 / np.sum(j["w"] ** 2)) if "w" in j else None}
    crit = {"pairs_812985": bool(info["n_pool"] == 812985), "world_F_385185": bool(info["n_inF"] == 385185),
            "world_F_identical": info["world_F_identical"], "val_identical_to_pair_file": bool(info.get("val_identical_to_pair_file"))}
    info.update({"step": "POOL", "sandbox": SANDBOX, "criteria": crit, "all_pass": bool(all(crit.values()))})
    T.write_json(P_POOL, info)
    if not info["all_pass"]:
        raise RuntimeError("POOL criteria not all passed: {}".format(crit))
    return {"json": P_POOL, "summary": "Z 的池 {} 对，世界 F {} 对，与已有的对文件逐行相同".format(info["n_pool"], info["n_inF"])}


def run_ref(name):
    TASK.freeze_check(P_S1)
    done(P_POOL)
    res_list = ref_spec(name)[0]
    ctx = context("".join(res_list))
    out, t0 = {}, time.time()
    for res in res_list:
        model = ref_models(name, ctx, res)[res]
        for k, v in GG.reference_arrays(model).items():
            out["{}_{}".format(k, res)] = v
        GG.free(model)
    np.savez(part(name + ".npz"), **out)
    return {"json": None, "summary": "{}：{}，{:.0f} 秒；显存峰值 {:.1f} GiB".format(
        name, " ".join("{} {} 对 × {}".format(r, int(out["n_pairs_" + r]), int(out["n_rep_" + r])) for r in res_list),
        time.time() - t0, torch.cuda.max_memory_allocated() / 2 ** 30)}


def run_vm(k):
    TASK.freeze_check(P_S1)
    done(P_POOL)
    ctx = context()
    lo, hi = k * N_VM // VM_STEPS, (k + 1) * N_VM // VM_STEPS
    acc = {"Z": [], "J": []}
    for r in range(lo, hi):
        for i, res in enumerate("ZJ"):
            m = GG.model_for_pe(res, ctx["P"][res], [SEED["vm"], r, i])
            acc[res].append(GG.model_sums(m, None))
            GG.free(m)
    np.savez(part("vm_{:03d}_{:03d}.npz".format(lo, hi)), Z=np.array(acc["Z"]), J=np.array(acc["J"]), index=np.arange(lo, hi))
    return {"json": None, "summary": "模型 {} 到 {}（共 {} 份）在 θ = 0 处的和已存".format(lo, hi - 1, hi - lo)}


def run_vmf():
    TASK.freeze_check(P_S1)
    done(P_POOL)
    ctx = context("Z")
    outside = G3.sub_pool(ctx["pools"]["Z"], ~ctx["pools"]["Z"]["inF"])
    PO, acc = GG.pool_to_device(outside), []
    for r in range(N_VMF):
        idx = np.random.default_rng([SEED["vm_fs"], r, 5]).integers(0, outside["n"], n_part())
        m = GG.make_model("Z", PO, idx, [SEED["vm_fs"], r])
        acc.append(GG.model_sums(m, None))
        GG.free(m)
    np.savez(part("vmf_000_{:03d}.npz".format(N_VMF)), Z=np.array(acc), index=np.arange(N_VMF))
    return {"json": None, "summary": "全模拟世界的 {} 份模型（池外，每份 {} 对）已存".format(N_VMF, n_part())}


# ----------------------------------------------------------------------------- the zeroth step: configurations
def fnd6b_numbers():
    """The three single-parameter errors of FND6b as the author reads them from its record: injection over the
    square root of the expected chi2 increase (the three original injections).  Reported only."""
    with open(P_FND6B, "r", encoding="utf-8") as fh:
        e = json.load(fh)["expected_dchi2"]
    return {"a": [1.0e-3 / np.sqrt(x) for x in e["A"]], "kappa": [0.05 / np.sqrt(x) for x in e["kappa"]],
            "c": [1.0e-3 / np.sqrt(x) for x in e["c_all"]]}


def run_asm():
    TASK.freeze_check(P_S1)
    done(P_POOL, *[part(n + ".npz") for n in ("ref1", "ref2", "out1", "out2")])
    GG.setup()
    names, sig = list(G.names()), prior()
    r1, r2, o1, o2 = (load_npz(part(n + ".npz")) for n in ("ref1", "ref2", "out1", "out2"))
    vm, n_vm = load_vm()
    vmf, n_vmf = load_vm("vmf_*.npz", "Z")
    if n_vm != N_VM or n_vmf != N_VMF:
        raise RuntimeError("V_m sets incomplete: {} and {} models".format(n_vm, n_vmf))
    n_data = {r: C.N_DATA[r] // G3.SMOKE for r in "ZJ"}
    cfgs = {"K": C.build_cfg("ZJ", G3.SIZES["K"], r1, r2, sig, vm), "Z": C.build_cfg("Z", G3.SIZES["K"], r1, r2, sig, vm),
            "S": C.build_cfg("ZJ", G3.SIZES["S"], r1, r2, sig, vm)}
    # The table of the data sample size is written down (6.1 item 2) but no fit of G3 uses it.  The errors at
    # the data sample size, which only the report on form (d) needs, are computed on the bins of the
    # kernel-world table: the data's own table has more bins, and in some of them a model of the size used here
    # has too few entries for V_m.
    table_d = G3.table("ZJ", C.ref_read_all(r1, "ZJ", n_data), C.ref_read_all(r2, "ZJ", n_data))
    cfgs["D"] = C.build_cfg("ZJ", n_data, r1, r2, sig, vm, cfgs["K"]["used"])
    cfgs["F"] = C.build_cfg("Z", {"Z": n_part()}, o1, o2, sig, {"Z": vmf["Z"]}, {"Z": cfgs["S"]["used_Z"]})
    out = {"step": "ASM", "sandbox": SANDBOX, "names": names, "prior": sig, "models_V_m": n_vm, "models_V_m_fullsim": n_vmf,
           "configurations": {}, "tables": {}}
    for k, c in cfgs.items():
        save_cfg(k, c)
        out["configurations"][k] = C.readings(c)
        out["tables"][k] = {r: np.flatnonzero(c["used_" + r]) for r in c["which"]}
    out["tables"]["data_sample_size"] = {r: np.flatnonzero(table_d[r]) for r in "ZJ"}
    out["tables"]["D"] = "the bins of K (see the comment in run_asm)"
    for k in ("K", "D"):
        nd = G3.SIZES["K"] if k == "K" else n_data
        out["configurations"][k]["prior_times_0p5"] = C.tiers_with_scaled_prior("ZJ", nd, r1, r2, sig, vm, cfgs[k]["used"], 0.5)
        out["configurations"][k]["prior_times_2"] = C.tiers_with_scaled_prior("ZJ", nd, r1, r2, sig, vm, cfgs[k]["used"], 2.0)
    out["noise_of_J"] = C.noise_part(cfgs["K"], r1)
    out["single_parameter_errors_Z_only"] = {"this_run": C.single_parameter_errors(cfgs["Z"], names), "FND6b_as_read_by_the_author": fnd6b_numbers()}
    out["information_from_jpsi"] = C.information_without_jpsi(cfgs["K"], names)
    dev = float(np.max(np.abs(out["noise_of_J"]["ratio"] - 1.0)))
    crit = {"0f_two_code_paths_within_2_percent": bool(dev <= 0.02)}
    out["known_answer_0f"] = {"largest_relative_difference": dev, "limit": 0.02,
                              "note": "both paths read the same first reference model, so this compares two pieces of code, as 6.6 says"}
    out["criteria"], out["all_pass"] = crit, bool(all(crit.values()))
    T.write_json(P_ASM, out)
    if not out["all_pass"]:
        raise RuntimeError("ASM criteria not all passed: {}".format(crit))
    K = out["configurations"]["K"]
    return {"json": P_ASM, "summary": "核的世界 {} 个统计量（Z {} 格，J/ψ {} 格）；小样本 {} 个；全模拟一份 {} 个；√V_tot ÷ √V_stat {:.2f} 到 {:.2f}；0(f) 相差 {:.2e}".format(
        K["n_stat"], K["bins"]["Z"], K["bins"]["J"], out["configurations"]["S"]["n_stat"], out["configurations"]["F"]["n_stat"],
        float(np.min(K["ratio_tot_over_stat"])), float(np.max(K["ratio_tot_over_stat"])), dev)}


# ----------------------------------------------------------------------------- injections and their centres
def injection(cfg, par, mult_err, mult_prior, sign):
    i = PARS.index(par)
    t = np.zeros(12)
    t[i] = sign * min(mult_err * cfg["err"][i], mult_prior * cfg["prior"][i])
    return t


def both_groups(kind, value):
    return np.array([value if p.split("_")[0] == kind else 0.0 for p in PARS])


def run_cen():
    """The table of runs with the injected values and the expected centres, fixed before any pseudo-experiment."""
    TASK.freeze_check(P_S1)
    done(P_ASM)
    ctx = context()
    cfg = {k: load_cfg(k) for k in ("K", "S", "Z")}
    vm = load_vm()[0]
    ref2 = ref_models("ref2", ctx)
    stat2 = {k: C.ref2_stat_fn({r: ref2[r] for r in cfg[k]["which"]}, cfg[k]["used"]) for k in cfg}
    runs = {"K_zero": {"cfg": "K", "theta": np.zeros(12), "n": N200}, "S_zero": {"cfg": "S", "theta": np.zeros(12), "n": N200}}
    for p in PARS:
        for i, s in enumerate(SIGNS):
            runs["K_{}_{}".format(p, i + 1)] = {"cfg": "K", "theta": injection(cfg["K"], p, 3.0, 0.5, s), "par": p, "n": N50}
    for p in ("kappa_g0", "d_g0"):
        for i, s in enumerate(SIGNS):
            runs["S_{}_{}".format(p, i + 1)] = {"cfg": "S", "theta": injection(cfg["S"], p, 3.0, 0.5, s), "par": p, "n": N50}
    runs["Z_eps_g0_prior"] = {"cfg": "Z", "theta": injection(cfg["Z"], "eps_g0", 1.0e9, 1.0, 1.0), "par": "eps_g0", "n": N50}
    for p in PARS:                          # far from zero: + 10 errors, kept only where the rule of 6.5 allows
        i, t = PARS.index(p), np.zeros(12)
        t[i] = 10.0 * cfg["K"]["err"][i]
        runs["FAR_" + p] = {"cfg": "K", "theta": t, "par": p, "n": N50, "within_half_prior": bool(t[i] <= 0.5 * cfg["K"]["prior"][i])}
    for kind in ("a", "kappa"):
        runs["BEY_" + kind] = {"cfg": "K", "theta": both_groups(kind, 5.0) * cfg["K"]["prior"], "par": kind, "n": N50, "beyond": True}
    get = lazy_refs(("ref1", "ref2"), ctx, "ZJ")
    get.box["refs"] = [None, ref2]
    for name, r in runs.items():
        c = cfg[r["cfg"]]
        if not np.any(r["theta"] != 0.0) or r.get("within_half_prior") is False:
            r.update({"m": np.zeros(12), "active": bool(r.get("within_half_prior") is not False)})
            continue
        rec = None
        if r.get("beyond"):
            if get.box["refs"][0] is None:
                get.box["refs"][0] = ref_models("ref1", ctx)
            rec = C.recompute_fn(c, get, vm)
        try:
            cen = C.centre(r["theta"], stat2[r["cfg"]], c, rec, label=name)
        except RuntimeError as exc:
            raise RuntimeError("run {}: {}".format(name, exc))
        r.update({"m": cen["theta_hat"], "centre_fits": int(cen["n_fits"]), "centre_recomputed": bool(cen["recomputed"]),
                  "prior_shift": (cen["theta_hat"] - r["theta"]) / cen["err"], "active": True,
                  "centre_is_a_midpoint": bool("midpoint" in cen),
                  "centre_half_distance": cen["midpoint"]["largest_half_distance"] if "midpoint" in cen else 0.0})
        if name.startswith("FAR_"):
            r["active"] = bool(abs(r["prior_shift"][PARS.index(r["par"])]) < 0.1)
    for i, name in enumerate(RUNS):
        if name in runs:
            runs[name]["seed"] = SEED["pe"] + 1000 * i
    far = [p for p in PARS if runs["FAR_" + p]["active"]]
    out = {"step": "CEN", "sandbox": SANDBOX, "runs": runs, "far_from_zero_list": far,
           "pseudo_experiments": int(sum(r["n"] for r in runs.values() if r["active"])) + 4 * N50,
           "centres_taken_as_midpoints": list(C.MIDPOINTS)}
    T.write_json(P_RUNS, out)
    return {"json": P_RUNS, "summary": "{} 个注入的预期中心算好；按偏离 D1 取中点的 {} 个{}；远离零的名单：{}；核的世界共 {} 个伪实验".format(
        sum(1 for r in runs.values() if r["active"]), len(C.MIDPOINTS),
        "".join("（{}，半距 {:.2e} 倍误差）".format(x["label"], x["largest_half_distance"]) for x in C.MIDPOINTS),
        " ".join(far) if far else "空", out["pseudo_experiments"])}


# ----------------------------------------------------------------------------- pseudo-experiments
def run_group(group):
    TASK.freeze_check(P_S1)
    done(P_RUNS)
    runs = T.load_json(P_RUNS)["runs"]
    ctx, vm, said = context(), None, []
    for name, lo, hi in GROUPS[group]:
        form = None
        if name.startswith("OOF_"):
            done(P_OOF)
            o = T.load_json(P_OOF)["forms"][name[-1]]
            r = {"cfg": "K", "theta": np.zeros(12), "m": np.zeros(12), "active": True, "seed": SEED["pe"] + 1000 * RUNS.index(name)}
            form = GG.make_form(name[-1], np.asarray(o["amp"]) if isinstance(o["amp"], list) else o["amp"], np.asarray(o["hw"]))
        else:
            r = runs[name]
        p_out = part("pe_{}_{:03d}_{:03d}.npz".format(name, lo, hi))
        if os.path.exists(p_out):
            raise RuntimeError("{} has output already: it is not run twice".format(os.path.basename(p_out)))
        if not r["active"]:
            said.append("{} 不在名单里".format(name))
            continue
        cfg = load_cfg(r["cfg"])
        if vm is None:
            vm = load_vm()[0]
        rec = C.recompute_fn(cfg, lazy_refs(("ref1", "ref2"), ctx, cfg["which"]), vm)
        t0 = time.time()
        pe = C.run_pes(cfg, {k: ctx["P"][k] for k in cfg["which"]}, np.asarray(r["theta"], dtype=np.float64), int(r["seed"]), lo, hi, form, rec)
        pe.update({"theta_star": np.asarray(r["theta"], dtype=np.float64), "m": np.asarray(r["m"], dtype=np.float64), "seed": np.array(int(r["seed"]))})
        np.savez(p_out, **pe)
        said.append("{} {} 个，{:.0f} 秒，未收敛 {}，重算 {}".format(name, hi - lo, time.time() - t0, int(np.sum(~pe["converged"])), int(np.sum(pe["recomputed"]))))
    return {"json": None, "summary": "；".join(said)}


def load_pe(name):
    files = sorted(glob.glob(part("pe_{}_*.npz".format(name))))
    if not files:
        return None
    zs = [load_npz(p) for p in files]
    out = {k: np.concatenate([z[k] for z in zs]) for k in ("b", "theta_hat", "chi2", "n_fits", "converged", "recomputed", "n_dropped", "err")}
    out.update({"m": zs[0]["m"], "theta_star": zs[0]["theta_star"]})
    if np.unique(out["b"]).size != out["b"].size:
        raise RuntimeError("a pseudo-experiment of {} appears twice".format(name))
    return out


# ----------------------------------------------------------------------------- the full-simulation world
def run_fs():
    TASK.freeze_check(P_S1)
    done(P_ASM)
    ctx = context("Z")
    cfg, sig = load_cfg("F"), prior()
    err, used = cfg["err"], cfg["used"]
    vmf = load_vm("vmf_*.npz", "Z")[0]
    injs = {"zero": np.zeros(12)}
    for p in FS_PARS:
        i, t = PARS.index(p), np.zeros(12)
        t[i] = min(3.0 * err[i], sig[i])
        injs[p] = t
    for name, kind, value in ORIGINAL:
        injs[name] = both_groups(kind, value)
    get = lazy_refs(("out1", "out2"), ctx, "Z")
    get.box["refs"] = [None, ref_models("out2", ctx)]
    rec = C.recompute_fn(cfg, get, vmf)
    stat2 = C.ref2_stat_fn(get.box["refs"][1], used)
    cen = {"zero": {"m": np.zeros(12), "fits": 0, "recomputed": False}}
    for k, t in injs.items():
        if k != "zero":
            if np.any(np.abs(t) > 2.0 * sig) and get.box["refs"][0] is None:
                get.box["refs"][0] = ref_models("out1", ctx)
            c = C.centre(t, stat2, cfg, rec, label="FS " + k)
            cen[k] = {"m": c["theta_hat"], "fits": int(c["n_fits"]), "recomputed": bool(c["recomputed"])}
    pool = ctx["pools"]["Z"]
    F = G3.sub_pool(pool, pool["inF"])
    PF = GG.pool_to_device(F)
    perm = np.random.default_rng(SEED["cut"]).permutation(F["n"])
    fits = {k: [] for k in injs}
    for p in range(10):
        idx = np.sort(perm[p::10])
        mdl = {"Z": GG.make_model("Z", PF, idx, [SEED["cut"], 100 + p])}
        for k, t in injs.items():
            obs = GG.pseudo_data("Z", PF, None, t, [0], fullsim_idx=idx)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = G3.fit3(G.flat({"Z": obs}, used), lambda th: GG.stat_vec(mdl, th, used), cfg["J"], cfg["C"], sig, err, recompute=rec)
            fits[k].append({"theta_hat": r["theta_hat"], "chi2": r["chi2"], "n_fits": r["n_fits"], "converged": r["converged"],
                            "recomputed": r["recomputed"], "n_dropped": r["n_dropped"], "pairs": int(idx.size)})
        GG.free(mdl["Z"])
    out = {"step": "FS", "sandbox": SANDBOX, "names": list(PARS), "pairs_per_part": n_part(), "sqrt_V_tot": err, "prior": sig,
           "centres_taken_as_midpoints": list(C.MIDPOINTS),
           "injections": {k: {"theta_star": injs[k], "m": cen[k]["m"], "centre_fits": cen[k]["fits"], "centre_recomputed": cen[k]["recomputed"],
                              "theta_hat": np.array([x["theta_hat"] for x in fits[k]]), "chi2": [x["chi2"] for x in fits[k]],
                              "n_fits": [x["n_fits"] for x in fits[k]], "converged": [x["converged"] for x in fits[k]],
                              "recomputed": [x["recomputed"] for x in fits[k]], "n_dropped": [x["n_dropped"] for x in fits[k]]} for k in injs}}
    T.write_json(P_FS, out)
    return {"json": P_FS, "summary": "全模拟的十份 × {} 个注入拟合完；零注入的 χ² 平均 {:.0f}（{} 个统计量）".format(
        len(injs), float(np.mean(out["injections"]["zero"]["chi2"])), int(cfg["J"].shape[0]))}


# ----------------------------------------------------------------------------- out-of-family forms
def reference_set():
    """chi2 of the reference set of question four: the zero-injection and per-parameter runs of the kernel world."""
    zero = load_pe("K_zero")["chi2"]
    rest = np.concatenate([load_pe("K_{}_{}".format(p, i + 1))["chi2"] for p in PARS for i in range(4)])
    ks = sps.ks_2samp(zero, rest)
    use_all = bool(ks.pvalue > 0.003)
    return (np.concatenate([zero, rest]) if use_all else zero), {"zero": int(zero.size), "rest": int(rest.size),
                                                                  "kolmogorov_p": float(ks.pvalue), "all_used": use_all}


def run_oof0():
    """Measured quantities, lambda, the amplitudes of the four forms and their noise-free shifts."""
    TASK.freeze_check(P_S1)
    done(P_RUNS, *[part("pe_K_{}_{}_000_{:03d}.npz".format(p, 4, N50)) for p in PARS])
    ctx = context()
    cfg = load_cfg("K")
    used, err = cfg["used"], cfg["err"]
    chi2, ref_info = reference_set()
    nu = int(cfg["J"].shape[0] - 12)
    lam0, lam = G3.lambda_target(nu, float(chi2.std(ddof=1)))
    pool = ctx["pools"]["Z"]
    F = G3.sub_pool(pool, pool["inF"])
    idx = np.arange(F["n"])
    ck, cf = G3.make_chunk("Z", F, idx, [SEED["tail"]]), G3.make_chunk("Z", F, idx, [SEED["tail"]], fullsim=True)
    hw, frac_k = G3.core_halfwidth(ck)
    frac_f = G3.tail_fraction(cf, hw)
    ratio = frac_f / frac_k
    t_meas = C.median_excess(cf, hw) / C.median_excess(ck, hw) - 1.0
    out = {"step": "OOF0", "sandbox": SANDBOX, "nu": nu, "reference_set": ref_info, "reference_chi2_mean": float(chi2.mean()),
           "reference_chi2_sd": float(chi2.std(ddof=1)), "lambda0": lam0, "lambda": lam, "half_width": hw,
           "tail_fraction_kernel": frac_k, "tail_fraction_fullsim": frac_f, "tail_fraction_ratio": ratio,
           "tail_length_measured": t_meas, "forms": {}}
    refs2 = ref_models("ref2", ctx)

    def refit(form):
        with np.errstate(divide="ignore", invalid="ignore"):
            fs = GG.stat_vec(refs2, np.zeros(12), used, form)
        return C.centre(None, C.ref2_stat_fn(refs2, used), cfg, None, form_stats=fs, label="noise-free refit of a form")

    for kind in FORMS:
        if kind in FORM_START:
            amp, c, hist = C.solve_amplitude(refit, kind, hw, lam, FORM_START[kind])
        else:
            amp, hist = (t_meas if kind == "c" else np.minimum(ratio, 1.0)), None
            c = refit(GG.make_form(kind, amp, hw))
        out["forms"][kind] = {"amp": amp, "hw": hw, "chi2_increment": c["chi2_exact"], "shift": c["theta_hat"] / err,
                              "theta": c["theta_hat"], "history": hist}
    out["centres_taken_as_midpoints"] = list(C.MIDPOINTS)
    T.write_json(P_OOF, out)
    return {"json": P_OOF, "summary": "参照集合 {} 个；λ = {:.1f}；尾部比例之比 {}；量到的尾部长短 {}；幅度 a {:.4g}、b {:.4g}".format(
        int(chi2.size), lam, np.round(ratio, 3).tolist(), np.round(t_meas, 3).tolist(), out["forms"]["a"]["amp"], out["forms"]["b"]["amp"])}


def run_oof2():
    """The amplitude at which the most shifted parameter is shifted by two errors, forms (a), (b), (c); and the
    shift of (d) in errors of the data sample size."""
    TASK.freeze_check(P_S1)
    done(P_OOF)
    ctx = context()
    cfg, o = load_cfg("K"), T.load_json(P_OOF)
    used, err, hw = cfg["used"], cfg["err"], np.asarray(o["half_width"])
    refs2 = ref_models("ref2", ctx)

    def refit(form):
        with np.errstate(divide="ignore", invalid="ignore"):
            fs = GG.stat_vec(refs2, np.zeros(12), used, form)
        return C.centre(None, C.ref2_stat_fn(refs2, used), cfg, None, form_stats=fs, label="noise-free refit of a form")

    out = {"step": "OOF2", "sandbox": SANDBOX, "forms": {}}
    for kind in ("a", "b"):
        top = float(o["forms"][kind]["amp"])
        grid = [top / 10.0 * 2.0 ** i for i in range(4)] + [top]
        out["forms"][kind] = C.two_error_amplitude(refit, kind, hw, grid, err)
    out["forms"]["c"] = C.two_error_amplitude(refit, "c", hw, C.T_GRID_C, err)
    t_meas = np.asarray(o["forms"]["c"]["amp"], dtype=np.float64)
    if out["forms"]["c"]["reached"]:
        out["forms"]["c"]["times_the_measured_amplitude"] = (out["forms"]["c"]["amplitude"] / np.abs(t_meas)).tolist()
    err_d = load_cfg("D")["err"]
    out["forms"]["d"] = {"shift_in_errors_of_this_sample": np.asarray(o["forms"]["d"]["theta"]) / err,
                         "shift_in_errors_of_the_data_sample_size": np.asarray(o["forms"]["d"]["theta"]) / err_d}
    out["centres_taken_as_midpoints"] = list(C.MIDPOINTS)
    T.write_json(P_OOF2, out)
    return {"json": P_OOF2, "summary": "恰好偏 2 倍误差的幅度：" + "；".join(
        "{} {}".format(k, "{:.4g}".format(out["forms"][k]["amplitude"]) if out["forms"][k]["reached"] else "达不到") for k in ("a", "b", "c"))}


# ----------------------------------------------------------------------------- the verdict
def judge_kernel(runs, cfgs):
    """Criteria 0(e), 1, 2, 3 and the small-sample and far-from-zero lines."""
    out, merged, counts = {}, [], {"not_converged": {}, "recomputed": {}, "dropped": {}}
    pes = {}
    for name in runs:
        pe = load_pe(name) if runs[name]["active"] else None
        if pe is not None:
            pes[name] = pe
            counts["not_converged"][name] = int(np.sum(~pe["converged"]))
            counts["recomputed"][name] = int(np.sum(pe["recomputed"]))
            counts["dropped"][name] = int(np.sum(pe["n_dropped"]))
    for key, cfg in (("K_zero", "K"), ("S_zero", "S")):
        out["0e_" + key] = C.zero_test(C.pulls_of(pes[key], pes[key]["m"]), cfgs[cfg]["V_tot"])
    crit1 = {}
    for world, pars in (("K", PARS), ("S", ("kappa_g0", "d_g0"))):
        for p in pars:
            i = PARS.index(p)
            pl, sg = [], []
            for k in range(4):
                pe = pes["{}_{}_{}".format(world, p, k + 1)]
                pl.append(C.pulls_of(pe, pe["m"])[:, i])
                sg.append(np.full(pl[-1].size, np.sign(pe["theta_star"][i])))
            pl, sg = np.concatenate(pl), np.concatenate(sg)
            crit1[world + "_" + p] = C.count_lines(pl, 200, sg)
            if world == "K":
                merged.append(pl)
    merged = np.concatenate(merged)
    n_in = int(np.sum(np.abs(merged) <= 1.0))
    crit1["merged"] = {"n": int(merged.size), "in1": n_in, "limits": list(C.MERGED_IN1),
                       "pass": bool(merged.size == 2400 and C.MERGED_IN1[0] <= n_in <= C.MERGED_IN1[1])}
    out["criterion_1"] = crit1
    out["far_from_zero"] = {}
    for p in PARS:
        if "FAR_" + p in pes:
            pe = pes["FAR_" + p]
            out["far_from_zero"][p] = C.count_lines(C.pulls_of(pe, pe["m"])[:, PARS.index(p)], 50)
    pe = pes["Z_eps_g0_prior"]
    pl = C.pulls_of(pe, pe["m"])
    out["criterion_2"] = {p: C.count_lines(pl[:, i], 50) for i, p in enumerate(PARS)}
    out["criterion_2"]["eps_g0_mean_of_the_recovered_value"] = float(pe["theta_hat"][:, PARS.index("eps_g0")].mean())
    out["criterion_2"]["eps_g0_injected"] = float(pe["theta_star"][PARS.index("eps_g0")])
    out["criterion_3"] = {}
    for kind in ("a", "kappa"):
        pe = pes["BEY_" + kind]
        pl = C.pulls_of(pe, pe["m"])
        row = {"not_converged": int(np.sum(~pe["converged"])), "recomputed": int(np.sum(pe["recomputed"])), "n": int(pl.shape[0])}
        for g in ("g0", "g1"):
            mean = float(pl[:, PARS.index(kind + "_" + g)].mean())
            row[kind + "_" + g] = {"mean_pull": mean, "pass": bool(abs(mean) <= C.LINES[50]["mean"])}
        row["pass"] = bool(row[kind + "_g0"]["pass"] and row[kind + "_g1"]["pass"] and row["not_converged"] <= 5 and row["n"] == 50)
        out["criterion_3"][kind] = row
    out["counts"] = counts
    return out


def judge_fullsim():
    fs = T.load_json(P_FS)
    inj, zero = fs["injections"], np.array(fs["injections"]["zero"]["theta_hat"])
    c4 = {}
    for k, r in inj.items():
        if k == "zero":
            continue
        th, t, m = np.array(r["theta_hat"]), np.array(r["theta_star"]), np.array(r["m"])
        for i in np.flatnonzero(t != 0.0):
            diff = th[:, i] - zero[:, i]
            D, e = float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(diff.size))
            judged = bool(0.10 * abs(t[i]) >= 3.0 * e)
            c4["{}:{}".format(k, PARS[i])] = {"theta_star": float(t[i]), "D": D, "e": e, "m": float(m[i]), "tolerance": float(0.10 * abs(t[i]) + e),
                                              "judged": judged, "pass": bool((not judged) or abs(D - m[i]) <= 0.10 * abs(t[i]) + e)}
    mean, e = zero.mean(axis=0), zero.std(axis=0, ddof=1) / np.sqrt(zero.shape[0])
    c5 = {p: {"mean": float(mean[i]), "error": float(e[i]), "in_errors": float(mean[i] / e[i]), "beyond_the_line": bool(abs(mean[i] / e[i]) > C.LIM_C5)}
          for i, p in enumerate(PARS) if p.split("_")[0] != "eps"}
    return {"criterion_4": c4, "criterion_5_reported_not_judged": c5,
            "not_converged": int(sum(not x for r in inj.values() for x in r["converged"])),
            "recomputed": int(sum(bool(x) for r in inj.values() for x in r["recomputed"]))}


def judge_forms(cfg):
    o = T.load_json(P_OOF)
    chi2 = reference_set()[0]
    out = {}
    for kind in FORMS:
        pe = load_pe("OOF_" + kind)
        p = C.p_values(pe["chi2"], chi2)
        shift = (pe["theta_hat"] / pe["err"]).mean(axis=0)
        worst = float(np.max(np.abs(shift)))
        out[kind] = {"amplitude": o["forms"][kind]["amp"], "mean_shift": shift, "largest_mean_shift": worst, "median_p": float(np.median(p)),
                     "n_p_below_0p05": int(np.sum(p < 0.05)), "n": int(p.size), "noise_free_shift": o["forms"][kind]["shift"],
                     "not_passed": bool(worst > 2.0 and np.median(p) >= 0.05)}
    return out


def run_rep():
    TASK.freeze_check(P_S1)
    done(P_ASM, P_RUNS, P_FS, P_OOF, P_OOF2)
    GG.setup()
    runs = T.load_json(P_RUNS)["runs"]
    cfgs = {k: load_cfg(k) for k in ("K", "S", "Z")}
    out = {"step": "REP", "sandbox": SANDBOX, "kernel_world": judge_kernel(runs, cfgs), "full_simulation": judge_fullsim(),
           "forms": judge_forms(cfgs["K"])}
    kw, fs = out["kernel_world"], out["full_simulation"]
    s1, asm = T.load_json(P_S1), T.load_json(P_ASM)
    v = {"0_abcd": bool(s1["criteria"]["K3_known_answers_0a_to_0d"]), "0_e": bool(kw["0e_K_zero"]["pass"]),
         "0_e_small_sample": bool(kw["0e_S_zero"]["pass"]), "0_f": bool(asm["criteria"]["0f_two_code_paths_within_2_percent"]),
         "criterion_1": bool(all(x["pass"] for k, x in kw["criterion_1"].items() if k.startswith("K_") or k == "merged")),
         "small_sample": bool(all(x["pass"] for k, x in kw["criterion_1"].items() if k.startswith("S_"))),
         "far_from_zero": bool(all(x["pass"] for x in kw["far_from_zero"].values())),
         "criterion_2": bool(all(x["pass"] for k, x in kw["criterion_2"].items() if isinstance(x, dict))),
         "criterion_3": bool(all(x["pass"] for x in kw["criterion_3"].values())),
         "criterion_4": bool(all(x["pass"] for x in fs["criterion_4"].values())),
         "forms": bool(not any(x["not_passed"] for x in out["forms"].values()))}
    out["verdict_items"] = v
    out["G3_passed"] = bool(all(v.values()))
    out["judged_with_the_lines_of_the_task"] = bool(FULL)
    out["seeds_of_the_task"] = bool(not SANDBOX)
    out["totals"] = {"not_converged": int(sum(kw["counts"]["not_converged"].values())), "recomputed": int(sum(kw["counts"]["recomputed"].values())),
                     "statistics_dropped": int(sum(kw["counts"]["dropped"].values()))}
    T.write_json(P_VERDICT, out)
    return {"json": P_VERDICT, "summary": "G3 {}；各项：{}".format("通过" if out["G3_passed"] else "不通过", v)}


def run_s5():
    load = lambda p: T.load_json(p) if os.path.exists(p) else None
    s1, asm, runs, v = load(P_S1), load(P_ASM), load(P_RUNS), load(P_VERDICT)
    n_pe = len(glob.glob(part("pe_*.npz")))
    lines = ["G3：S1 判据 {}".format(T.get(s1, "criteria")),
             "第零步：{}；核的世界统计量 {}；0(f) 相差 {}".format(T.get(asm, "criteria"), T.get(asm, "configurations", "K", "n_stat"),
                                                   T.cell(asm is not None, T.get(asm, "known_answer_0f", "largest_relative_difference"), "{:.2e}")),
             "注入表：{}；远离零的名单 {}".format("已定" if runs is not None else "未完成", T.get(runs, "far_from_zero_list")),
             "伪实验的文件 {} 个；全模拟 {}；形式 {}".format(n_pe, "已做" if os.path.exists(P_FS) else "未完成", "已做" if os.path.exists(P_OOF) else "未完成")]
    if v is not None:
        lines.append("各项：{}".format(v["verdict_items"]))
        lines.append("未收敛 {}；重算过 J 的 {}；去掉的统计量 {}；全模拟上未收敛 {}".format(
            v["totals"]["not_converged"], v["totals"]["recomputed"], v["totals"]["statistics_dropped"], v["full_simulation"]["not_converged"]))
        lines.append("G3 {}（{}）；S9_verdict.json sha256 {}".format("通过" if v["G3_passed"] else "不通过",
                                                             ("按任务的线判" if v["seeds_of_the_task"] else "沙盒的种子，按任务的线判") if v["judged_with_the_lines_of_the_task"] else "沙盒，线不适用", T.sha256_file(P_VERDICT)))
    else:
        lines.append("判定：没有做")
    lines.append("修正次数 {}".format(TASK.fixes()["n"]))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    print(TASK.write_block(lines))
    return {"json": P_S1 if s1 is not None else None, "summary": "收尾块写出，共 {} 行".format(len(lines))}


STEPS = {"S1": run_s1, "POOL": run_pool, "VMF": run_vmf, "ASM": run_asm, "CEN": run_cen, "FS": run_fs, "OOF0": run_oof0, "OOF2": run_oof2,
         "REP": run_rep, "S5": run_s5}
EXPECT = {"S1": "库的 sha256 相符；显卡可用；已知答案 0(a) 到 0(d) 通过；同样的随机数下显卡与 CPU 的统计量相差不超过 0.001 倍误差、每格的条目数相同",
          "POOL": "Z 的池 812,985 对，世界 F 385,185 对，与已有的对文件逐行相同",
          "VMF": "全模拟世界用的 100 份模型的和存下",
          "ASM": "五张配置（核、只用 Z、小样本、全模拟的一份、数据的样本量）写出；A 正定；0(f) 两条代码路径相差在 2% 以内",
          "CEN": "每个注入的预期中心在 15 次之内到 10⁻³，或按偏离 D1 取两个点的中点（半距不超过 0.00707 倍误差）；远离零的名单按规则定出；注入表写成文件",
          "FS": "全模拟的十份、14 个注入各拟合一次，找回值存下",
          "OOF0": "参照集合的 χ²、λ、量到的尾部比例与长短、(a)(b) 的幅度（解到 λ 的 1% 以内）、四种形式无涨落的偏移",
          "OOF2": "(a)(b)(c) 恰好偏 2 倍误差的幅度或“达不到”；(d) 在数据样本量下的偏移",
          "REP": "各条判据的读数与 G3 是否通过写进 S9_verdict.json（通过与否都算这一步完成）",
          "S5": "G3-r_CLOSING_BLOCK.txt 写出"}
for _n in ("ref1", "ref2", "out1", "out2"):
    STEPS["REF_" + _n] = (lambda n=_n: run_ref(n))
    EXPECT["REF_" + _n] = "参考模型的和与 ±步长处的和存下"
for _k in range(VM_STEPS):
    STEPS["VM_{}".format(_k + 1)] = (lambda k=_k: run_vm(k))
    EXPECT["VM_{}".format(_k + 1)] = "独立模型在 θ = 0 处的和存下"
for _g in GROUPS:
    STEPS[_g] = (lambda g=_g: run_group(g))
    EXPECT[_g] = "这一组的伪实验各拟合一次，找回值、χ²、拟合次数、是否重算、去掉的统计量存下"

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
