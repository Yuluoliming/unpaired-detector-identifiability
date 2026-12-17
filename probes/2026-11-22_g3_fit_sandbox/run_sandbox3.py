# -*- coding: utf-8 -*-
"""Driver of the third sandbox of the multi-parameter fit (g3fit3.py).  Sandbox: its numbers are not results.

    python -B run_sandbox3.py <step> [options]
Steps: selftest, pool, xcheck, timing, ref --name ref1|ref2|out1|out2, vm --lo A --hi B, assemble,
       pe --run NAME --lo A --hi B, fs, oof, batch --jobs "<step args>;<step args>;..." --par N
Everything is written to parts3\\ next to this file (parts3_smoke\\ when G3FIT3_SMOKE > 1).
"""
import argparse
import json
import os
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

import g3fit as G      # noqa: E402
import g3fit2 as G2    # noqa: E402
import g3fit3 as G3    # noqa: E402

PARTS = os.path.join(HERE, "parts3" if G3.SMOKE == 1 else "parts3_smoke")
os.makedirs(os.path.join(PARTS, "logs"), exist_ok=True)
P_POOL = os.path.join(HERE, "parts3", "pool_Z.npz")
PY = sys.executable
THREADS = int(os.environ.get("G3FIT3_THREADS", "0"))
# what was expected of each step, written before the step was first run (appended to a file when it starts)
EXPECT = {}
RUNS = ["K_zero", "K_a_g0_p", "K_a_g0_m", "K_kappa_g0_p", "K_kappa_g0_m", "K_c_g1_p", "K_c_g1_m", "K_d_g0_p", "K_d_g0_m",
        "K_eps_g0_p", "K_eps_g0_m", "K_eps_g1_p", "K_eps_g1_m", "S_zero", "S_kappa_g0_p", "S_kappa_g0_m", "Z_eps_g0_prior",
        "K_oof_a", "K_oof_d", "K_kappa5", "T_zero"]


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def jdump(path, obj):
    def conv(o):
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (np.floating, np.integer, np.bool_)):
            return o.item()
        raise TypeError(type(o))
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=1, default=conv)


def jload(path):
    with open(path, encoding="utf-8") as fh:
        return json.load(fh)


def peak_gb():
    """Peak working set of this process in GB (Windows)."""
    try:
        import ctypes
        from ctypes import wintypes

        class PMC(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("PageFaultCount", wintypes.DWORD)] + [
                (k, ctypes.c_size_t) for k in ("PeakWorkingSetSize", "WorkingSetSize", "QuotaPeakPagedPoolUsage", "QuotaPagedPoolUsage",
                                               "QuotaPeakNonPagedPoolUsage", "QuotaNonPagedPoolUsage", "PagefileUsage", "PeakPagefileUsage")]
        pmc = PMC()
        pmc.cb = ctypes.sizeof(PMC)
        k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
        k32.GetCurrentProcess.restype = wintypes.HANDLE
        psapi.GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(PMC), wintypes.DWORD]
        psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
        return pmc.PeakWorkingSetSize / 2.0 ** 30
    except Exception:
        return float("nan")


def pools(which="ZJ"):
    out = {}
    if "Z" in which:
        out["Z"] = G3.load_pool_z(P_POOL)
    if "J" in which:
        out["J"] = G3.pool_j()
    return out


def prior():
    """Section 4: fsh2's priors with the endcap d widened to 2e-2."""
    return G.prior_sigma({"d_g1": 2.0e-2})


# ----------------------------------------------------------------------------- steps
def step_selftest(a):
    out = G3.self_test()
    for k, v in out.items():
        log(k, v)
    jdump(os.path.join(PARTS, "selftest.json"), out)


def step_pool(a):
    f = G3.setup(THREADS)
    t0 = time.time()
    pool, info = G3.build_pool_z()
    info["n_pool"] = pool["n"]
    info["n_inF"] = int(pool["inF"].sum())
    info["n_val"], info["n_test"] = int((pool["split"] == 1).sum()), int((pool["split"] == 2).sum())
    W = f.world("Z")
    F = G3.sub_pool(pool, pool["inF"])
    info["world_F_identical"] = {k: bool(np.array_equal(F[k], W[k])) for k in ("q", "pt", "gpt", "eta", "phi", "rpt", "reta", "rphi")}
    info["world_F_n"] = int(W["n"])
    info["seconds"] = time.time() - t0
    G3.save_pool(P_POOL, pool)
    jdump(os.path.join(PARTS, "pool_info.json"), info)
    log(json.dumps(info))


def step_xcheck(a):
    """My sums against g3fit2.sums2 (fsh2.sums with bins that follow theta) on fsh2's own draws."""
    f = G3.setup(THREADS)
    G.CACHE["n_rep"] = {"Z": 2, "J": 4}
    theta = np.array([3e-4, 0.04, 2e-4, -3e-4, 5e-4, 1e-3, -2e-4, -0.03, 4e-4, 1e-4, -6e-4, -1.5e-3])
    out = {}
    for res in "ZJ":
        m, ex = G.model(res), G2.extra(res)
        w = m["w"]
        mine = 0.0
        for k, d in enumerate(m["pre"]["draws"]):
            ch = {"n": w["n"], "pt": w["pt"], "gpt": w["gpt"], "q": d["q"], "eta": d["eta"], "phi": d["phi"], "pos1": d["pos1"],
                  "r": d["r"], "center": d["center"], "cosh": d["ch"], "sinh": d["sh"], "cdphi": d["cdphi"],
                  "eta_r": ex[k]["eta"], "j": ex[k]["j"], "cls": ex[k]["reconstructed"],
                  "w": None if np.all(w["w"] == 1.0) else w["w"], "sub": m["pre"]["sub"], "seed": [0]}
            mine = mine + G3.chunk_sums(res, ch, G.par4(theta), None, f.N_JK)
        theirs = G2.sums2(res, theta)[0]
        scale = np.maximum(np.abs(theirs), 1e-300)
        out[res] = {"max_rel_diff_9_sums": float(np.max(np.abs(mine[..., :9] - theirs) / scale)),
                    "entries": float(mine[..., 9].sum()), "sum_w": float(theirs[..., 0].sum())}
        # the sd statistic of fsh2 squared times n / (n - 1) must be my variance statistic
        tot = mine.sum(axis=0)
        st3, st2 = G3.stats3(res, tot)[0], f.stats_of(theirs.sum(axis=0), f.RES[res]["m"])[0]
        ok = np.isfinite(st3).all(axis=1) & np.isfinite(st2).all(axis=1) & (tot[:, 9] > 50)
        if res == "Z":
            out[res]["max_rel_diff_variance_vs_sd_squared"] = float(np.max(np.abs(st3[ok, 1] / (st2[ok, 1] ** 2 * tot[ok, 9] / (tot[ok, 9] - 1.0)) - 1.0)))
        out[res]["max_abs_diff_mean_and_Q"] = float(np.max(np.abs(st3[ok][:, [0, 2]] - st2[ok][:, [0, 2]])))
    # my kernel_center against idn_lib.kernel_center, and a chunk made twice from one seed
    P, s = G3.load_pool_z(P_POOL), f.stack()
    ch = G3.make_chunk("Z", P, np.arange(0, P["n"], 40), [G3.SEEDS["timing"], 77])
    ch2 = G3.make_chunk("Z", P, np.arange(0, P["n"], 40), [G3.SEEDS["timing"], 77])
    out["kernel_center_identical_to_idn_lib"] = bool(np.array_equal(ch["center"], s["L"].kernel_center(s["MC"], s["kernel"], ch)))
    out["same_seed_same_chunk"] = bool(all(np.array_equal(ch[k], ch2[k]) for k in ("r", "center", "eta_r", "j", "cls", "phi", "eta")))
    jdump(os.path.join(PARTS, "xcheck.json"), out)
    log(json.dumps(out))


def ref_spec(name):
    seed = [G3.SEEDS[name]]
    return (("Z", "J") if name.startswith("ref") else ("Z",)), seed, name.startswith("out")


def ref_models(name, P, which=None):
    """The models of a reference, rebuilt from its seed (identical to those of the ref step)."""
    res_list, seed, outside = ref_spec(name)
    return {res: G3.reference_model(res, P[res], seed + [i], (~P[res]["inF"]) if (outside and res == "Z") else None)
            for i, res in enumerate(res_list) if which is None or res in which}


def step_ref(a):
    f = G3.setup(THREADS)
    res_list, seed, outside = ref_spec(a.name)
    P = pools("".join(res_list))
    out, tm = {}, {}
    for i, res in enumerate(res_list):
        t0 = time.time()
        model = ref_models(a.name, P, res)[res]
        t1 = time.time()
        arr = G3.reference_arrays(model)
        tm[res] = {"build_s": t1 - t0, "25_evaluations_split_s": time.time() - t1}
        for k, v in arr.items():
            out[k + "_" + res] = v
        if a.name == "ref1":
            out["share_" + res] = np.array(variance_share(model))
        del model
        log(a.name, res, tm[res])
    np.savez(os.path.join(PARTS, a.name + ".npz"), **out)
    jdump(os.path.join(PARTS, a.name + "_timing.json"), {"timing": tm, "peak_gb": peak_gb()})


def variance_share(model):
    """Per cell and for the entries of the three statistics (m, (m - mean of the cell)^2, Q): the share of the
    variance of one entry that is fixed by the generator pair, 1 - (mean variance within a pair over its draws)
    / (variance over all entries), entries inside the window, weights of the pairs, pairs with at least two
    entries in the cell; the within-pair variance uses the divisor (entries - 1)."""
    f, res = G.fsh(), model["res"]
    cfg, per, n_pairs = f.RES[res], f.N_PHI * f.N_CLS[res], model["n_pairs"]
    cell, pid, xs, qs, ws = [], [], [], [], []
    for ch in model["chunks"]:
        b, m, p1, p2 = G3.chunk_entries(res, ch, f.par_zero())
        sel = np.flatnonzero((b >= 0) & (m >= cfg["win"][0]) & (m < cfg["win"][1]))
        cell.append(b[sel] // per)
        pid.append(ch["pid"][sel])
        xs.append(m[sel] - cfg["m"])
        i1, i2 = 1.0 / p1[sel], 1.0 / p2[sel]
        qs.append(np.where(ch["pos1"][sel], i1 - i2, i2 - i1))
        ws.append(np.ones(sel.size) if ch["w"] is None else ch["w"][sel])
    cell, pid, xs, qs, ws = (np.concatenate(v) for v in (cell, pid, xs, qs, ws))
    out = []
    for c in range(len(cfg["cells"])):
        k = cell == c
        p, w, x, q = pid[k], ws[k], xs[k], qs[k]
        mean_x = np.sum(w * x) / np.sum(w)
        row = []
        for v in (x, (x - mean_x) ** 2, q):
            cnt = np.bincount(p, minlength=n_pairs).astype(np.float64)
            s1, s2 = np.bincount(p, weights=v, minlength=n_pairs), np.bincount(p, weights=v * v, minlength=n_pairs)
            wp = np.bincount(p, weights=w, minlength=n_pairs) / np.maximum(cnt, 1.0)       # weight of the pair
            ok = cnt >= 2
            within = (s2[ok] - s1[ok] ** 2 / cnt[ok]) / (cnt[ok] - 1.0)                     # unbiased, per pair
            e_within = np.sum(wp[ok] * cnt[ok] * within) / np.sum(wp[ok] * cnt[ok])
            use = ok[p]
            mv = np.sum(w[use] * v[use]) / np.sum(w[use])
            total = np.sum(w[use] * (v[use] - mv) ** 2) / np.sum(w[use])
            row.append(1.0 - e_within / total)
        out.append(row)
    return out


def step_timing(a):
    """Alone: seconds per model draw, per evaluation of S, per pseudo-data sample; peak memory."""
    G3.setup(THREADS)
    P, out = pools(), {}
    seed = [G3.SEEDS["timing"]]
    theta = np.array([2e-4, 0.03, 2e-4, -2e-4, 3e-4, 1e-3, -2e-4, -0.02, 3e-4, 1e-4, -4e-4, -1e-3])
    models = {}
    for i, res in enumerate("ZJ"):
        t0 = time.time()
        models[res] = G3.model_for_pe(res, P[res], seed + [2, i])
        out["model_draw_s_" + res] = time.time() - t0
        ts = []
        for rep in range(3):
            t0 = time.time()
            G3.model_sums(models[res], theta * (rep + 1) / 3.0)
            ts.append(time.time() - t0)
        out["evaluation_s_" + res] = ts
        t0 = time.time()
        G3.pseudo_data(res, P[res], G3.SIZES["K"][res], theta, seed + [1, i])
        out["pseudo_data_s_" + res] = time.time() - t0
    out["peak_gb"] = peak_gb()
    out["threads"] = THREADS
    jdump(os.path.join(PARTS, "timing.json"), out)
    log(json.dumps(out))


def step_vm(a):
    """S_r(0) of independent models, each drawn as the model of a pseudo-experiment (6.2): sums of all bins."""
    G3.setup(THREADS)
    P = pools()
    acc = {"Z": [], "J": []}
    for r in range(a.lo, a.hi):
        t0 = time.time()
        for i, res in enumerate("ZJ"):
            m = G3.model_for_pe(res, P[res], [G3.SEEDS["vm"], r, i])
            acc[res].append(G3.model_sums(m, None))
            del m
        log("vm model", r, "%.1f s" % (time.time() - t0))
    np.savez(os.path.join(PARTS, "vm_%03d_%03d.npz" % (a.lo, a.hi)), Z=np.array(acc["Z"]), J=np.array(acc["J"]),
             index=np.arange(a.lo, a.hi))


def load_vm():
    import glob
    zs, js, ix = [], [], []
    for p in sorted(glob.glob(os.path.join(PARTS, "vm_*.npz"))):
        with np.load(p) as z:
            zs.append(z["Z"])
            js.append(z["J"])
            ix.append(z["index"])
    ix = np.concatenate(ix)
    if np.unique(ix).size != ix.size:
        raise RuntimeError("a model index appears twice")
    return {"Z": np.concatenate(zs), "J": np.concatenate(js)}, ix.size


def load_ref(name):
    with np.load(os.path.join(PARTS, name + ".npz")) as z:
        return {k: z[k] for k in z.files}


def build_cfg(name, which, n_d, r1, r2, sig, vm, used=None):
    """One configuration: table of bins, C, J, J2, the matrices of 6.4 and the readings of step 2."""
    a1 = {res: G3.ref_read(r1, res, n_d[res]) for res in which}
    a2 = {res: G3.ref_read(r2, res, n_d[res]) for res in which}
    used = G3.table(which, a1, a2) if used is None else used
    C = G3.covariance3(used, a1)
    J, J2 = G.flat({r: a1[r]["jac"] for r in which}, used, 2), G.flat({r: a2[r]["jac"] for r in which}, used, 2)
    ms = None if vm is None else G.flat({r: G3.stats3(r, vm[r])[0] for r in which}, used)
    if ms is not None and not np.isfinite(ms).all():
        raise RuntimeError("a model of the V_m set has a statistic that is not finite")
    alg = G3.algebra(J, J2, C, sig, ms)
    cfg = {"name": name, "which": which, "n_d": {r: int(n_d[r]) for r in which}, "J": J, "J2": J2, "C": C, "prior": sig,
           "S1_0": G.flat({r: a1[r]["stats"] for r in which}, used), "S2_0": G.flat({r: a2[r]["stats"] for r in which}, used)}
    for r in which:
        cfg["used_" + r] = used[r]
        cfg["expect_" + r] = a1[r]["expect"]
    cfg.update({k: v for k, v in alg.items()})
    return cfg, used


def cfg_readings(cfg, r1, used):
    """Numbers of step 2 for one configuration."""
    Ci, sig = np.linalg.inv(cfg["C"]), cfg["prior"]
    out = {"n_stat": int(cfg["J"].shape[0]), "bins": {r: int(used[r].sum()) for r in used},
           "fewest_expected_pairs": {r: float(cfg["expect_" + r][used[r]].min()) for r in used},
           "sqrt_V_stat": np.sqrt(np.diag(cfg["V_stat"])), "sqrt_V_m": np.sqrt(np.diag(cfg["V_m"])),
           "sqrt_V_tot": np.sqrt(np.diag(cfg["V_tot"])), "delivered": cfg["delivered"], "rho": cfg["rho"],
           "ratio_tot_over_stat": np.sqrt(np.diag(cfg["V_tot"]) / np.diag(cfg["V_stat"])),
           "plain_posterior": np.sqrt(np.diag(np.linalg.inv(cfg["F"] + cfg["Pinv"]))),
           "A_min_eigenvalue_over_max": float(np.min(np.linalg.eigvalsh(0.5 * (cfg["A"] + cfg["A"].T))) / np.max(np.linalg.eigvalsh(0.5 * (cfg["A"] + cfg["A"].T)))),
           "corr_a_eps": [float(cfg["V_tot"][0, 5] / np.sqrt(cfg["V_tot"][0, 0] * cfg["V_tot"][5, 5])),
                          float(cfg["V_tot"][6, 11] / np.sqrt(cfg["V_tot"][6, 6] * cfg["V_tot"][11, 11]))]}
    # T as fsh2 estimates it (pair jackknife) and from the chunks of draws, per resonance, in the metric of C
    T = {"pairs": 0.0, "draws": 0.0}
    for by in T:
        off = 0
        for r in used:
            nst = 3 * int(used[r].sum())
            dev = G.flat({r: G3.jac_dev(r1, r, by)}, {r: used[r]}, 2)
            T[by] = T[by] + G3.t_matrix(dev, Ci[off:off + nst, off:off + nst])
            out["T_%s_diag_share_%s" % (by, r)] = np.diag(G3.t_matrix(dev, Ci[off:off + nst, off:off + nst])) / np.diag(cfg["F"])
            off += nst
    F = cfg["F"]
    ev = np.linalg.eigvals(np.linalg.solve(F, T["pairs"])).real
    out["largest_eigenvalue_F_inv_T"] = float(ev.max())
    out["largest_eigenvalue_F_inv_T_draws"] = float(np.linalg.eigvals(np.linalg.solve(F, T["draws"])).real.max())
    out["T_diag_share"] = np.diag(T["pairs"]) / np.diag(F)
    out["T_draws_over_pairs_diag"] = np.diag(T["draws"]) / np.diag(T["pairs"])
    out["T_draws_over_pairs_trace_in_F_metric"] = float(np.trace(np.linalg.solve(F, T["draws"])) / np.trace(np.linalg.solve(F, T["pairs"])))
    try:
        out["err_with_F_minus_T"] = np.sqrt(np.diag(np.linalg.inv(F - T["pairs"] + cfg["Pinv"])))
    except Exception:
        out["err_with_F_minus_T"] = None
    out["err_with_A"] = np.sqrt(np.diag(cfg["Ainv"]))
    # the measured share of F that is noise of J, from the two references: F - cross product
    cross = 0.5 * (cfg["J"].T @ Ci @ cfg["J2"] + cfg["J2"].T @ Ci @ cfg["J"])
    out["one_minus_cross_over_F_diag"] = 1.0 - np.diag(cross) / np.diag(F)
    return out


def save_cfg(cfg):
    np.savez(os.path.join(PARTS, "config_%s.npz" % cfg["name"]), **{k: v for k, v in cfg.items() if k not in ("name", "which", "n_d")},
             which=cfg["which"], n_d=json.dumps(cfg["n_d"]))


def load_cfg(name):
    with np.load(os.path.join(PARTS, "config_%s.npz" % name)) as z:
        c = {k: z[k] for k in z.files}
    c["which"], c["n_d"] = str(c["which"]), json.loads(str(c["n_d"]))
    c["used"] = {r: c["used_" + r] for r in c["which"]}
    c["err"] = np.sqrt(np.diag(c["V_tot"]))
    c["name"] = name
    return c


def step_assemble(a):
    G3.setup(THREADS)
    names, sig = G.names(), prior()
    r1, r2 = load_ref("ref1"), load_ref("ref2")
    vm, n_vm = load_vm()
    out = {"n_models_V_m": n_vm, "names": names, "prior": sig, "configs": {}}
    specs = (("K", "ZJ", G3.SIZES["K"]), ("Z", "Z", G3.SIZES["K"]), ("S", "ZJ", G3.SIZES["S"]))
    cfgs = {}
    for name, which, n_d in specs:
        cfg, used = build_cfg(name, which, n_d, r1, r2, sig, vm)
        save_cfg(cfg)
        cfgs[name] = cfg
        out["configs"][name] = cfg_readings(cfg, r1, used)
        log(name, "statistics", cfg["J"].shape[0], "ratio", np.round(out["configs"][name]["ratio_tot_over_stat"], 3))
    jdump(os.path.join(PARTS, "bins_table3.json"), {n: {r: np.flatnonzero(cfgs[n]["used_" + r]) for r in cfgs[n]["which"]} for n in cfgs})
    out["share_generator"] = {r: r1["share_" + r] for r in "ZJ"}
    # the runs: injections sized from sqrt(V_tot), fixed here before any pseudo-experiment
    runs = {}

    def inj(cfg, par, mult_err, mult_prior, sign):
        i = names.index(par)
        t = np.zeros(12)
        t[i] = sign * min(mult_err * np.sqrt(cfg["V_tot"][i, i]), mult_prior * sig[i])
        return t

    runs["K_zero"] = {"cfg": "K", "theta": np.zeros(12)}
    for par in ("a_g0", "kappa_g0", "c_g1", "d_g0", "eps_g0", "eps_g1"):
        for tag, sign in (("p", 1.0), ("m", -1.0)):
            runs["K_%s_%s" % (par, tag)] = {"cfg": "K", "theta": inj(cfgs["K"], par, 3.0, 0.5, sign), "par": par}
    runs["S_zero"] = {"cfg": "S", "theta": np.zeros(12)}
    for tag, sign in (("p", 1.0), ("m", -1.0)):
        runs["S_kappa_g0_%s" % tag] = {"cfg": "S", "theta": inj(cfgs["S"], "kappa_g0", 3.0, 0.5, sign), "par": "kappa_g0"}
    runs["Z_eps_g0_prior"] = {"cfg": "Z", "theta": inj(cfgs["Z"], "eps_g0", 1e9, 1.0, 1.0), "par": "eps_g0"}
    t5 = np.zeros(12)
    t5[[names.index("kappa_g0"), names.index("kappa_g1")]] = 5.0 * 0.15
    runs["K_kappa5"] = {"cfg": "K", "theta": t5, "par": "kappa_g0"}
    runs["T_zero"] = {"cfg": "K", "theta": np.zeros(12)}
    jdump(os.path.join(PARTS, "runs.json"), runs)
    jdump(os.path.join(PARTS, "assemble.json"), out)


def run_seed(run):
    return G3.SEEDS["pe"] + 1000 * RUNS.index(run)


def get_run(run):
    runs = jload(os.path.join(PARTS, "runs.json"))
    p_oof = os.path.join(PARTS, "oof.json")
    if run.startswith("K_oof"):
        while True:                         # the amplitude comes from the oof step, which may still be running
            forms = jload(p_oof)["forms"] if os.path.exists(p_oof) else {}
            if run[-1] in forms:
                break
            time.sleep(20.0)
        o = forms[run[-1]]
        return {"cfg": "K", "theta": np.zeros(12), "form": {"kind": run[-1], "amp": o["amp"], "hw": o["hw"]}}
    r = runs[run]
    r["theta"] = np.array(r["theta"])
    return r


def recompute_fn(cfg, refs, vm):
    """6.3 item 5: J, J2 and C at theta_1 from the two reference models, then V_tot with the same 200 models."""
    def fn(theta1):
        t0 = time.time()
        used, which = cfg["used"], cfg["which"]
        a1, a2 = {}, {}
        for res in which:
            for dst, mdl in ((a1, refs[0][res]), (a2, refs[1][res])):
                s0 = G3.model_sums(mdl, theta1)
                st, cov = G3.stats3(res, s0)
                dst[res] = {"jac": G3.jac_from(res, G3.plus_minus(mdl, theta1)), "cov": cov, "stats": st,
                            "expect": float(cfg["n_d"][res]) * s0[:, 0] / (mdl["w_total"] * mdl["n_rep"])}
        C = G3.covariance3(used, a1)
        J, J2 = G.flat({r: a1[r]["jac"] for r in which}, used, 2), G.flat({r: a2[r]["jac"] for r in which}, used, 2)
        if not (np.isfinite(C).all() and np.isfinite(J).all() and np.isfinite(J2).all()):
            raise RuntimeError("recomputed J or C not finite in a used bin")
        ms = G.flat({r: G3.stats3(r, vm[r])[0] for r in which}, used)
        alg = G3.algebra(J, J2, C, cfg["prior"], ms)
        fn.last = {"J": J, "C": C, "V_tot": alg["V_tot"], "seconds": time.time() - t0}
        return J, C, np.sqrt(np.diag(alg["V_tot"]))
    fn.last = None
    return fn


def step_pe(a):
    tag0 = "%s_%03d_%03d" % (a.run, a.lo, a.hi)
    lock = os.path.join(PARTS, "pe_%s.lock" % tag0)
    if os.path.exists(lock) or os.path.exists(os.path.join(PARTS, "pe_%s.npz" % tag0)):
        log(tag0, "is running or done elsewhere: skipped")       # the same job started twice does the work once
        return
    open(lock, "w").close()
    G3.setup(THREADS)
    run = get_run(a.run)
    cfg = load_cfg(run["cfg"])
    P = pools(cfg["which"])
    theta, form = run["theta"], None
    if run.get("form"):
        form = G3.make_form(run["form"]["kind"], run["form"]["amp"], run["form"]["hw"])
    used, tag = cfg["used"], "%s_%03d_%03d" % (a.run, a.lo, a.hi)
    m, m_info, rec, refs, vm = np.zeros(12), {}, None, None, None
    beyond = bool(np.any(np.abs(theta) > 2.0 * cfg["prior"]))
    if np.any(theta != 0.0):
        t0 = time.time()
        refs = [ref_models("ref1", P, cfg["which"]) if beyond else None, ref_models("ref2", P, cfg["which"])]
        if beyond:
            vm = load_vm()[0]
            rec = recompute_fn(cfg, refs, vm)
        with np.errstate(divide="ignore", invalid="ignore"):
            c = G3.centre(theta, lambda t: G3.stat_vec(refs[1], t, used), cfg["J"], cfg["C"], cfg["prior"], cfg["err"], recompute=rec)
        m = c["theta_hat"]
        m_info = {"n_fits": c["n_fits"], "chi2": c["chi2_exact"], "converged": c["converged"], "recomputed": c["recomputed"],
                  "seconds": time.time() - t0}
        if beyond:
            m_info["err_recomputed"] = c["err"]
        else:
            refs = None
        log("centre", np.round((m - theta) / cfg["err"], 3), m_info)
    seed0 = run_seed(a.run)
    res, timer = [], []
    for b in range(a.lo, a.hi):
        t0 = time.time()
        if rec is not None:
            rec.last = None
        r = G3.one_pe(cfg, P, theta, [seed0, b], form, recompute=rec, exact_chi2=a.exact, timer=timer)
        e = r["err"]
        row = {"b": b, "theta_hat": r["theta_hat"], "chi2": r["chi2"], "chi2_exact": r.get("chi2_exact", np.nan), "n_fits": r["n_fits"],
               "converged": r["converged"], "recomputed": r["recomputed"], "n_dropped": r["n_dropped"], "last_move": r["moves"][-1],
               "first_move": r["moves"][0], "err": e, "seconds": time.time() - t0}
        res.append(row)
        log(tag, b, "fits", r["n_fits"], "conv", r["converged"], "chi2 %.1f" % r["chi2"], "%.1f s" % row["seconds"],
            "maxpull %.2f" % float(np.max(np.abs((r["theta_hat"] - m) / e))))
    out = {k: np.array([x[k] for x in res]) for k in res[0]}
    out.update({"m": m, "theta_star": theta, "err0": cfg["err"], "prior": cfg["prior"], "seed": seed0,
                "data_s": np.array([t["data_s"] for t in timer]), "model_s": np.array([t["model_s"] for t in timer]),
                "fit_s": np.array([t["fit_s"] for t in timer]), "evals": np.array([t["evals"] for t in timer]),
                "peak_gb": peak_gb(), "m_info": json.dumps(m_info, default=lambda o: o.tolist() if isinstance(o, np.ndarray) else o)})
    np.savez(os.path.join(PARTS, "pe_%s.npz" % tag), **out)


def step_fs(a):
    """Full-simulation world: ten disjoint parts of world F, each fitted against a model of its own pairs."""
    f = G3.setup(THREADS)
    names, sig = G.names(), prior()
    P = pools("Z")["Z"]
    r1, r2 = load_ref("out1"), load_ref("out2")
    n_part = G3.N_F // G3.SMOKE // 10
    cS = load_cfg("S")
    used = {"Z": cS["used_Z"]}
    # V_m of this world: models of n_part pairs drawn from the pool outside world F (see the report)
    outside = G3.sub_pool(P, ~P["inF"])
    acc = []
    for r in range(100):
        rng = np.random.default_rng([G3.SEEDS["vm_fs"], r, 5])
        mdl = G3.make_model("Z", outside, rng.integers(0, outside["n"], n_part), [G3.SEEDS["vm_fs"], r])
        acc.append(G3.model_sums(mdl, None))
    cfg, _ = build_cfg("F", "Z", {"Z": n_part}, r1, r2, sig, {"Z": np.array(acc)}, used)
    save_cfg(cfg)
    cfg = load_cfg("F")
    err = cfg["err"]
    out = {"names": names, "n_part": n_part, "sqrt_V_tot": err, "sqrt_V_stat": np.sqrt(np.diag(cfg["V_stat"])),
           "delivered": cfg["delivered"], "rho": cfg["rho"], "n_stat": int(cfg["J"].shape[0])}
    injs = {"zero": np.zeros(12)}
    for par in ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1"):
        i = names.index(par)
        t = np.zeros(12)
        t[i] = min(3.0 * err[i], sig[i])
        injs[par] = t
    ref2 = ref_models("out2", {"Z": P})
    cen = {}
    for k, t in injs.items():
        if k == "zero":
            cen[k] = np.zeros(12)
            continue
        with np.errstate(divide="ignore", invalid="ignore"):
            cen[k] = G3.centre(t, lambda th: G3.stat_vec(ref2, th, used), cfg["J"], cfg["C"], sig, err)["theta_hat"]
    del ref2
    F = G3.sub_pool(P, P["inF"])
    perm = np.random.default_rng(G3.SEEDS["cut"]).permutation(F["n"])
    fits = {k: [] for k in injs}
    for p in range(10):
        idx = np.sort(perm[p::10])
        mdl = {"Z": G3.make_model("Z", F, idx, [G3.SEEDS["cut"], 100 + p])}
        for k, t in injs.items():
            obs = G3.pseudo_data("Z", F, None, t, [0], fullsim_idx=idx)
            with np.errstate(divide="ignore", invalid="ignore"):
                r = G3.fit3(G.flat({"Z": obs}, used), lambda th: G3.stat_vec(mdl, th, used), cfg["J"], cfg["C"], sig, err)
            fits[k].append({"theta_hat": r["theta_hat"], "chi2": r["chi2"], "n_fits": r["n_fits"], "converged": r["converged"],
                            "recomputed": r["recomputed"], "n_dropped": r["n_dropped"]})
        log("part", p, "zero chi2 %.1f" % fits["zero"][-1]["chi2"])
    zero = np.array([x["theta_hat"] for x in fits["zero"]])
    out["zero_mean"], out["zero_err"] = zero.mean(axis=0), zero.std(axis=0, ddof=1) / np.sqrt(10.0)
    out["zero_chi2"] = [x["chi2"] for x in fits["zero"]]
    out["injections"] = {}
    for k, t in injs.items():
        th = np.array([x["theta_hat"] for x in fits[k]])
        row = {"theta_star": t, "m": cen[k], "n_fits": [x["n_fits"] for x in fits[k]], "not_converged": int(sum(not x["converged"] for x in fits[k])),
               "n_dropped": [x["n_dropped"] for x in fits[k]], "recomputed": int(sum(x["recomputed"] for x in fits[k]))}
        if k != "zero":
            i = names.index(k)
            diff = th[:, i] - zero[:, i]
            D, e = float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(10.0))
            row.update({"D": D, "e": e, "m_i": float(cen[k][i]), "tolerance": float(0.10 * abs(t[i]) + e),
                        "judged": bool(0.10 * abs(t[i]) >= 3.0 * e), "pass": bool(abs(D - cen[k][i]) <= 0.10 * abs(t[i]) + e),
                        "D_over_theta": D / t[i], "m_over_theta": float(cen[k][i] / t[i])})
        out["injections"][k] = row
    jdump(os.path.join(PARTS, "fs.json"), out)
    log("fs done")


def step_oof(a):
    """6.7: half-width and tail fractions, the ratio for form (d), the amplitudes of (a), (b), (c), the
    noise-free shifts of all four."""
    import glob
    lock = os.path.join(PARTS, "oof.lock")
    if os.path.exists(lock):
        log("oof is running or done elsewhere: skipped")
        return
    open(lock, "w").close()
    G3.setup(THREADS)
    cfg = load_cfg("K")
    P = pools()
    used, err = cfg["used"], cfg["err"]
    while True:                             # the reference set: all kernel-world pseudo-experiments of step 3
        chi2 = []
        for p in sorted(glob.glob(os.path.join(PARTS, "pe_K_*.npz"))):
            if "oof" in p or "kappa5" in p:
                continue
            with np.load(p) as z:
                chi2.append(z["chi2"])
        chi2 = np.concatenate(chi2) if chi2 else np.zeros(0)
        if chi2.size >= a.need:
            break
        time.sleep(30.0)
    nu = cfg["J"].shape[0] - 12
    lam0, lam = G3.lambda_target(nu, float(chi2.std(ddof=1)))
    out = {"nu": int(nu), "n_reference": int(chi2.size), "reference_chi2_mean": float(chi2.mean()), "reference_chi2_sd": float(chi2.std(ddof=1)),
           "lambda0": lam0, "lambda": lam, "forms": {}}
    # half-widths from one kernel draw of the muons of world F; tail fractions of kernel and full simulation
    F = G3.sub_pool(P["Z"], P["Z"]["inF"])
    idx = np.arange(F["n"])
    ck = G3.make_chunk("Z", F, idx, [G3.SEEDS["tail"]])
    hw, frac_k = G3.core_halfwidth(ck)
    cf = G3.make_chunk("Z", F, idx, [G3.SEEDS["tail"]], fullsim=True)
    frac_f = G3.tail_fraction(cf, hw)
    hw_f = G3.core_halfwidth(cf)[0]
    ratio = frac_f / frac_k
    out.update({"half_width": hw, "half_width_fullsim": hw_f, "tail_fraction_kernel": frac_k, "tail_fraction_fullsim": frac_f, "ratio": ratio})
    log(json.dumps({k: np.asarray(v).tolist() for k, v in out.items() if k != "forms"}))
    refs2 = ref_models("ref2", P)

    def refit(form):
        with np.errstate(divide="ignore", invalid="ignore"):
            c = G3.centre(None, lambda t: G3.stat_vec(refs2, t, used), cfg["J"], cfg["C"], cfg["prior"], err,
                          form_stats=G3.stat_vec(refs2, np.zeros(12), used, form))
        return c

    start = {"a": 0.05, "b": 2.0e-4, "c": 0.3}
    for kind in a.forms:
        if kind == "d":
            amp = np.minimum(ratio, 1.0)
            c = refit(G3.make_form("d", amp, hw))
            out["forms"]["d"] = {"amp": amp, "hw": hw, "chi2_increment": c["chi2_exact"], "shift": c["theta_hat"] / err, "theta": c["theta_hat"],
                                 "ratio_above_one_in_a_group (rejection cannot make it; that group is left unchanged)": bool(np.any(ratio > 1.0))}
        else:
            amp, hist = start[kind], []
            for it in range(8):
                c = refit(G3.make_form(kind, amp, hw))
                hist.append([amp, c["chi2_exact"]])
                log(kind, "amplitude", amp, "chi2", c["chi2_exact"], "target", lam)
                if abs(c["chi2_exact"] / lam - 1.0) <= 0.01:
                    break
                slope = 2.0                      # chi2 grows as the square of a small amplitude; else the local power
                if len(hist) > 1 and hist[-1][0] != hist[-2][0] and hist[-1][1] > 0 and hist[-2][1] > 0:
                    slope = float(np.clip(np.log(hist[-1][1] / hist[-2][1]) / np.log(hist[-1][0] / hist[-2][0]), 0.25, 3.0))
                amp = amp * (lam / c["chi2_exact"]) ** (1.0 / slope)
            out["forms"][kind] = {"amp": amp, "hw": hw, "chi2_increment": c["chi2_exact"], "shift": c["theta_hat"] / err,
                                  "theta": c["theta_hat"], "history": hist, "solved": bool(abs(c["chi2_exact"] / lam - 1.0) <= 0.01)}
        log(kind, json.dumps({k: np.asarray(v).tolist() for k, v in out["forms"][kind].items()}))
        jdump(os.path.join(PARTS, "oof.json.tmp"), out)
        os.replace(os.path.join(PARTS, "oof.json.tmp"), os.path.join(PARTS, "oof.json"))


def step_batch(a):
    """Run several steps side by side, at most --par at a time; one log file per job."""
    jobs = [j.strip() for j in a.jobs.split(";") if j.strip()]
    running, t0, failed = [], time.time(), []
    env = dict(os.environ, G3FIT3_THREADS=str(a.threads))
    while jobs or running:
        while jobs and len(running) < a.par:
            j = jobs.pop(0)
            name = j.replace("--", "").replace(" ", "_")
            fh = open(os.path.join(PARTS, "logs", name + ".log"), "w", encoding="utf-8")
            running.append((j, subprocess.Popen([PY, "-B", os.path.abspath(__file__)] + j.split(), stdout=fh, stderr=subprocess.STDOUT, env=env), fh))
            time.sleep(a.stagger)
        for item in list(running):
            if item[1].poll() is not None:
                running.remove(item)
                item[2].close()
                log("done" if item[1].returncode == 0 else "FAILED", item[0], "%.0f s since start" % (time.time() - t0))
                if item[1].returncode != 0:
                    failed.append(item[0])
        time.sleep(2.0)
    log("batch finished in %.0f s; failed: %s" % (time.time() - t0, failed))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step")
    ap.add_argument("--name")
    ap.add_argument("--run")
    ap.add_argument("--lo", type=int, default=0)
    ap.add_argument("--hi", type=int, default=0)
    ap.add_argument("--exact", action="store_true")
    ap.add_argument("--forms", default="dacb")
    ap.add_argument("--need", type=int, default=700)
    ap.add_argument("--jobs")
    ap.add_argument("--par", type=int, default=8)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--stagger", type=float, default=3.0)
    args = ap.parse_args()
    t_start = time.time()
    globals()["step_" + args.step](args)
    log("step", args.step, "finished in %.1f s, peak memory %.2f GB" % (time.time() - t_start, peak_gb()))
