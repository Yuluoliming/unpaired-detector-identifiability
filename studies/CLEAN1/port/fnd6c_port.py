# -*- coding: utf-8 -*-
"""FND6c port -- S1 and smoke of FND6c written on top of the task kit (pilot of task CLEAN1).

Run only as: "<PY>" -B fnd6c_port.py --step <S1 | smoke>
The functions of section 2.1 are in fnd6c_core.py (imported as K).
"""
import gc
import os
import sys
import time

import numpy as np
import torch

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_PORT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
sys.path.insert(0, P_PORT)

import taskkit as T  # noqa: E402
import fnd6c_core as K  # noqa: E402

P_FS0 = os.path.join(ROOT, "otus_fastsim")
P_REPO = os.path.join(P_FS0, "repo")
P_SRC = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")
P_BPY = os.path.join(ROOT, "_audit", "FND5b", "fnd5b.py")
P_F6B = os.path.join(ROOT, "_audit", "FND6b", "fnd6b.py")
P_CURVES = os.path.join(ROOT, "_audit", "FND6b", "model_curves.npz")
P_HFSN = os.path.join(ROOT, "_audit", "FND5q", "h_FSn.npz")
P_KMOD = os.path.join(P_SRC, "otus_fastsim", "models", "b0s_contwidth.py")
P_KNPZ = os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz")
P_KJSON = os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.json")
P_CMOD = os.path.join(P_SRC, "otus_fastsim", "models", "b0s_correction.py")
P_CELLPY = os.path.join(P_SRC, "otus_fastsim", "anchors", "cells.py")
P_CZ = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure", "cz_pseudo_val.npz")
P_SIM = os.path.join(r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
P_MANIFEST = os.path.join(P_SIM, "manifest.json")

P_INPUTS = (
    ("BPY", P_BPY, "fae9eedd6a3125b1d11fba07c65e3726790f6081966eba9dffbb901176951bbc"),
    ("F6B", P_F6B, "c5f2dd93ea8ae633b8dfe01edf0abafde5e09b7c51c8ba384e6c7f0f469bf584"),
    ("CURVES", P_CURVES, "f9d5be85ca3b5639b23349a455ea6e732f516b58dcb1f8a49f00289c2b4a3b4d"),
    ("HFSN", P_HFSN, "c7bc08a9896828739fd8e3e0a0539cc4446aa523de302111f2f5ee2de4cb4210"),
    ("KMOD", P_KMOD, "21ea9a809f9a038589e53c706d8fe995074f5c855ec28ba797196939ab3481f2"),
    ("KNPZ", P_KNPZ, "edcf095c49ea6a1cfd1e5335980155f8f3df2412f86397da728cab4056e8b5aa"),
    ("KJSON", P_KJSON, "6e028f748b9dbedc0af720eeaca7b4642b4aa6202aaae63cba30ef73cc3693de"),
    ("CMOD", P_CMOD, "63f3c2dc19ef94400b263b1a0b75b208e30cc53c07b0091dd4fbaec62a8f09c1"),
    ("CELLPY", P_CELLPY, "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
    ("CZ", P_CZ, "30121b7cdedf2fabd26f31b75a8fd4fc2b684e0243194d9af5a4e11538bde327"),
    ("SIM", P_MANIFEST, "85e623cde8d5ea22e0433d28fcaed90d469db259c26255d58fff32e2877eb323"),
)

N_WORLD_F = 438168
N2_WORLD_F = 385185
PER_CELL_F = [61499, 88867, 71185, 72747, 61450, 29437]
SUM_FILL_F = 359442.0

TASK = T.Task("FND6c_PORT", os.path.join(P_PORT, "out"),
              [os.path.abspath(__file__), os.path.join(P_PORT, "fnd6c_core.py")])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
STACK = {}


def stack():
    """Frozen modules, repo modules and the kernel, loaded once: (F, B, FIT, grid, MC, kernel)."""
    if not STACK:
        sys.path.insert(0, P_SRC)
        sha = {row[0]: row[2] for row in P_INPUTS}
        mod_b = T.load_frozen("fnd5b_mod", P_BPY, sha["BPY"])
        mod_f = T.load_frozen("fnd6b_mod", P_F6B, sha["F6B"])
        fit = mod_b.load_fit()
        from otus_fastsim.anchors import cells as grid_mod
        from otus_fastsim.models.b0s_contwidth import from_artifacts
        from otus_fastsim.models import b0s_correction as mc_mod
        STACK.update({"F": mod_f, "B": mod_b, "FIT": fit, "grid": grid_mod, "MC": mc_mod,
                      "kernel": from_artifacts().eval()})
    return tuple(STACK[k] for k in ("F", "B", "FIT", "grid", "MC", "kernel"))


def max_abs(a, b):
    return float(np.max(np.abs(np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64))))


# >>> BEGIN: functions written by the executor (task book section 3.3) >>>

def read_cz(path):
    with np.load(path) as z:
        return {k: z[k] for k in z.files}


def base_ctx():
    F, B, FIT, grid, MC, kernel = stack()
    cz = read_cz(P_CZ)
    nmu_rows = F.nmuon_by_event(P_SIM, int(cz["event_id"].max()) + 1)[cz["event_id"].astype(np.int64)]
    return {"cz": cz, "nmu_rows": nmu_rows}


def gather(n_rep, n_boot, n_stand, stride=1, tag=""):
    F, B, FIT, grid, MC, kernel = stack()
    curves, em = K.load_curves(P_CURVES)
    ctx = base_ctx()
    W = K.world_f(F, ctx["cz"], ctx["nmu_rows"], grid, stride)
    print("{} world n={} n_world={} n_lt2={}".format(tag, int(W["n"]), int(W["n_world"]), int(W["n_lt2"])))
    center = K.kernel_center(MC, kernel, W)
    wt = K.boot_weights(int(W["n"]), n_boot, K.SEED_BOOT_F)
    C = F.model_components(MC, kernel, W, n_rep, F.SEED_MODEL)
    print("{} model components done".format(tag))
    mr = K.model_replicas(MC, F, B, FIT, W, C, grid, wt)
    del C
    gc.collect()
    print("{} model replicas done".format(tag))
    r_fs = W["gpt"] / W["rpt"] - 1.0
    res, arrs = {}, {}
    for key in ("O1", "O2", "c1", "c2"):
        arrs["mr_" + key] = mr[key]
    t1 = time.time()
    for nm in K.INJ_F:
        kw, params, true = K.INJ_F[nm]
        s = K.f_sample(MC, F, B, FIT, W, center, r_fs, W["reta"], W["rphi"], MC.Theta(**kw), grid, wt)
        ps = K.paired_scans(F, curves, em, s, mr, params)
        rec = dict(ps)
        nmins = [int(v) for v in s["n_minima"]]
        rec.update({"O1": s["O1"], "O2": s["O2"], "n_minima": nmins,
                    "n_minima_max": int(max(nmins)),
                    "n_pairs": int(s["n_pairs"]), "n_invalid": int(s["n_invalid"]),
                    "sum": float(s["sum"])})
        res[nm] = rec
        for key in ("O1", "O2", "c1", "c2"):
            arrs[nm + "_" + key] = s[key]
        print("{} sample {} n_pairs={} n_invalid={} sum={:.0f} n_minima={} ({:.1f} s)".format(
            tag, nm, rec["n_pairs"], rec["n_invalid"], rec["sum"], rec["n_minima_max"], time.time() - t1))
    standin = []
    t2 = time.time()
    for j in range(n_stand):
        s = K.standin_sample(MC, F, B, FIT, W, kernel, center, K.SEED_STAND + j, grid, wt)
        ps = K.paired_scans(F, curves, em, s, mr, ("A", "kappa", "c_all", "c_bar"))
        standin.append({p: [ps["scans"][p]["theta_hat"], ps["scans"][p]["err"],
                            ps["scans"][p]["chi2_ndf"]] for p in ("A", "kappa", "c_all", "c_bar")})
        if (j + 1) % 10 == 0:
            print("{} stand-in {}/{} ({:.1f} s)".format(tag, j + 1, n_stand, time.time() - t2))
    return {"W": W, "mr": mr, "res": res, "standin": standin, "arrs": arrs, "curves": curves}


def s1_world():
    F, B, FIT, grid, MC, kernel = stack()
    ctx = base_ctx()
    W = K.world_f(F, ctx["cz"], ctx["nmu_rows"], grid)
    k2 = {"n_world": int(W["n_world"]), "n": int(W["n"]), "n_lt2": int(W["n_lt2"]),
          "per_cell": [int(v) for v in W["per_cell"]],
          "n_q_flip": int(W["n_q_flip"]), "n_rpt_bad": int(W["n_rpt_bad"])}
    k2["pass"] = bool(k2["n_world"] == N_WORLD_F and k2["n"] == N2_WORLD_F
                      and k2["per_cell"] == PER_CELL_F and k2["n_q_flip"] == 0 and k2["n_rpt_bad"] == 0)
    print("K2 {} n_world={} n={} n_q_flip={} n_rpt_bad={}".format(
        "pass" if k2["pass"] else "FAIL", k2["n_world"], k2["n"], k2["n_q_flip"], k2["n_rpt_bad"]))
    return W, k2


def s1_fullsim(W):
    F, B, FIT, grid, MC, kernel = stack()
    n = int(W["n"])
    center = K.kernel_center(MC, kernel, W)
    r_fs = W["gpt"] / W["rpt"] - 1.0
    pt0, good = K.injected_pt(MC, W, center, r_fs, MC.Theta())
    okp = good[:n] & good[n:]
    a = [pt0[:n], W["reta"][:n], W["rphi"][:n], pt0[n:], W["reta"][n:], W["rphi"][n:]]
    m = F.pair_mass(*a)
    o2 = F.o2_bin(W["q"][:n][okp], a[1], a[2], a[4], a[5])
    h20 = F.fill(grid, a[0], a[1], a[3], a[4], m, o2)[0]
    with np.load(P_HFSN) as hz:
        ref = hz["h20"]
    if ref.shape != (20, 2000):
        raise RuntimeError("h_FSn.npz h20 has shape {} not (20, 2000)".format(ref.shape))
    hit = ref[[4, 8, 9, 13, 14, 19]]
    pt_rel = float(np.max(np.abs(pt0 / W["rpt"] - 1.0)))
    hist_max = float(np.max(np.abs(h20 - hit)))
    total = float(h20.sum())
    k3 = {"good_all": bool(good.all()), "pt_rel": pt_rel, "hist_max": hist_max, "total": total,
          "sum_ref": 359442.0}
    k3["pass"] = bool(k3["good_all"] and pt_rel <= 1e-12 and hist_max == 0.0
                      and abs(total - SUM_FILL_F) <= 1e-6)
    print("K3 {} good_all={} pt_rel={:.3e} hist_max={:.3e} total={:.1f}".format(
        "pass" if k3["pass"] else "FAIL", k3["good_all"], pt_rel, hist_max, total))
    p = {"n": n, "center": center, "a": a, "m": m, "o2": o2}
    return k3, p


def s1_kernel_path(W, p):
    F, B, FIT, grid, MC, kernel = stack()
    n = p["n"]
    center = p["center"]
    zf = np.random.default_rng(K.SEED_FAKE).standard_normal((2 * n, 3)).astype(np.float32)
    tz = torch.as_tensor(zf)
    tq, tpt, teta, tphi = (torch.as_tensor(W[k]) for k in ("q", "pt", "eta", "phi"))
    with torch.no_grad():
        kout = kernel(tq, tpt, teta, tphi, tz)
    ptk = kout["pt_reco"].numpy().astype(np.float64)
    vk = ptk > 0.0
    r_k = np.where(vk, W["gpt"] / np.where(vk, ptk, 1.0) - 1.0, 0.0)
    worst, per_theta = 0.0, {}
    for label, kw in (("a", {"a": 1.0e-3}), ("kappa", {"kappa": 0.05}),
                      ("c", {"c": 1.0e-3}), ("d", {"d": 1.0e-3})):
        ptf, good4 = K.injected_pt(MC, W, center, r_k, MC.Theta(**kw))
        with torch.no_grad():
            ptl = MC.B0sCorrection(kernel, MC.Theta(**kw)).eval()(
                tq, tpt, teta, tphi, tz)["pt_reco"].numpy().astype(np.float64)
        sel = vk & (ptl > 0.0) & good4
        rel = float(np.max(np.abs(ptf[sel] / ptl[sel] - 1.0))) if int(np.count_nonzero(sel)) else float("inf")
        per_theta[label] = {"max_rel": rel, "n_used": int(np.count_nonzero(sel)),
                            "n_vk": int(np.count_nonzero(vk))}
        worst = max(worst, rel)
        print("K4 {} max_rel={:.3e} n_used={}".format(label, rel, per_theta[label]["n_used"]))
    k4 = {"max_rel": worst, "per_theta": per_theta, "n_zero_pt": int(np.count_nonzero(~vk)),
          "pass": bool(worst <= 1e-5)}
    print("K4 {} max_rel={:.3e}".format("pass" if k4["pass"] else "FAIL", worst))
    return k4


def s1_fill(W, p):
    F, B, FIT, grid, MC, kernel = stack()
    n = p["n"]
    a = p["a"]
    m = p["m"]
    o2 = p["o2"]
    ix = K.pair_index(F, grid, a[0], a[1], a[3], a[4], m, o2)
    ones = np.ones(int(a[0].size))
    fh20, fh01, fsm, fsw = F.fill(grid, a[0], a[1], a[3], a[4], m, o2, ones)
    wh01, wsm, wsw = K.fill_w(ix, ones)
    d_un = max(max_abs(wh01, fh01), max_abs(wsm, fsm), max_abs(wsw, fsw))
    w1 = K.boot_weights(n, 1, 7)[0]
    fh20w, fh01w, fsmw, fsww = F.fill(grid, a[0], a[1], a[3], a[4], m, o2, w1)
    wh01w, wsmw, wsww = K.fill_w(ix, w1)
    d_w = max(max_abs(wh01w, fh01w), max_abs(wsmw, fsmw), max_abs(wsww, fsww))
    k5 = {"unweighted": float(d_un), "weighted": float(d_w),
          "pass": bool(d_un <= 1e-9 and d_w <= 1e-6)}
    print("K5 {} unweighted={:.3e} weighted={:.3e}".format(
        "pass" if k5["pass"] else "FAIL", d_un, d_w))
    return k5


def s1_answers():
    F, B, FIT, grid, MC, kernel = stack()
    ans = K.known_answers_f(F)
    sub = {"verdict_bad": ans[0] == "H2", "reading_bad": ans[1] == "Q2",
           "n_pass_bad": int(ans[2]) == 11, "f3_bad": ans[3] is True,
           "verdict_good": ans[4] == "H1", "reading_good": ans[5] == "Q1",
           "n_pass_good": int(ans[6]) == 12, "f3_good": ans[7] is True,
           "slope_A": abs(float(ans[8]) - 1.02) <= 1e-9,
           "slope_kappa": abs(float(ans[9]) - 1.02) <= 1e-9,
           "ratio_K2": abs(float(ans[10]) - 1.02) <= 1e-9}
    k6 = {"answers": T.plain(ans), "checks": sub,
          "n_pass": int(sum(1 for v in sub.values() if v)),
          "pass": bool(all(sub.values()))}
    print("K6 {} {}/{}".format("pass" if k6["pass"] else "FAIL",
                               k6["n_pass"], len(sub)))
    return k6


def run_s1():
    t0 = time.time()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions()}
    out["K1"] = T.check_inputs(P_INPUTS)
    W, out["K2"] = s1_world()
    out["K3"], p = s1_fullsim(W)
    out["K4"] = s1_kernel_path(W, p)
    out["K5"] = s1_fill(W, p)
    out["K6"] = s1_answers()
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5", "K6")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    print("S1 all_pass={} wall={:.1f} s".format(out["all_pass"], out["wall_s"]))
    return {"json": P_S1,
            "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_smoke():
    t0 = time.time()
    F, B, FIT, grid, MC, kernel = stack()
    got = gather(4, 5, 2, stride=20, tag="smoke")
    ev = K.evaluate_f(F, got["res"])
    ev["standin"] = K.standin_summary(F, got["standin"])
    keys = ("closure", "response", "slopes", "F1", "F3", "verdict", "reading", "standin")
    has_keys = all(k in ev for k in keys)
    n_resp = len(ev["response"])
    finite = True
    for nm in got["res"]:
        for p in got["res"][nm]["scans"]:
            if not np.isfinite(got["res"][nm]["scans"][p]["theta_hat"]):
                finite = False
    out = {"eval": T.plain(ev),
           "n": {"n_world": int(got["W"]["n_world"]), "n": int(got["W"]["n"]), "n_rep": 4,
                 "n_boot": 5, "n_stand": 2, "n_pe": len(got["res"])},
           "keys_ok": bool(has_keys), "n_response": int(n_resp), "theta_finite": bool(finite),
           "pass": bool(has_keys and n_resp == 12),
           "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0}
    T.write_json(P_SMOKE, out)
    print("smoke pass={} keys={} n_response={} wall={:.1f} s".format(
        out["pass"], has_keys, n_resp, out["wall_s"]))
    return {"json": P_SMOKE,
            "summary": "pass={} 八个键={} response={} 扫描有限={}".format(
                out["pass"], has_keys, n_resp, finite)}

# <<< END <<<

EXPECT = {
    "S1": "十一项 sha256 相符；K2 世界 438168 / N2 385185 / 电荷不同 0 / 重建 pt 无效 0；K3 pt 相对差 <= 1e-12、直方图差 0、合计 359442；K4 <= 1e-5；K5 <= 1e-9 与 <= 1e-6；K6 通过；all_pass 为真",
    "smoke": "退出码 0；S2_smoke.json 的 eval 有八个键、response 十二项",
}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, {"S1": run_s1, "smoke": run_smoke}, EXPECT))
