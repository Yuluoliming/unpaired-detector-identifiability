import sys, os, json, hashlib
import numpy as np
from scipy import stats as sps

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
G = os.path.join(ROOT, "studies", "G3-r")
OUT = os.path.join(ROOT, "studies", "REV11")
MANIFEST = os.path.join(ROOT, "task_book", "REV11_payload", "inputs_sha256.txt")
PARTS = os.path.join(G, "parts")

PARAMS = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
          "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
RUNS = ["K_zero"]
for p in PARAMS:
    for k in (1, 2, 3, 4):
        RUNS.append("K_{}_{}".format(p, k))
RUNS.append("S_zero")
for p in ("kappa_g0", "d_g0"):
    for k in (1, 2, 3, 4):
        RUNS.append("S_{}_{}".format(p, k))
for p in PARAMS:
    RUNS.append("FAR_{}".format(p))
RUNS.append("Z_eps_g0_prior")
RUNS.append("BEY_a")
RUNS.append("BEY_kappa")
IDX = {n: i for i, n in enumerate(RUNS)}
OOF = ["OOF_a", "OOF_b", "OOF_c", "OOF_d"]

# ---------------------------------------------------------------- sha256
def sha256_file(path, normalize=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            if normalize:
                chunk = chunk.replace(b"\r\n", b"\n")
            h.update(chunk)
    return h.hexdigest()

manifest = []
for line in open(MANIFEST, "r", encoding="utf-8"):
    line = line.rstrip("\r\n")
    if not line.strip():
        continue
    h, rel = line.split("  ", 1)
    manifest.append((h, rel))
print("[0] manifest lines:", len(manifest))

scope = [rel for h, rel in manifest
         if rel.startswith("studies/G3-r/parts/")
         or rel == "studies/G3-r/S4_runs.json"
         or rel == "studies/G3-r/S6_fullsim.json"]
print("[0] checked under step 1-2:", len(scope))
bad = []
for h, rel in manifest:
    if rel not in scope:
        continue
    path = os.path.join(ROOT, rel)
    got = sha256_file(path)
    if got != h:
        bad.append((rel, h, got))
if bad:
    print("[0] SHA256 MISMATCH:")
    for rel, h, got in bad:
        print("    ", rel, "manifest", h, "got", got)
    sys.exit(1)
print("[0] all sha256 in scope agree")

# ---------------------------------------------------------------- loaders
def part_files(name):
    out = []
    for fn in os.listdir(PARTS):
        if not (fn.startswith("pe_") and fn.endswith(".npz")):
            continue
        nm, s, e = fn[3:-4].rsplit("_", 2)
        if nm == name:
            out.append((int(s), int(e), fn))
    out.sort()
    return out

ARR = ["b", "theta_hat", "err", "chi2", "n_fits", "converged",
       "recomputed", "n_dropped", "last_move"]

def load_run(name):
    fs = part_files(name)
    if not fs:
        return None
    acc = {k: [] for k in ARR}
    stars, ms, seeds = [], [], []
    for s, e, fn in fs:
        z = np.load(os.path.join(PARTS, fn))
        for k in ARR:
            acc[k].append(z[k])
        stars.append(z["theta_star"]); ms.append(z["m"])
        seeds.append(int(z["seed"]))
    d = {k: np.concatenate(v) for k, v in acc.items()}
    d["theta_star"] = np.asarray(stars[0], float)
    d["m"] = np.asarray(ms[0], float)
    d["seed"] = seeds[0]
    d["nparts"] = len(fs)
    d["parts"] = [fn for _, _, fn in fs]
    d["all_star_equal"] = all(np.array_equal(a, stars[0]) for a in stars)
    d["all_m_equal"] = all(np.array_equal(a, ms[0]) for a in ms)
    d["all_seed_equal"] = all(a == seeds[0] for a in seeds)
    return d

runs = {n: load_run(n) for n in RUNS + OOF}
s4 = json.load(open(os.path.join(G, "S4_runs.json"), encoding="utf-8"))
s6 = json.load(open(os.path.join(G, "S6_fullsim.json"), encoding="utf-8"))
s4runs = s4["runs"]

cfgs = {}
for c in ("K", "S", "Z"):
    z = np.load(os.path.join(PARTS, "config_{}.npz".format(c)))
    cfgs[c] = np.asarray(z["V_tot"], float)

# ---------------------------------------------------------------- helpers
def pulls(d, i):
    return (d["theta_hat"][:, i] - d["m"][i]) / d["err"][:, i]

def countN(p):
    p = np.asarray(p, float)
    return (float(np.mean(p)), int(np.sum(np.abs(p) <= 1.0)),
            int(np.sum(np.abs(p) <= 1.96)))

def pass200(p):
    m, n1, n196 = countN(p)
    return (abs(m) <= 0.30) and (108 <= n1 <= 163) and (n196 >= 175)

def pass50(p):
    m, n1, n196 = countN(p)
    return (abs(m) <= 0.60) and (20 <= n1 <= 47) and (n196 >= 39)

def quadform_t(e, V):
    diag = np.diag(V)
    R = V / np.sqrt(np.outer(diag, diag))
    N = e
    return N

def maha(N, pbar, V):
    diag = np.diag(V)
    R = V / np.sqrt(np.outer(diag, diag))
    Ri = np.linalg.inv(R)
    return float(N * pbar @ Ri @ pbar)

out = {"params": PARAMS, "runs": RUNS}

# ---------------------------------------------------------------- self tests
print("\n=== 自编小例子（期望 / 得到） ===")
t = [-2.5, -1.96, -1.0, -0.5, 0.0, 0.5, 1.0, 1.96, 2.5, 3.0]
got = countN(t)
print("N : 期望 (0.35, 5, 7) / 得到 ({:.6g}, {}, {})".format(*got))
out["selftest_N"] = {"expected": [0.35, 5, 7], "got": [got[0], got[1], got[2]]}

Vid = np.eye(12)
q = maha(200, np.full(12, 0.1), Vid)
print("(e): 期望 24 / 得到 {:.6g}".format(q))
out["selftest_maha"] = {"expected": 24.0, "got": q}

diffs = np.array([0.001 * (i + 1) for i in range(10)])
D = float(np.mean(diffs)); e_ = float(np.std(diffs, ddof=1) / np.sqrt(10))
theta_s = 0.05; m_i = 0.005; tol = 0.10 * abs(theta_s) + e_
print("判据4: 期望 D=0.0055 e=0.000957427 判 通过 / 得到 D={:.7g} e={:.9g} 判={} 判通过={}".format(
    D, e_, 0.10 * abs(theta_s) >= 3 * e_, abs(D - m_i) <= tol))
out["selftest_crit4"] = {"expected": [0.0055, 0.000957427],
                         "got": [D, e_],
                         "judged": bool(0.10 * abs(theta_s) >= 3 * e_),
                         "passed": bool(abs(D - m_i) <= tol),
                         "tolerance": tol}

ref = np.array([1.0, 2.0, 3.0, 4.0]); chi = 3.5
pv = (1 + int(np.sum(ref >= chi))) / (len(ref) + 1)
print("p : 期望 0.4 / 得到 {:.6g}".format(pv))
out["selftest_p"] = {"expected": 0.4, "got": pv}

# ---------------------------------------------------------------- (一) completeness
print("\n=== (一) 完整性 ===")
tot_pes = 0
active_false = [n for n in RUNS if not s4runs[n]["active"]]
inactive_with_files = []
seed_expect_bad = []
seeds_seen = {}
b_bad = []
meta_bad = []
nan_bad = []
parts_eq_bad = []
files_rows = []
for i, n in enumerate(RUNS):
    d = runs[n]
    if d is None:
        files_rows.append((i, n, 0, 0))
        if s4runs[n]["active"]:
            meta_bad.append((n, "runs active but no file"))
        continue
    files_rows.append((i, n, d["nparts"], d["theta_hat"].shape[0]))
    tot_pes += d["theta_hat"].shape[0]
    exp_seed = 81300000 + 1000 * i
    seeds_seen.setdefault(d["seed"], []).append(n)
    if d["seed"] != exp_seed or not d["all_seed_equal"] or not d["all_star_equal"] or not d["all_m_equal"]:
        seed_expect_bad.append((n, d["seed"], exp_seed))
    b = d["b"]
    if sorted(b.tolist()) != list(range(len(b))):
        b_bad.append((n, len(b)))
    if d["theta_hat"].shape[0] != s4runs[n]["n"]:
        meta_bad.append((n, "count {} != n {}".format(d["theta_hat"].shape[0], s4runs[n]["n"])))
    if not (np.array_equal(d["m"], np.asarray(s4runs[n]["m"], float))
            and np.array_equal(d["theta_star"], np.asarray(s4runs[n]["theta"], float))):
        meta_bad.append((n, "m/theta != S4",
                         float(np.max(np.abs(d["m"] - np.asarray(s4runs[n]["m"], float)))),
                         float(np.max(np.abs(d["theta_star"] - np.asarray(s4runs[n]["theta"], float))))))
    if not (np.all(np.isfinite(d["theta_hat"])) and np.all(np.isfinite(d["chi2"]))):
        nan_bad.append(n)
oof_pes = 0
for n in OOF:
    d = runs[n]
    oof_pes += 0 if d is None else d["theta_hat"].shape[0]
for n in active_false:
    if runs[n] is not None:
        inactive_with_files.append(n)
print("runs:", len(RUNS), "with files:", sum(1 for r in files_rows if r[2] > 0))
print("total pseudo experiments (runs 0-72):", tot_pes, "+ OOF", oof_pes, "=", tot_pes + oof_pes)
print("  equals 3700:", tot_pes + oof_pes == 3700)
print("b exactly 0..n-1 once, all runs:", len(b_bad) == 0, b_bad)
print("seed == 81300000+1000*i and identical across parts:", len(seed_expect_bad) == 0, seed_expect_bad)
print("seeds distinct:", len(seeds_seen) == sum(1 for r in files_rows if r[2] > 0), "n_seed_values", len(seeds_seen))
print("m/theta_star and count vs S4_runs:", "agree" if not meta_bad else meta_bad)
print("inactive runs:", len(active_false), active_false)
print("inactive runs with files:", inactive_with_files if inactive_with_files else "none")
print("theta_hat/chi2 all finite:", len(nan_bad) == 0, nan_bad)
print("files per run (index name nfiles npe):")
for r in files_rows:
    print("   {:2d} {:14s} {:d} {:d}".format(*r))

out["completeness"] = {
    "n_runs": len(RUNS), "n_with_files": sum(1 for r in files_rows if r[2] > 0),
    "total_pes_0_72": tot_pes, "oof_pes": oof_pes, "total_pes": tot_pes + oof_pes,
    "all_3700": bool(tot_pes + oof_pes == 3700),
    "b_ok": len(b_bad) == 0, "b_bad": b_bad,
    "seed_ok": len(seed_expect_bad) == 0, "seed_bad": [list(map(str, x)) for x in seed_expect_bad],
    "seeds_distinct": bool(len(seeds_seen) == sum(1 for r in files_rows if r[2] > 0)),
    "meta_ok": len(meta_bad) == 0, "meta_bad": [list(map(str, x)) for x in meta_bad],
    "inactive": active_false, "inactive_with_files": inactive_with_files,
    "finite_ok": len(nan_bad) == 0, "nan_bad": nan_bad,
    "files_rows": [list(map(str, r)) for r in files_rows],
}

# ---------------------------------------------------------------- (二) counts
print("\n=== (二) 计数 ===")
conv_false = 0; rec_true = 0; rec_runs = []; dropped = 0
for n in RUNS:
    d = runs[n]
    if d is None:
        continue
    cf = int(np.sum(~d["converged"]))
    if cf:
        print("   converged False in", n, ":", cf)
    conv_false += cf
    rt = int(np.sum(d["recomputed"]))
    if rt:
        rec_true += rt; rec_runs.append((n, rt))
    dropped += int(np.sum(d["n_dropped"]))
print("runs 0-72: converged False total:", conv_false)
print("runs 0-72: recomputed True total:", rec_true, "in", rec_runs)
print("runs 0-72: sum n_dropped:", dropped)
oof_conv = 0; oof_rec = 0; oof_drop = 0; oof_rec_runs = []
for n in OOF:
    d = runs[n]
    cf = int(np.sum(~d["converged"]))
    oof_conv += cf
    rt = int(np.sum(d["recomputed"]))
    if rt:
        oof_rec += rt; oof_rec_runs.append((n, rt))
    oof_drop += int(np.sum(d["n_dropped"]))
print("OOF: converged False total:", oof_conv, " recomputed True total:", oof_rec,
      oof_rec_runs, " sum n_dropped:", oof_drop)
out["counts"] = {"conv_false": conv_false, "rec_true": rec_true,
                 "rec_runs": rec_runs, "dropped": dropped,
                 "oof_conv_false": oof_conv, "oof_rec_true": oof_rec,
                 "oof_rec_runs": oof_rec_runs, "oof_dropped": oof_drop}

# ---------------------------------------------------------------- (三) err vs sqrt(V)
print("\n=== (三) err / sqrt(diag V_tot) - 1 ===")
def errdev(n, cfg):
    d = runs[n]
    if d is None:
        return None
    diag = np.sqrt(np.diag(cfgs[cfg]))
    sel = ~d["recomputed"]
    if not np.any(sel):
        return None
    r = d["err"][sel] / diag[None, :] - 1.0
    k = np.unravel_index(np.argmax(np.abs(r)), r.shape)
    return float(r[k]), int(k[0]), int(k[1])

worst = (0.0, None, None, None)
nchecked = 0
for n in RUNS:
    if not s4runs[n]["active"]:
        continue
    val = errdev(n, s4runs[n]["cfg"])
    if val is None:
        continue
    nchecked += int(np.sum(~runs[n]["recomputed"]))
    if worst[1] is None or abs(val[0]) > abs(worst[0]):
        worst = (val[0], n, val[1], val[2])
print("runs 0-72 (recomputed False), {} pseudo experiments checked".format(nchecked))
print("max |err/sqrt(V)-1| over runs 0-72 (recomputed False): {:.6g} at run {} pe#{} param {}".format(
    *worst))
oworst = (0.0, None)
nocheck = 0
for n in OOF:
    val = errdev(n, "K")
    if val is None:
        continue
    nocheck += int(np.sum(~runs[n]["recomputed"]))
    if oworst[1] is None or abs(val[0]) > abs(oworst[0]):
        oworst = (val[0], n)
print("OOF, {} pseudo experiments checked".format(nocheck))
print("max for OOF vs config_K: {:.6g} in {}".format(*oworst))
out["err_vs_V"] = {"max": worst[0], "run": worst[1], "pe": worst[2], "param": worst[3],
                   "oof_max": oworst[0], "oof_run": oworst[1],
                   "n_checked": nchecked, "oof_n_checked": nocheck}

# ---------------------------------------------------------------- (四) criterion 0(e)
print("\n=== (四) 第 0 条 (e) ===")
e_res = {}
for n, cfg in (("K_zero", "K"), ("S_zero", "S")):
    d = runs[n]
    N = d["theta_hat"].shape[0]
    pbar = np.array([np.mean(pulls(d, i)) for i in range(12)])
    qv = maha(N, pbar, cfgs[cfg])
    e_res[n] = {"quantity": qv, "pass": bool(qv <= 29.8), "N": N}
    print("{}: N={} quantity={:.4f} pass={}".format(n, N, qv, qv <= 29.8))
out["criterion0e"] = e_res

# ---------------------------------------------------------------- (五) criterion 1 + small
print("\n=== (五) 判据 1 与小样本 ===")
rows = []
rowmap = {}
for i, p in enumerate(PARAMS):
    ps = []
    signs = []
    for k in (1, 2, 3, 4):
        d = runs["K_{}_{}".format(p, k)]
        ps.append(pulls(d, i))
        signs.append(np.sign(d["theta_star"][i]))
    p_all = np.concatenate(ps)
    sg = np.concatenate([ps[j] * signs[j] for j in range(4)])
    m, n1, n196 = countN(p_all)
    signed = float(np.mean(sg))
    ok = pass200(p_all) and abs(signed) <= 0.30
    rows.append((p, m, signed, n1, n196, ok))
    rowmap[p] = {"mean": m, "signed_mean": signed, "n1": n1, "n196": n196,
                 "pass_three": bool(pass200(p_all)), "pass": bool(ok)}
print("  param          mean      signed   <=1   <=1.96  pass")
for r in rows:
    print("  {:10s} {:9.4f} {:9.4f} {:4d} {:6d}  {}".format(*r))
for p, i in (("kappa_g0", 1), ("d_g0", 4)):
    ps = [pulls(runs["S_{}_{}".format(p, k)], i) for k in (1, 2, 3, 4)]
    sg = [ps[j] * np.sign(runs["S_{}_{}".format(p, k)]["theta_star"][i]) for j, k in enumerate((1, 2, 3, 4))]
    p_all = np.concatenate(ps); sg_all = np.concatenate(sg)
    m, n1, n196 = countN(p_all)
    signed = float(np.mean(sg_all))
    ok = pass200(p_all) and abs(signed) <= 0.30
    rows.append(("S_" + p, m, signed, n1, n196, ok))
    rowmap["S_" + p] = {"mean": m, "signed_mean": signed, "n1": n1, "n196": n196,
                        "pass_three": bool(pass200(p_all)), "pass": bool(ok)}
    print("  {:10s} {:9.4f} {:9.4f} {:4d} {:6d}  {}".format(*rows[-1]))
comb = np.concatenate([np.concatenate([pulls(runs["K_{}_{}".format(p, k)], i)
                                       for k in (1, 2, 3, 4)]) for i, p in enumerate(PARAMS)])
c1 = int(np.sum(np.abs(comb) <= 1.0))
c1ok = 1541 <= c1 <= 1734
print("  combined: n={} #|pull|<=1 = {} pass={}".format(len(comb), c1, c1ok))
means = [r[1] for r in rows[:12]]; smeans = [r[2] for r in rows[:12]]
n1s = [r[3] for r in rows[:12]]; n196s = [r[4] for r in rows[:12]]
imax = int(np.argmax(np.abs(means))); ismax = int(np.argmax(np.abs(smeans)))
print("  max |mean| = {:.4f} ({})".format(means[imax], PARAMS[imax]))
print("  max |signed| = {:.4f} ({})".format(smeans[ismax], PARAMS[ismax]))
print("  #<=1 range {} .. {} ; #<=1.96 range {} .. {}".format(min(n1s), max(n1s), min(n196s), max(n196s)))
out["criterion1"] = {"rows": rowmap, "combined_n1": c1, "combined_n": int(len(comb)),
                     "combined_pass": bool(c1ok),
                     "max_abs_mean": [means[imax], PARAMS[imax]],
                     "max_abs_signed": [smeans[ismax], PARAMS[ismax]],
                     "n1_range": [min(n1s), max(n1s)], "n196_range": [min(n196s), max(n196s)]}

# ---------------------------------------------------------------- (六) far from zero
print("\n=== (六) 远离零 ===")
far = {}
far_ok = True
for i, p in enumerate(PARAMS):
    n = "FAR_{}".format(p)
    d = runs[n]
    if d is None:
        continue
    pv = pulls(d, i)
    m, n1, n196 = countN(pv)
    ok = pass50(pv)
    far_ok = far_ok and ok
    far[n] = {"mean": m, "n1": n1, "n196": n196, "pass": bool(ok)}
    print("  {:12s} mean={:8.4f} #<=1={:3d} #<=1.96={:3d} pass={}".format(n, m, n1, n196, ok))
out["far"] = far

# ---------------------------------------------------------------- (七) criterion 2
print("\n=== (七) 判据 2 (Z_eps_g0_prior) ===")
d = runs["Z_eps_g0_prior"]
c2 = {}; c2ok = True
for i, p in enumerate(PARAMS):
    pv = pulls(d, i)
    m, n1, n196 = countN(pv)
    ok = pass50(pv)
    c2ok = c2ok and ok
    c2[p] = {"mean": m, "n1": n1, "n196": n196, "pass": bool(ok)}
    print("  {:10s} mean={:9.4f} #<=1={:3d} #<=1.96={:3d} pass={}".format(p, m, n1, n196, ok))
i_eps = PARAMS.index("eps_g0")
print("  eps_g0 recovered mean = {:.6g} ; injected = {:.6g}".format(
    float(np.mean(d["theta_hat"][:, i_eps])), float(d["theta_star"][i_eps])))
out["criterion2"] = {"rows": c2, "pass": bool(c2ok),
                     "eps_g0_mean": float(np.mean(d["theta_hat"][:, i_eps])),
                     "eps_g0_injected": float(d["theta_star"][i_eps])}

# ---------------------------------------------------------------- (八) criterion 3
print("\n=== (八) 判据 3 ===")
c3 = {}; c3ok = True
for n, ps in (("BEY_a", ["a_g0", "a_g1"]), ("BEY_kappa", ["kappa_g0", "kappa_g1"])):
    d = runs[n]
    vals = []
    for p in ps:
        i = PARAMS.index(p)
        vals.append((p, float(np.mean(pulls(d, i)))))
    ncf = int(np.sum(~d["converged"]))
    ok = all(abs(v) <= 0.60 for _, v in vals) and ncf <= 5
    c3ok = c3ok and ok
    c3[n] = {"means": vals, "converged_false": ncf, "pass": bool(ok)}
    for p, v in vals:
        print("  {:10s} {:10s} mean pull = {:9.5f}".format(n, p, v))
    print("  {:10s} converged False = {} ; pass = {}".format(n, ncf, ok))
out["criterion3"] = {"rows": c3, "pass": bool(c3ok)}

# ---------------------------------------------------------------- (九) criterion 4
print("\n=== (九) 判据 4 (全模拟) ===")
inj = s6["injections"]
zero = inj["zero"]
zth = np.asarray(zero["theta_hat"], float)
items = []
for name, v in inj.items():
    if name == "zero":
        continue
    ths = np.asarray(v["theta_star"], float)
    mm = np.asarray(v["m"], float)
    th = np.asarray(v["theta_hat"], float)
    for i in range(12):
        if ths[i] == 0.0:
            continue
        dif = th[:, i] - zth[:, i]
        D = float(np.mean(dif))
        e_ = float(np.std(dif, ddof=1) / np.sqrt(10))
        tol = 0.10 * abs(float(ths[i])) + e_
        judged = bool(0.10 * abs(float(ths[i])) >= 3.0 * e_)
        ratio = abs(D - float(mm[i])) / tol
        passed = bool(abs(D - float(mm[i])) <= tol) if judged else None
        items.append({"inj": name, "param": PARAMS[i], "theta_star": float(ths[i]),
                      "D": D, "e": e_, "m": float(mm[i]), "tol": tol,
                      "judged": judged, "pass": passed, "ratio": float(ratio)})
for it in items:
    print("  {:10s} {:10s} th*={:11.5g} D={:11.5g} e={:10.4g} m={:11.5g} tol={:10.4g} "
          "{} {} ratio={:.4f}".format(it["inj"], it["param"], it["theta_star"], it["D"],
                                      it["e"], it["m"], it["tol"],
                                      "judge" if it["judged"] else "report",
                                      it["pass"] if it["judged"] else "-", it["ratio"]))
judged = [it for it in items if it["judged"]]
c4ok = all(it["pass"] for it in judged)
worst4 = max(judged, key=lambda it: it["ratio"])
print("  items:", len(items), " judged:", len(judged))
print("  max |D-m|/tol among judged: {:.4f} ({}, {})".format(worst4["ratio"], worst4["inj"], worst4["param"]))
rep = [it for it in items if not it["judged"]]
print("  report-only |D-m|/tol:", ["{} {} {:.4f}".format(it["inj"], it["param"], it["ratio"]) for it in rep])
out["criterion4"] = {"items": items, "n_items": len(items), "n_judged": len(judged),
                     "pass": bool(c4ok), "max_ratio_judged": worst4["ratio"],
                     "max_ratio_judged_where": [worst4["inj"], worst4["param"]],
                     "report_only": [[it["inj"], it["param"], it["ratio"]] for it in rep]}

# ---------------------------------------------------------------- (十) criterion 5
print("\n=== (十) 判据 5 (只报告) ===")
c5 = {}; c5any = False
for i, p in enumerate(PARAMS):
    if p.startswith("eps"):
        continue
    col = zth[:, i]
    mean = float(np.mean(col))
    err = float(np.std(col, ddof=1) / np.sqrt(10))
    r = mean / err
    c5[p] = {"mean": mean, "err": err, "ratio": r}
    c5any = c5any or abs(r) > 5.68
    print("  {:10s} mean={:13.6g} err={:12.4g} ratio={:9.4f}".format(p, mean, err, r))
print("  any |ratio| > 5.68:", c5any)
out["criterion5"] = {"rows": c5, "any_over": bool(c5any)}

# ---------------------------------------------------------------- (十一) four forms
print("\n=== (十一) 四种形式 ===")
ref_chi = runs["K_zero"]["chi2"].copy()
other_chi = []
for p in PARAMS:
    for k in (1, 2, 3, 4):
        other_chi.append(runs["K_{}_{}".format(p, k)]["chi2"])
other_chi = np.concatenate(other_chi)
allref = np.concatenate([ref_chi, other_chi])
nref = len(allref)
ks = sps.ks_2samp(ref_chi, other_chi)
print("  reference set: {} (K_zero {} + others {})".format(nref, len(ref_chi), len(other_chi)))
print("  KS(K_zero vs others) p = {:.6g}".format(ks.pvalue))
print("  mean chi2 = {:.6f}  std(ddof=1) = {:.6f}".format(float(np.mean(allref)), float(np.std(allref, ddof=1))))
forms = {}; any_fail = False
for n in OOF:
    d = runs[n]
    pv = np.array([(1 + int(np.sum(allref >= c))) / (nref + 1) for c in d["chi2"]])
    off = np.array([np.mean(d["theta_hat"][:, i] / d["err"][:, i]) for i in range(12)])
    imax = int(np.argmax(np.abs(off)))
    med = float(np.median(pv))
    low = int(np.sum(pv < 0.05))
    fail = bool(abs(off[imax]) > 2.0 and med >= 0.05)
    any_fail = any_fail or fail
    forms[n] = {"max_abs_offset": float(off[imax]), "param": PARAMS[imax],
                "median_p": med, "n_below_005": low, "fail": fail}
    print("  {:6s} max|offset|={:9.4f} ({:10s}) median p={:.4f} p<0.05: {:2d} fail={}".format(
        n, off[imax], PARAMS[imax], med, low, fail))
out["forms"] = {"rows": forms, "any_fail": bool(any_fail),
                "ks_p": float(ks.pvalue), "ref_n": int(nref),
                "mean_chi2": float(np.mean(allref)), "std_chi2": float(np.std(allref, ddof=1)),
                "kzero_n": int(len(ref_chi))}

# ---------------------------------------------------------------- (十二) midpoints
print("\n=== (十二) 取中点的条件 ===")
lim = 0.1 / np.sqrt(200)
cms = s4["centres_taken_as_midpoints"]
mid_res = []
for c in cms:
    hd = np.asarray(c["half_distance_in_errors"], float)
    largest = float(np.max(np.abs(hd)))
    pts = [float(x) for x in c["points_two_fits_apart_differ_by"]]
    ok = bool(largest <= lim and all(x < 0.001 for x in pts))
    mid_res.append({"label": c["label"], "largest_half_distance": largest,
                    "limit": lim, "points": pts, "satisfied": ok})
    print("  {:8s} largest half distance={:.6g} limit={:.6g} points={} satisfied={}".format(
        c["label"], largest, lim, pts, ok))
print("  elements:", len(cms))
mid_runs = [n for n in RUNS if s4runs[n].get("centre_is_a_midpoint")]
print("  runs with centre_is_a_midpoint:", mid_runs)
n6 = len(s6.get("centres_taken_as_midpoints") or [])
print("  S6_fullsim top-level centres_taken_as_midpoints:", n6)
out["midpoints"] = {"elements": mid_res, "runs": mid_runs, "s6_count": int(n6),
                    "limit": lim}

# ---------------------------------------------------------------- (十三) verdict
print("\n=== (十三) 重数的 G3 通过与每条 ===")
items_v = {
    "criterion0e_K": e_res["K_zero"]["pass"],
    "criterion0e_S": e_res["S_zero"]["pass"],
    "criterion1": bool(all(r[5] for r in rows[:12]) and c1ok),
    "small_sample": bool(all(r[5] for r in rows[12:])),
    "far_from_zero": bool(far_ok),
    "criterion2": bool(c2ok),
    "criterion3": bool(c3ok),
    "criterion4": bool(c4ok),
    "forms": bool(not any_fail),
    "midpoint_conditions": bool(all(m["satisfied"] for m in mid_res)),
}
passed = all(v for k, v in items_v.items() if k != "midpoint_conditions")
for k, v in items_v.items():
    print("  {:22s} {}".format(k, v))
print("  G3 passed (my count):", bool(passed))
out["verdict"] = {"items": {k: bool(v) for k, v in items_v.items()},
                  "G3_passed": bool(passed),
                  "criterion1_rows_pass": {r[0]: bool(r[5]) for r in rows},
                  "note": "0(a)-(d),(f) not recomputed"}

with open(os.path.join(OUT, "REV11_numbers.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
print("\n[numbers written to REV11_numbers.json]")
