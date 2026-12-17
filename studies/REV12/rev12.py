import sys, os, re, json, hashlib
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
from scipy import stats

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
G = os.path.join(ROOT, "studies", "G3-r")
PARTS = os.path.join(G, "parts")
OUT = os.path.join(ROOT, "studies", "REV12")
PN = ["a_g0","kappa_g0","c_g0","s_g0","d_g0","eps_g0","a_g1","kappa_g1","c_g1","s_g1","d_g1","eps_g1"]
RUNS = ["K_zero"]
for p in PN:
    for k in range(1,5): RUNS.append("K_%s_%d" % (p,k))
RUNS.append("S_zero")
for k in range(1,5): RUNS.append("S_kappa_g0_%d" % k)
for k in range(1,5): RUNS.append("S_d_g0_%d" % k)
for p in PN: RUNS.append("FAR_" + p)
RUNS += ["Z_eps_g0_prior","BEY_a","BEY_kappa"]
assert len(RUNS) == 73
OOF = ["OOF_a","OOF_b","OOF_c","OOF_d"]
ALLRUNS = RUNS + OOF
NUM = {}

def sha(path):
    h = hashlib.sha256()
    with open(path,"rb") as f:
        for ch in iter(lambda: f.read(1<<20), b""): h.update(ch)
    return h.hexdigest()

print("== 0. sha256 of files read ==")
bad = 0; nchk = 0
for line in open(os.path.join(ROOT,"task_book","REV12_payload","inputs_sha256.txt"), encoding="utf-8"):
    line = line.rstrip("\n")
    if not line: continue
    h, path = line.split("  ", 1)
    if path.startswith("studies/G3-r/parts/") or path in ("studies/G3-r/S4_runs.json","studies/G3-r/S6_fullsim.json"):
        nchk += 1
        if sha(os.path.join(ROOT, path.replace("/", os.sep))) != h:
            print("MISMATCH", path); bad += 1
print("checked", nchk, "mismatches", bad)
if bad: sys.exit(1)

def count_N(x):
    x = np.asarray(x, float)
    return float(x.mean()), int((np.abs(x) <= 1).sum()), int((np.abs(x) <= 1.96).sum())
def ok_line(mean, n1, n196, size):
    if size == 200: return abs(mean) <= 0.30 and 108 <= n1 <= 163 and n196 >= 175
    if size == 50: return abs(mean) <= 0.60 and 20 <= n1 <= 47 and n196 >= 39
    raise ValueError
def quant_e(pulls, V):
    N = pulls.shape[0]; pb = pulls.mean(axis=0)
    d = np.sqrt(np.diag(V)); R = V / np.outer(d, d)
    return float(N * pb @ np.linalg.solve(R, pb))
def crit4(hats, zero_hat, th, m, i):
    diffs = hats[:, i] - zero_hat[:, i]
    D_ = diffs.mean(); e = diffs.std(ddof=1) / np.sqrt(len(diffs))
    tol = 0.10 * abs(th[i]) + e
    judged = 0.10 * abs(th[i]) >= 3 * e
    return D_, e, tol, bool(judged), bool(abs(D_ - m[i]) <= tol)
def pval(ref, c):
    ref = np.asarray(ref); return (1 + (ref >= c).sum()) / (len(ref) + 1)

print("== 1. self-checks (expected / got) ==")
t = [-2.5,-1.96,-1,-0.5,0,0.5,1,1.96,2.5,3]
print("count_N: expected (0.35, 5, 7) got", count_N(t))
print("quant_e: expected 24 got", quant_e(np.full((200,12), 0.1), np.eye(12)))
dd = np.arange(1, 11) * 0.001
th = np.zeros(12); th[0] = 0.05; mm = np.zeros(12); mm[0] = 0.005
hh = np.zeros((10, 12)); hh[:, 0] = dd
r = crit4(hh, np.zeros((10,12)), th, mm, 0)
print("crit4: expected D=0.0055 e=0.000957427 judged True pass True; got D=%.7f e=%.9f judged=%s pass=%s" % (r[0], r[1], r[3], r[4]))
print("pval: expected 0.4 got", pval([1,2,3,4], 3.5))

S4 = json.load(open(os.path.join(G, "S4_runs.json"), encoding="utf-8"))
S6 = json.load(open(os.path.join(G, "S6_fullsim.json"), encoding="utf-8"))
CFG = {c: np.load(os.path.join(PARTS, "config_%s.npz" % c))["V_tot"] for c in "KSZ"}
fre = re.compile(r"^pe_(.+)_(\d{3})_(\d{3})\.npz$")
byname = {}
for f in sorted(os.listdir(PARTS)):
    mt = fre.match(f)
    if mt: byname.setdefault(mt.group(1), []).append((int(mt.group(2)), int(mt.group(3)), f))
D = {}
for name in ALLRUNS:
    fl = sorted(byname.get(name, []))
    if not fl: D[name] = None; continue
    parts = [np.load(os.path.join(PARTS, f)) for _,_,f in fl]
    d = {"nfiles": len(fl), "ranges": [(a,b) for a,b,_ in fl]}
    for k in ["b","theta_hat","err","chi2","n_fits","converged","recomputed","n_dropped","last_move"]:
        d[k] = np.concatenate([np.atleast_1d(p[k]) for p in parts])
    d["theta_star_all"] = [p["theta_star"] for p in parts]
    d["m_all"] = [p["m"] for p in parts]
    d["seed_all"] = [int(np.asarray(p["seed"])) for p in parts]
    d["theta_star"] = parts[0]["theta_star"]; d["m"] = parts[0]["m"]
    d["n"] = len(d["b"])
    D[name] = d
extra = [k for k in byname if k not in ALLRUNS]
print("parts-file run names not in the 77:", extra)

print("== (一) completeness ==")
tot = 0; seeds = {}; allok = True
for i, name in enumerate(ALLRUNS):
    d = D[name]
    s4 = S4["runs"].get(name)
    if d is None:
        print("%2d %-16s no files; S4 active=%s n=%s" % (i, name, None if s4 is None else s4["active"], None if s4 is None else s4["n"]))
        continue
    if i <= 72: tot += d["n"]
    bok = sorted(d["b"].tolist()) == list(range(d["n"]))
    seedok = all(s == 81300000 + 1000 * i for s in d["seed_all"])
    seeds[name] = d["seed_all"][0]
    line = "%2d %-16s files=%d ranges=%s n=%d b_ok=%s seed=%s seed_ok=%s" % (i, name, d["nfiles"], d["ranges"], d["n"], bok, d["seed_all"], seedok)
    if s4 is not None:
        mok = all(np.array_equal(x, np.array(s4["m"])) for x in d["m_all"])
        tok = all(np.array_equal(x, np.array(s4["theta"])) for x in d["theta_star_all"])
        line += " m_eq_S4=%s theta_eq_S4=%s n_eq_S4=%s active=%s" % (mok, tok, d["n"] == s4["n"], s4["active"])
        allok &= mok and tok and d["n"] == s4["n"]
    else:
        line += " (no S4 entry)"
    allok &= bok and seedok
    fin = bool(np.isfinite(d["theta_hat"]).all() and np.isfinite(d["chi2"]).all())
    line += " finite=%s" % fin; allok &= fin
    print(line)
print("total pseudo-experiments in runs 0..72 with files:", tot)
NUM["total_pe_0_72"] = tot
inactive = [n for n in RUNS if S4["runs"][n]["active"] is False]
print("active=False runs:", inactive, "| any of them with files:", [n for n in inactive if D[n] is not None])
print("runs 0..72 without files:", [n for n in RUNS if D[n] is None])
print("seeds all distinct:", len(set(seeds.values())) == len(seeds), "| all (1) checks ok:", allok)
print("S4 sum of n over runs with files:", sum(S4["runs"][n]["n"] for n in RUNS if D[n] is not None), "; S4 pseudo_experiments:", S4["pseudo_experiments"])

print("== (二) counts ==")
def cnts(names):
    nc = 0; rc = 0; rcruns = []; nd = 0
    for n in names:
        d = D[n]
        if d is None: continue
        a = int((~d["converged"].astype(bool)).sum()); b = int(d["recomputed"].astype(bool).sum())
        nc += a; rc += b; nd += int(np.sum(d["n_dropped"]))
        if b: rcruns.append((n, b))
    return nc, rc, rcruns, nd
c = cnts(RUNS); print("runs 0..72: converged=False", c[0], "| recomputed=True", c[1], c[2], "| n_dropped sum", c[3])
NUM["nonconv"], NUM["recomputed"], NUM["n_dropped"] = c[0], c[1], c[3]
c2 = cnts(OOF); print("OOF: converged=False", c2[0], "| recomputed=True", c2[1], c2[2], "| n_dropped sum", c2[3])
NUM["oof_nonconv"], NUM["oof_recomputed"], NUM["oof_n_dropped"] = c2[0], c2[1], c2[3]

print("== (三) err vs sqrt(diag V_tot) ==")
def errdev(names, cfgof):
    mx = 0.0; cnt = 0
    for n in names:
        d = D[n]
        if d is None: continue
        sel = ~d["recomputed"].astype(bool)
        if sel.sum() == 0: continue
        r_ = np.abs(d["err"][sel] / np.sqrt(np.diag(CFG[cfgof(n)])) - 1).max(); mx = max(mx, float(r_)); cnt += int(sel.sum())
    return mx, cnt
e1 = errdev(RUNS, lambda n: S4["runs"][n]["cfg"]); print("runs 0..72: max |err/sqrt(Vdiag)-1| = %.6g over %d non-recomputed experiments" % e1)
e2 = errdev(OOF, lambda n: "K"); print("OOF vs config_K: max = %.6g over %d" % e2)
NUM["err_dev_max"] = e1[0]; NUM["err_dev_oof_max"] = e2[0]

def pulls(name):
    d = D[name]; return (d["theta_hat"] - d["m"][None, :]) / d["err"]

print("== (四) item 0 (e) ==")
qK = quant_e(pulls("K_zero"), CFG["K"]); qS = quant_e(pulls("S_zero"), CFG["S"])
print("K_zero: %.4f pass=%s" % (qK, qK <= 29.8)); print("S_zero: %.4f pass=%s" % (qS, qS <= 29.8))
NUM["e_K"], NUM["e_S"] = qK, qS

print("== (五) criterion 1 and small samples ==")
def crit1_row(label, runs, pi):
    pl = np.concatenate([pulls(r_)[:, pi] for r_ in runs])
    sg = np.concatenate([pulls(r_)[:, pi] * np.sign(D[r_]["theta_star"][pi]) for r_ in runs])
    mean, n1, n196 = count_N(pl); smean = float(sg.mean())
    ok = ok_line(mean, n1, n196, 200) and abs(smean) <= 0.30
    print("%-10s mean=%+.4f signed=%+.4f n<=1:%d n<=1.96:%d size=%d pass=%s" % (label, mean, smean, n1, n196, len(pl), ok))
    return dict(mean=mean, smean=smean, n1=n1, n196=n196, ok=bool(ok), pl=pl)
C1 = {}
for pi, p in enumerate(PN):
    C1[p] = crit1_row(p, ["K_%s_%d" % (p,k) for k in range(1,5)], pi)
comb = sum(C1[p]["n1"] for p in PN)
comb_ok = 1541 <= comb <= 1734
print("combined n<=1 over 2400 pulls:", comb, "pass=", comb_ok, "| size", sum(len(C1[p]["pl"]) for p in PN))
SM = {}
SM["kappa_g0"] = crit1_row("S:kappa_g0", ["S_kappa_g0_%d" % k for k in range(1,5)], 1)
SM["d_g0"] = crit1_row("S:d_g0", ["S_d_g0_%d" % k for k in range(1,5)], 4)
am = max(PN, key=lambda p: abs(C1[p]["mean"])); sm = max(PN, key=lambda p: abs(C1[p]["smean"]))
print("range |mean| max: %.4f (%s) | |signed mean| max: %.4f (%s) | n<=1 min %d max %d | n<=1.96 min %d max %d" % (
    abs(C1[am]["mean"]), am, abs(C1[sm]["smean"]), sm, min(C1[p]["n1"] for p in PN), max(C1[p]["n1"] for p in PN),
    min(C1[p]["n196"] for p in PN), max(C1[p]["n196"] for p in PN)))
NUM["crit1"] = {p: {k: v for k, v in C1[p].items() if k != "pl"} for p in PN}
NUM["crit1_combined"] = comb; NUM["crit1_combined_ok"] = bool(comb_ok)
NUM["small"] = {k: {kk: vv for kk, vv in v.items() if kk != "pl"} for k, v in SM.items()}

print("== (六) far from zero ==")
FARok = {}; NUM["far"] = {}
for pi, p in enumerate(PN):
    n = "FAR_" + p
    if D[n] is None: print(n, "no files"); continue
    mean, n1, n196 = count_N(pulls(n)[:, pi]); ok = ok_line(mean, n1, n196, 50)
    print("%-10s size=%d mean=%+.4f n<=1:%d n<=1.96:%d pass=%s" % (n, D[n]["n"], mean, n1, n196, ok))
    FARok[n] = bool(ok); NUM["far"][n] = dict(mean=mean, n1=n1, n196=n196, ok=bool(ok))

print("== (七) criterion 2 ==")
Zp = pulls("Z_eps_g0_prior"); Zok = {}; NUM["crit2"] = {}
for pi, p in enumerate(PN):
    mean, n1, n196 = count_N(Zp[:, pi]); ok = ok_line(mean, n1, n196, 50)
    print("%-9s mean=%+.4f n<=1:%d n<=1.96:%d pass=%s" % (p, mean, n1, n196, ok))
    Zok[p] = bool(ok); NUM["crit2"][p] = dict(mean=mean, n1=n1, n196=n196, ok=bool(ok))
zd = D["Z_eps_g0_prior"]
print("eps_g0: mean theta_hat = %.6g ; injected theta_star = %.6g ; m = %.6g" % (zd["theta_hat"][:, 5].mean(), zd["theta_star"][5], zd["m"][5]))
NUM["crit2_eps_mean"] = float(zd["theta_hat"][:, 5].mean()); NUM["crit2_eps_theta"] = float(zd["theta_star"][5])

print("== (八) criterion 3 ==")
B = {}; NUM["crit3"] = {}
for n, ps in [("BEY_a", (0, 6)), ("BEY_kappa", (1, 7))]:
    pl = pulls(n); mm_ = [float(pl[:, i].mean()) for i in ps]
    nc = int((~D[n]["converged"].astype(bool)).sum())
    ok = all(abs(x) <= 0.60 for x in mm_) and nc <= 5
    print("%-10s mean pulls (%s, %s) = %+.4f, %+.4f ; converged=False: %d ; pass=%s" % (n, PN[ps[0]], PN[ps[1]], mm_[0], mm_[1], nc, ok))
    B[n] = bool(ok); NUM["crit3"][n] = dict(means=mm_, nonconv=nc, ok=bool(ok))

print("== (九) criterion 4 ==")
inj = S6["injections"]; zh = np.array(inj["zero"]["theta_hat"])
print("S6 names equal PN:", S6["names"] == PN)
rows = []
for key, v in inj.items():
    if key == "zero": continue
    hh_ = np.array(v["theta_hat"]); ts = np.array(v["theta_star"]); m_ = np.array(v["m"])
    for i in range(12):
        if ts[i] == 0: continue
        Dd, e, tol, judged, ok = crit4(hh_, zh, ts, m_, i)
        ratio = abs(Dd - m_[i]) / tol
        rows.append(dict(inj=key, par=PN[i], theta=float(ts[i]), D=float(Dd), e=float(e), m=float(m_[i]), tol=float(tol), judged=judged, ok=ok, ratio=float(ratio)))
        print("%-9s %-9s theta*=%.6g D=%.6g e=%.4g m=%.6g tol=%.6g %s pass=%s ratio=%.4f" % (key, PN[i], ts[i], Dd, e, m_[i], tol, "judged" if judged else "report-only", ok, ratio))
jr = [r_ for r_ in rows if r_["judged"]]; rr = [r_ for r_ in rows if not r_["judged"]]
print("items:", len(rows), "| judged:", len(jr), "| max ratio among judged: %.4f" % max(r_["ratio"] for r_ in jr),
      "| report-only ratios:", [round(r_["ratio"], 4) for r_ in rr], "| all judged pass:", all(r_["ok"] for r_ in jr))
NUM["crit4_rows"] = rows; NUM["crit4_items"] = len(rows); NUM["crit4_judged"] = len(jr)
NUM["crit4_ok"] = bool(all(r_["ok"] for r_ in jr)); NUM["crit4_max_ratio"] = max(r_["ratio"] for r_ in jr)

print("== (十) criterion 5 (report only) ==")
c5 = []
for i, p in enumerate(PN):
    if p.startswith("eps"): continue
    mean = zh[:, i].mean(); err = zh[:, i].std(ddof=1) / np.sqrt(zh.shape[0])
    c5.append(dict(par=p, mean=float(mean), err=float(err), ratio=float(mean / err)))
    print("%-9s mean=%.6g err=%.6g mean/err=%+.4f" % (p, mean, err, mean / err))
print("n parameters:", len(c5), "| any |mean/err| > 5.68:", any(abs(r_["ratio"]) > 5.68 for r_ in c5))
NUM["crit5"] = c5

print("== (十一) four forms ==")
ref = np.concatenate([D["K_zero"]["chi2"]] + [D["K_%s_%d" % (p,k)]["chi2"] for p in PN for k in range(1,5)])
print("reference set size:", len(ref))
forms_fail = {}; NUM["forms"] = {}
for n in OOF:
    d = D[n]; off = (d["theta_hat"] / d["err"]).mean(axis=0)
    j = int(np.argmax(np.abs(off))); pv = np.array([pval(ref, c_) for c_ in d["chi2"]])
    med = float(np.median(pv)); n05 = int((pv < 0.05).sum()); fail = bool(abs(off[j]) > 2 and med >= 0.05)
    print("%-6s n=%d max|offset|=%.4f (%s) median p=%.4f  n(p<0.05)=%d  fail=%s" % (n, d["n"], abs(off[j]), PN[j], med, n05, fail))
    forms_fail[n] = fail; NUM["forms"][n] = dict(max_off=float(abs(off[j])), par=PN[j], med_p=med, n05=n05, fail=fail)
k0 = D["K_zero"]["chi2"]; rest = ref[len(k0):]
ks = stats.ks_2samp(k0, rest)
print("KS K_zero(%d) vs rest(%d): stat=%.4f p=%.4f" % (len(k0), len(rest), ks.statistic, ks.pvalue))
print("chi2 reference: mean=%.4f std(n-1)=%.4f" % (ref.mean(), ref.std(ddof=1)))
NUM["ks_p"] = float(ks.pvalue); NUM["ref_mean"] = float(ref.mean()); NUM["ref_std"] = float(ref.std(ddof=1))

print("== (十二) midpoint condition ==")
cm = S4["centres_taken_as_midpoints"]; lim = 0.1 / np.sqrt(200); mid_ok = True; NUM["mid"] = []
print("S4 elements:", len(cm), "| 0.1/sqrt(200) = %.6g" % lim)
for el in cm:
    hd = float(np.max(np.abs(el["half_distance_in_errors"]))); df = el["points_two_fits_apart_differ_by"]
    ok = hd <= lim and all(abs(x) < 0.001 for x in np.atleast_1d(df))
    mid_ok &= ok
    print("  label=%s max half-distance=%.6g  differ_by=%s  satisfied=%s" % (el["label"], hd, df, ok))
    NUM["mid"].append(dict(label=el["label"], max_hd=hd, ok=bool(ok), largest=float(el["largest_half_distance"])))
print("runs with centre_is_a_midpoint true:", [n for n in RUNS if S4["runs"][n].get("centre_is_a_midpoint") is True])
print("S6 top-level centres_taken_as_midpoints elements:", len(S6["centres_taken_as_midpoints"]))

print("== (十三) G3 passed (my count) ==")
items = {
 "0e_K": qK <= 29.8, "0e_S": qS <= 29.8,
 "crit1_all_12": all(C1[p]["ok"] for p in PN), "crit1_combined": comb_ok,
 "small_kappa_g0": SM["kappa_g0"]["ok"], "small_d_g0": SM["d_g0"]["ok"],
 "far_all": all(FARok.values()), "crit2_all": all(Zok.values()), "crit3_both": all(B.values()),
 "crit4_judged_all": NUM["crit4_ok"], "forms_none_fail": not any(forms_fail.values()),
}
for k, v in items.items(): print("%-18s %s" % (k, bool(v)))
g3 = all(items.values()); print("G3 passed (my count):", bool(g3), "| midpoint condition (separate):", bool(mid_ok))
NUM["items"] = {k: bool(v) for k, v in items.items()}; NUM["G3"] = bool(g3); NUM["mid_ok"] = bool(mid_ok)
json.dump(NUM, open(os.path.join(OUT, "REV12_numbers.json"), "w", encoding="utf-8"), indent=1)
