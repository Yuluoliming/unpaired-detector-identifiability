import numpy as np, json, glob, os
from scipy import stats
np.set_printoptions(linewidth=250, precision=2, suppress=True)
P = "probes/2026-11-22_g3_fit_sandbox/parts3/"
NAMES = ["a0","k0","c0","s0","d0","e0","a1","k1","c1","s1","d1","e1"]
runs = json.load(open(P + "runs.json"))
cfg = {k: np.load(P + "config_%s.npz" % k, allow_pickle=True) for k in "KSZ"}

def load(run):
    fs = sorted(glob.glob(P + "pe_%s_[0-9]*.npz" % run))
    zs = [np.load(f, allow_pickle=True) for f in fs]
    th = np.concatenate([z["theta_hat"] for z in zs])
    out = dict(th=th, m=zs[0]["m"], ts=zs[0]["theta_star"], chi2=np.concatenate([z["chi2"] for z in zs]),
               nf=np.concatenate([z["n_fits"] for z in zs]), conv=np.concatenate([z["converged"] for z in zs]),
               rec=np.concatenate([z["recomputed"] for z in zs]), seeds=[int(z["seed"]) for z in zs],
               b=np.concatenate([z["b"] for z in zs]))
    for z in zs[1:]:
        assert np.array_equal(z["m"], zs[0]["m"]) and np.array_equal(z["theta_star"], zs[0]["theta_star"])
    return out

allrows, seeds = [], {}
print("2. per run, recomputed from theta_hat, m and V_tot of the configuration")
print("   run            n  seed      inj   mean  signed  sd   in1 in1.96  chi2   fits>2 notconv recomp")
res = {}
for run, info in runs.items():
    if not glob.glob(P + "pe_%s_[0-9]*.npz" % run): continue
    d = load(run); c = cfg.get(info["cfg"])
    if c is None: continue
    sig = np.sqrt(np.diag(c["V_tot"]))
    pull = (d["th"] - d["m"]) / sig
    assert np.allclose(d["ts"], info["theta"]), run
    res[run] = (d, pull)
    seeds[run] = d["seeds"]
    allrows.append(d["th"])
    inj = np.flatnonzero(d["ts"])
    j = inj[0] if len(inj) else None
    if j is None or len(inj) > 1:
        print("   %-14s %3d %9d  -    max|mean| %.2f (%s)  sd %.2f..%.2f  chi2 %.0f  %d %d %d" % (run, len(pull), d["seeds"][0], np.abs(pull.mean(0)).max(), NAMES[int(np.abs(pull.mean(0)).argmax())], pull.std(0, ddof=1).min(), pull.std(0, ddof=1).max(), d["chi2"].mean(), (d["nf"] > 2).sum(), (~d["conv"]).sum(), d["rec"].sum()))
    else:
        p = pull[:, j]
        print("   %-14s %3d %9d %s %+5.2f %+5.2f  %+5.2f  %.2f  %2d  %2d   %.0f   %d %d %d" % (run, len(p), d["seeds"][0], NAMES[j], d["ts"][j] / sig[j], p.mean(), np.sign(d["ts"][j]) * p.mean(), p.std(ddof=1), (np.abs(p) <= 1).sum(), (np.abs(p) <= 1.96).sum(), d["chi2"].mean(), (d["nf"] > 2).sum(), (~d["conv"]).sum(), d["rec"].sum()))

A = np.concatenate(allrows)
print("3. independence: %d fits, distinct theta_hat rows %d; seeds distinct across files: %s" % (len(A), len(np.unique(np.round(A, 14), axis=0)), len(set(sum(seeds.values(), []))) == sum(len(v) for v in seeds.values())))

for name, key in (("K_zero", "K"), ("S_zero", "S")):
    d, pull = res[name]; V = cfg[key]["V_tot"]; s = np.sqrt(np.diag(V)); R = V / np.outer(s, s)
    pb = pull.mean(0); N = len(pull)
    print("4. %s: N=%d  N pbar R^-1 pbar = %.2f (line 29.8)   mean pulls" % (name, N, N * pb @ np.linalg.solve(R, pb)), pb)
    print("   sd of pulls", pull.std(0, ddof=1), " within1", (np.abs(pull) <= 1).sum(0))

# 5. all K fits pooled: width of (theta_hat - m) against V_tot and against V_stat alone
K = [r for r in res if r.startswith("K_") and r not in ("K_kappa5",) and "oof" not in r]
dev = np.concatenate([res[r][0]["th"] - res[r][0]["m"] for r in K])
for lab, key in (("sqrt(V_tot)", "V_tot"), ("sqrt(V_stat)", "V_stat")):
    s = np.sqrt(np.diag(cfg["K"][key]))
    print("5. K, %d fits pooled (%d runs): sd of (theta_hat-m)/%s:" % (len(dev), len(K), lab), (dev / s).std(0, ddof=1))
pp = dev / np.sqrt(np.diag(cfg["K"]["V_tot"]))
print("   expected sd error %.3f; mean pull pooled" % (1 / np.sqrt(2 * len(dev))), pp.mean(0), " within1 frac", (np.abs(pp) <= 1).mean(0))
print("   ratio sqrt(V_tot)/sqrt(V_stat)", np.sqrt(np.diag(cfg["K"]["V_tot"]) / np.diag(cfg["K"]["V_stat"])))
emp = np.cov(dev.T); V = cfg["K"]["V_tot"]
ce = emp / np.sqrt(np.outer(np.diag(emp), np.diag(emp))); cv = V / np.sqrt(np.outer(np.diag(V), np.diag(V)))
print("   largest |corr(emp) - corr(V_tot)| %.3f; corr a0-e0: emp %.2f V_tot %.2f; a1-e1: emp %.2f V_tot %.2f" % (np.abs(ce - cv).max(), ce[0, 5], cv[0, 5], ce[6, 11], cv[6, 11]))
chi = np.concatenate([res[r][0]["chi2"] for r in K]); z0 = res["K_zero"][0]["chi2"]; rest = np.concatenate([res[r][0]["chi2"] for r in K if r != "K_zero"])
print("6. chi2 of K fits: mean %.1f sd %.1f (n %d); KS zero vs rest p=%.2f; statistics 792, nu 780" % (chi.mean(), chi.std(ddof=1), len(chi), stats.ks_2samp(z0, rest).pvalue))
for r in [x for x in res if "oof" in x]:
    d, pull = res[r]
    p = np.array([(1 + (chi >= v).sum()) / (len(chi) + 1) for v in d["chi2"]])
    sh = d["th"].mean(0) / np.sqrt(np.diag(cfg["K"]["V_tot"]))
    print("7. %s: n %d, median p %.3f, largest mean shift %.2f (%s)" % (r, len(p), np.median(p), np.abs(sh).max(), NAMES[int(np.abs(sh).argmax())]))
d, pull = res["Z_eps_g0_prior"]
print("8. Z only: eps_g0 recovered mean %.4f prior widths; injected %.4f" % (d["th"][:, 5].mean() / cfg["Z"]["prior"][5], d["ts"][5] / cfg["Z"]["prior"][5]))
f = json.load(open(P + "fs.json"))
print("9. full simulation zero: mean/err", np.array(f["zero_mean"]) / np.array(f["zero_err"]))
k = f["injections"]["kappa_g0"]; print("   keys of an injection:", list(k)[:20])
