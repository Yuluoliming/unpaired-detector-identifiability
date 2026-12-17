"""Charge-dependence of muon keeping: tag-and-probe counts in TauPlusX, DoubleMuParked, DYJetsToLL.
Counting and tabulating only. Probe; one implementation; sandbox numbers. CPU only.

PREDICTIONS (written by the requester before any of this was run, verbatim):
PE-a: TauPlusX (B+C, tag-lite, Z window, any of the three bits) has between 3e5 and 3e6 tag-probe pairs (probability 0.6).
PE-b: in TauPlusX the share of non-Global probes is the same for the two charges within 0.3 % absolute in every (pT bin, |eta| class) that has more than 2e4 probes (0.6).
PE-c: the double ratio DR is within 1 % of 1 in every bin with probe pT >= 30 GeV and |eta| < 2.1 that has more than 2e4 probes in both datasets (0.7).
PE-d: DR deviates from 1 by more than 1 % (and by more than 2 of its errors) in at least one bin with probe pT < 20 GeV or |eta| >= 2.1 (0.5).

Reading choices fixed before the run (mine): PE-a is judged on probe counts for the union of the bits and for each bit
separately (all must be inside); PE-b on tag-lite (tag-tight reported); PE-c/PE-d use tag-lite in both datasets, DR = R(DM)/R(Tau);
PE-d counts only bins with at least 100 probes of each charge in both datasets.
usage: ca_analyse.py <cache dir with full/> <out dir> <figure dir> [subdir name: full]
"""
import os, sys, json
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import numpy as np

cache, out, figdir = sys.argv[1], sys.argv[2], sys.argv[3]
sub = sys.argv[4] if len(sys.argv) > 4 else "full"
PT = np.array([3.5, 8, 13, 20, 25, 30, 35, 40, 50, 70, 200.])
ET = np.array([0, 0.6, 1.2, 1.8, 2.1, 2.4])
SE = np.linspace(-2.4, 2.4, 13)
HLT = ["HLT_IsoMu24_eta2p1", "HLT_IsoMu24", "HLT_IsoMu17_eta2p1_LooseIsoPFTau20"]
nP, nE = len(PT) - 1, len(ET) - 1

def load(names):
    ds = [dict(np.load(os.path.join(cache, sub, n + ".npz"))) for n in names]
    return {k: np.concatenate([d[k] for d in ds]) for k in ds[0]}
D = {"tau": load(["tauB", "tauC"]), "dm": load(["dmB", "dmC"]), "sim": load(["sim"])}
red = {n: json.load(open(os.path.join(cache, sub, n + "_reduce.json"))) for n in ["tauB", "tauC", "dmB", "dmC", "sim"]}

def trig(d, which):
    if which is None or "HLT_IsoMu24" not in d: return np.ones(len(d["m"]), bool)
    if which == "any": return (d[HLT[0]] + d[HLT[1]] + d[HLT[2]]) > 0
    return d[which] > 0

def tag(d, i, tight):
    ok = (d["pt%d" % i] > 25) & (np.abs(d["eta%d" % i]) < 2.1) & (d["dxy%d" % i] > -900) & \
         (np.abs(d["dxy%d" % i]) < 0.045) & (np.abs(d["dz%d" % i]) < 0.2) & (d["iso%d" % i] < 0.12)
    if tight: ok &= d["tight%d" % i] > 0
    return ok

def probes(d, tight, which, mlo=81, mhi=101):
    """probe pt, eta, charge, global-flag; OS pairs in [mlo,mhi); both orders when both are tags."""
    base = d["os"] & (d["m"] >= mlo) & (d["m"] < mhi) & trig(d, which)
    P = []
    for i, j in ((1, 2), (2, 1)):
        sel = base & tag(d, i, tight)
        P.append((d["pt%d" % j][sel], d["eta%d" % j][sel], d["q%d" % j][sel], d["dxy%d" % j][sel] > -900))
    return tuple(np.concatenate([p[k] for p in P]) for k in range(4))

def tabulate(pt, eta, q, glob, eta_edges=ET, use_abs=True, ptmin_mask=None):
    """N[c, ipt, ieta] with c=0 for +, 1 for -; G = same for Global probes."""
    e = np.abs(eta) if use_abs else eta
    ip = np.digitize(pt, PT) - 1; ie = np.digitize(e, eta_edges) - 1
    ok = (ip >= 0) & (ip < nP) & (ie >= 0) & (ie < len(eta_edges) - 1) & (q != 0)
    c = (q < 0).astype(int)
    shp = (2, nP, len(eta_edges) - 1)
    N = np.zeros(shp); G = np.zeros(shp)
    np.add.at(N, (c[ok], ip[ok], ie[ok]), 1)
    np.add.at(G, (c[ok], ip[ok], ie[ok]), glob[ok].astype(float))
    return N, G, int((~ok).sum())

# ---------------- M0a ----------------
res = {"label": "probe; one implementation; sandbox numbers", "M0": {}}
dm = D["dm"]
osm = dm["os"] & (dm["m"] > 60) & (dm["m"] < 120)
n_os = int(osm.sum()); share = float(((dm["dxy1"][osm] > -900) & (dm["dxy2"][osm] > -900)).mean())
res["M0"]["a"] = dict(n_os_pairs=n_os, expected=5840185, count_pass=bool(n_os == 5840185),
                      both_global_share=round(share, 6), expected_share=0.9546, share_pass=bool(round(share, 4) == 0.9546))
# ---------------- M0b ----------------
rng = np.random.default_rng(20261208)
n = 10**6
pt = rng.uniform(3.5, 200, n); eta = rng.uniform(-2.4, 2.4, n); q = rng.choice([-1, 1], n)
eff = np.where(q > 0, 0.9, 0.9)
EB = (5, 1)  # bin with a 2 % relative difference: mu+ efficiency 0.98 of mu-
ip = np.digitize(pt, PT) - 1; ie = np.digitize(np.abs(eta), ET) - 1
eff = np.where((q > 0) & (ip == EB[0]) & (ie == EB[1]), 0.9 * 0.98, 0.9)
keep = rng.uniform(size=n) < eff
Nt, _, _ = tabulate(pt, eta, q, np.ones(n, bool))
Nk, _, _ = tabulate(pt[keep], eta[keep], q[keep], np.ones(keep.sum(), bool))
et = Nk / np.maximum(Nt, 1)
se = np.sqrt(np.maximum(et * (1 - et), 1e-12) / np.maximum(Nt, 1))
diff = et[0] - et[1]; sed = np.sqrt(se[0]**2 + se[1]**2)
expd = np.zeros_like(diff); expd[EB] = 0.9 * (0.98 - 1)
pulls = (diff - expd) / sed
res["M0"]["b"] = dict(bin=EB, built_in_relative_difference=0.02, read_back_eff_diff=float(diff[EB]), expected=float(expd[EB]),
                      se=float(sed[EB]), pull_in_bin=float(pulls[EB]), max_abs_pull_all_bins=float(np.abs(pulls).max()),
                      pass_3se=bool(np.abs(pulls[EB]) < 3 and np.abs(pulls).max() < 4.5))
# ---------------- M1, M2 ----------------
def err_R(a, b):
    with np.errstate(divide="ignore", invalid="ignore"):
        r = a / b
        return r, r * np.sqrt(1 / a + 1 / b)

def table(N, G):
    Np, Nm = N[0], N[1]
    ng = lambda c: 1 - G[c] / np.where(N[c] > 0, N[c], np.nan)
    sp, sm = ng(0), ng(1)
    ep = np.sqrt(sp * (1 - sp) / np.where(N[0] > 0, N[0], np.nan)); em = np.sqrt(sm * (1 - sm) / np.where(N[1] > 0, N[1], np.nan))
    R, eR = err_R(np.where(Np > 0, Np, np.nan), np.where(Nm > 0, Nm, np.nan))
    return dict(Nplus=Np, Nminus=Nm, nong_plus=sp, nong_minus=sm, e_nong_plus=ep, e_nong_minus=em,
                nong_diff=sp - sm, e_nong_diff=np.sqrt(ep**2 + em**2), R=R, eR=eR)

combos = [("tau", True, "any", "tau_tight"), ("tau", False, "any", "tau_lite"), ("dm", False, None, "dm_lite"),
          ("sim", False, "any", "sim_lite"), ("sim", True, "any", "sim_tight")]
T = {}; Tsigned = {}; overflow = {}
for dn, tight, wh, key in combos:
    p = probes(D[dn], tight, wh)
    N, G, ov = tabulate(*p); overflow[key] = ov
    T[key] = table(N, G)
    Ns, Gs, _ = tabulate(*[a[p[0] >= 30] for a in p], eta_edges=SE, use_abs=False)
    Tsigned[key] = Ns[:, 5:, :].sum(axis=1)  # pt >= 30: bins 5.. (30..200)
    T[key]["total_probes"] = int(len(p[0])); T[key]["probes_plus"] = int((p[2] > 0).sum()); T[key]["probes_minus"] = int((p[2] < 0).sum())
res["M1"] = {k: {a: (np.asarray(b).tolist() if not isinstance(b, int) else b) for a, b in v.items()} for k, v in T.items()}
res["M1"]["grid"] = dict(pt_edges=PT.tolist(), abs_eta_edges=ET.tolist(), overflow_pt_ge_200_or_other=overflow)

DR = {}
def ratio(Ra, ea, Rb, eb):
    r = Ra / Rb
    return r, r * np.sqrt((ea / Ra)**2 + (eb / Rb)**2)
DR["dm_over_tau"] = ratio(T["dm_lite"]["R"], T["dm_lite"]["eR"], T["tau_lite"]["R"], T["tau_lite"]["eR"])
DR["dm_over_sim"] = ratio(T["dm_lite"]["R"], T["dm_lite"]["eR"], T["sim_lite"]["R"], T["sim_lite"]["eR"])
DR["tau_over_sim"] = ratio(T["tau_lite"]["R"], T["tau_lite"]["eR"], T["sim_lite"]["R"], T["sim_lite"]["eR"])
res["M2"] = {k: dict(ratio=v[0].tolist(), err=v[1].tolist()) for k, v in DR.items()}
# merged barrel (<1.2) / endcap (>=1.2): classes 0,1 and 2,3,4
def merged(key, cls):
    N = np.array(T[key]["Nplus"]), np.array(T[key]["Nminus"])
    return N[0][:, cls].sum(1), N[1][:, cls].sum(1)
BE = {"barrel": [0, 1], "endcap": [2, 3, 4]}
mer = {}
for reg, cls in BE.items():
    Rm = {}
    for key in ("dm_lite", "tau_lite", "sim_lite"):
        a, b = merged(key, cls); r, e = err_R(np.where(a > 0, a, np.nan), np.where(b > 0, b, np.nan)); Rm[key] = (r, e, a, b)
    mer[reg] = dict(R={k: v[0].tolist() for k, v in Rm.items()}, eR={k: v[1].tolist() for k, v in Rm.items()},
                    Nplus={k: v[2].tolist() for k, v in Rm.items()}, Nminus={k: v[3].tolist() for k, v in Rm.items()})
    for nm, (a, b) in {"dm_over_tau": ("dm_lite", "tau_lite"), "dm_over_sim": ("dm_lite", "sim_lite"), "tau_over_sim": ("tau_lite", "sim_lite")}.items():
        r, e = ratio(Rm[a][0], Rm[a][1], Rm[b][0], Rm[b][1]); mer[reg][nm] = dict(ratio=r.tolist(), err=e.tolist())
res["M2_merged"] = mer
sg = {}
for key in ("dm_lite", "tau_lite", "sim_lite"):
    a, b = Tsigned[key][0], Tsigned[key][1]; r, e = err_R(np.where(a > 0, a, np.nan), np.where(b > 0, b, np.nan))
    sg[key] = dict(Nplus=a.tolist(), Nminus=b.tolist(), R=r.tolist(), eR=e.tolist())
for nm, (a, b) in {"dm_over_tau": ("dm_lite", "tau_lite"), "dm_over_sim": ("dm_lite", "sim_lite"), "tau_over_sim": ("tau_lite", "sim_lite")}.items():
    r, e = ratio(np.array(sg[a]["R"]), np.array(sg[a]["eR"]), np.array(sg[b]["R"]), np.array(sg[b]["eR"]))
    sg[nm] = dict(ratio=r.tolist(), err=e.tolist())
sg["eta_edges"] = SE.tolist()
res["M2_signed_eta_pt_ge_30"] = sg

# ---------------- M3 ----------------
regions = {"Z_81_101": (81, 101), "side_60_76": (60, 76), "side_106_120": (106, 120)}
m3 = {}
for dn, wh, key in (("tau", "any", "tau_lite"), ("dm", None, "dm_lite"), ("sim", "any", "sim_lite")):
    d = D[dn]; m3[key] = {}
    for rn, (lo, hi) in regions.items():
        base = (d["m"] >= lo) & (d["m"] < hi) & trig(d, wh) & (tag(d, 1, False) | tag(d, 2, False))
        o = int((base & d["os"]).sum()); s = int((base & ~d["os"]).sum())
        m3[key][rn] = dict(OS=o, SS=s, ratio=s / o, err=s / o * np.sqrt(1 / s + 1 / o) if s else None)
res["M3"] = m3

# ---------------- M4 ----------------
m4 = dict(reduce=red, per_bit={})
for dn in ("tau", "sim"):
    d = D[dn]
    for wh in HLT + ["any"]:
        ent = {}
        ent["pairs_os_60_120"] = int((d["os"] & trig(d, wh)).sum())
        for tight in (False, True):
            p = probes(d, tight, wh); ent["probes_Zwindow_" + ("tight" if tight else "lite")] = int(len(p[0]))
            ent["events_Zwindow_" + ("tight" if tight else "lite")] = int((d["os"] & (d["m"] >= 81) & (d["m"] < 101) & trig(d, wh) & (tag(d, 1, tight) | tag(d, 2, tight))).sum())
        m4["per_bit"][dn + ":" + wh] = ent
dm4 = {}
for tight in (False,):
    p = probes(D["dm"], tight, None); dm4["probes_Zwindow_lite"] = int(len(p[0]))
dm4["pairs_os_60_120"] = n_os
dm4["events_Zwindow_lite"] = int((D["dm"]["os"] & (D["dm"]["m"] >= 81) & (D["dm"]["m"] < 101) & (tag(D["dm"], 1, False) | tag(D["dm"], 2, False))).sum())
m4["per_bit"]["dm:none"] = dm4
res["M4"] = m4

# ---------------- predictions ----------------
pa = {k: v["probes_Zwindow_lite"] for k, v in m4["per_bit"].items() if k.startswith("tau:")}
PEa = bool(all(3e5 <= v <= 3e6 for v in pa.values()))
Tt = T["tau_lite"]; Tg = T["tau_tight"]
def pe_b(Tx):
    tot = Tx["Nplus"] + Tx["Nminus"]
    big = (Tx["Nplus"] > 2e4) & (Tx["Nminus"] > 2e4)
    m = np.abs(Tx["nong_diff"])[big]
    return dict(n_bins=int(big.sum()), max_abs_diff=float(np.nanmax(m)) if big.any() else None, passes=bool(np.all(m < 0.003)))
PEb = dict(lite=pe_b(Tt), tight=pe_b(Tg))
r, e = DR["dm_over_tau"]
Np_ = lambda k: np.array(T[k]["Nplus"]) + np.array(T[k]["Nminus"])
both = (Np_("dm_lite") > 2e4) & (Np_("tau_lite") > 2e4)
hi = np.zeros((nP, nE), bool); hi[5:, :4] = True
mc = both & hi
PEc = dict(n_bins=int(mc.sum()), max_abs_dev=float(np.nanmax(np.abs(r[mc] - 1))) if mc.any() else None, passes=bool(np.all(np.abs(r[mc] - 1) < 0.01)))
lo = np.zeros((nP, nE), bool); lo[:3, :] = True; lo[:, 4] = True
mn = lambda k, c: np.minimum(np.array(T[k]["Nplus"]), np.array(T[k]["Nminus"]))
ok100 = (mn("dm_lite", 0) >= 100) & (mn("tau_lite", 0) >= 100) & lo
dev = ok100 & (np.abs(r - 1) > 0.01) & (np.abs(r - 1) > 2 * e)
PEd = dict(n_bins_considered=int(ok100.sum()), n_deviating=int(dev.sum()), bins=[[int(i), int(j), float(r[i, j]), float(e[i, j])] for i, j in zip(*np.where(dev))], passes=bool(dev.any()))
res["predictions"] = dict(PEa=dict(counts=pa, passes=PEa), PEb=PEb, PEc=PEc, PEd=PEd)
json.dump(res, open(os.path.join(out, "results.json"), "w"), indent=1, default=lambda o: None if o is None else float(o))
print(json.dumps(res["M0"], indent=1)); print(json.dumps(res["predictions"], indent=1)[:3000])

# ---------------- figure ----------------
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig, ax = plt.subplots(1, 3, figsize=(17, 5))
xc = np.sqrt(PT[:-1] * PT[1:]); cols = plt.cm.viridis(np.linspace(0, 0.9, nE))
for j in range(nE):
    ax[0].errorbar(xc * (1 + 0.025 * (j - 2)), r[:, j], e[:, j], fmt="o", ms=3, color=cols[j], label="|eta| %.1f-%.1f" % (ET[j], ET[j + 1]))
ax[0].axhline(1, color="k", lw=.7); ax[0].set_xscale("log"); ax[0].set_ylim(0.8, 1.2)
ax[0].set_xlabel("probe pT [GeV]"); ax[0].set_ylabel("DR = R(DoubleMuParked) / R(TauPlusX)"); ax[0].legend(fontsize=7); ax[0].set_title("Double ratio of N(mu+)/N(mu-), tag-lite")
for a_, key, ttl in ((ax[1], "dm_lite", "DoubleMuParked"), (ax[2], "tau_lite", "TauPlusX")):
    for reg, cls, ls in (("barrel", [0, 1], "-"), ("endcap", [2, 3, 4], "--")):
        Nn = np.array(T[key]["Nplus"])[:, cls].sum(1), np.array(T[key]["Nminus"])[:, cls].sum(1)
        # global share from the stored tables: recompute from nong shares weighted by N
        for c, mk, col in ((0, "o", "tab:red"), (1, "s", "tab:blue")):
            sh = np.array(T[key]["nong_plus" if c == 0 else "nong_minus"])[:, cls]; w = np.array(T[key]["Nplus" if c == 0 else "Nminus"])[:, cls]
            share = np.nansum(sh * w, 1) / np.maximum(w.sum(1), 1); err = np.sqrt(share * (1 - share) / np.maximum(w.sum(1), 1))
            a_.errorbar(xc * (1 + 0.02 * (1 if c else -1)), share, err, fmt=mk, ls=ls, ms=3, color=col, label="mu%s %s" % ("-" if c else "+", reg))
    a_.set_xscale("log"); a_.set_yscale("log"); a_.set_xlabel("probe pT [GeV]"); a_.set_ylabel("share of probes that are NOT Global")
    a_.set_title(ttl + " (tag-lite)"); a_.legend(fontsize=7)
fig.tight_layout(); fig.savefig(os.path.join(figdir, "charge_ratios.png"), dpi=130)
