# -*- coding: utf-8 -*-
"""Run of the charge statistic in two pT classes on the full simulation (probe, CPU; data: counts only).
Writes cc.json and the figure.  See NOTE.md.
"""
import glob, json, os, sys, time
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1"); os.environ.setdefault("OMP_NUM_THREADS", "6")
import numpy as np
from scipy.special import ndtr
from scipy.optimize import brentq

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
sys.path.insert(0, HERE); sys.path.insert(0, GT)
sys.stdout.reconfigure(encoding="utf-8")
import gt_common as G
import gt_pass as GP
import charge_classes as CC

Z5 = (4, 8, 9, 13, 14)
CELLMAP = {c: i for i, c in enumerate(Z5)}
NB = 100
H = 5e-4
T0 = time.time()
ZLINE, PCOMP = CC.z_line()


def data_counts(P):
    """Charge-blind counts only: opposite-sign pairs, window, rule G, per (cell, class). Nothing else is computed."""
    n = np.zeros((5, 2)); nwin = np.zeros(5)
    for p in sorted(glob.glob("D:/otus_program_data/probe_cache/z_wing_2026-12-09/pairs_dm?.npz")):
        with np.load(p) as d:
            os_ = np.asarray(d["os"]).astype(bool)
            m = np.asarray(d["m"], dtype=np.float64)
            k = os_ & (m >= CC.WINDOW[0]) & (m < CC.WINDOW[1]) & G.has_ip(d["dxy1"].astype(float), d["dxy2"].astype(float), d["dxyErr1"].astype(float), d["dxyErr2"].astype(float))
            pt1, pt2, e1, e2 = (np.asarray(d[x], dtype=np.float64)[k] for x in ("pt1", "pt2", "eta1", "eta2"))
        c = G.cell_of(pt1, e1, pt2, e2)
        hi = np.minimum(pt1, pt2) >= P
        for i, cc in enumerate(Z5):
            s = c == cc
            n[i, 0] += (s & hi).sum(); n[i, 1] += (s & ~hi).sum(); nwin[i] += s.sum()
    return n, nwin


# ---------------------------------------------------------------- simulation
print("loading simulation pairs ...", flush=True)
S, n_all, n_keep = GP.sim_pairs()
ok = S["ok_p"] & S["ok_n"]
S = {k: v[ok] for k, v in S.items()}
NP = S["m"].size
print("pairs with both muons under rule G, generated mass 60-120: %d (all pairs before %d)  %.0fs" % (NP, n_keep, time.time() - T0), flush=True)
BLOCK = np.arange(NP) % NB
rng_ev = np.arange(NP)
HALF = (rng_ev % 2 == 1)


def make_world(d=0.0, eta_max=None, p=1.0, eff=None):
    """Reconstructed pT, mass and weight of every pair in the world."""
    dm_p = np.where(np.abs(S["geta_p"]) < eta_max, d, 0.0) if eta_max is not None else d
    dm_n = np.where(np.abs(S["geta_n"]) < eta_max, d, 0.0) if eta_max is not None else d
    ptp = CC.inject(S["gpt_p"], 1, S["pt_p"], dm_p, p)
    ptn = CC.inject(S["gpt_n"], -1, S["pt_n"], dm_n, p)
    m = G.mass(ptp, S["eta_p"], S["phi_p"], ptn, S["eta_n"], S["phi_n"])
    w = np.ones(NP) if eff is None else eff(ptp, 1) * eff(ptn, -1)
    return {"ptp": ptp, "ptn": ptn, "m": m, "w": w}


def sums(W, P, nblock=1, block=None, sel=None):
    c = G.cell_of(W["ptp"], S["eta_p"], W["ptn"], S["eta_n"])
    ci = np.full(c.shape, -1)
    for cc, i in CELLMAP.items():
        ci[c == cc] = i
    inw = (W["m"] >= CC.WINDOW[0]) & (W["m"] < CC.WINDOW[1])
    if sel is not None:
        inw &= sel
    ci = np.where(inw, ci, -1)
    u = 1.0 / W["ptp"] - 1.0 / W["ptn"]
    cs = CC.charge_sums(u, ci, CC.pair_class(W["ptp"], W["ptn"], P), W["w"], 5, nblock, block)
    ms = CC.mass_sums(W["m"], ci, W["ptp"] > W["ptn"], W["w"], 5, nblock, block)
    return cs, ms


def reads(W, P, sel=None):
    cs, ms = sums(W, P, sel=sel)
    return CC.readings(cs[:, :, 0, :], ms[:, :, 0, :]), cs[:, :, 0, :], ms[:, :, 0, :]


# ---------------------------------------------------------------- known answer KC1
W0 = make_world()
Wp = make_world(1e-3); Wm = make_world(-1e-3)
u0 = 1 / W0["ptp"] - 1 / W0["ptn"]
res_kc1 = []
for dd, Wx in ((1e-3, Wp), (-1e-3, Wm)):
    ux = 1 / Wx["ptp"] - 1 / Wx["ptn"]
    res_kc1.append(float(np.max(np.abs((ux - u0) / (2 * dd / 45.0) - 1.0))))
KC1 = {"max_relative_deviation": max(res_kc1), "line": 1e-9, "pass": bool(max(res_kc1) < 1e-9)}
print("KC1 max |(u'-u)/(2d/45) - 1| = %.2e  -> %s" % (KC1["max_relative_deviation"], KC1["pass"]), flush=True)

# ---------------------------------------------------------------- response, errors at data size, jackknife correlations
CTX = {}
for P in (30.0, 25.0):
    R0, cs0, ms0 = reads(W0, P)
    Rp, _, _ = reads(make_world(H), P)
    Rm, _, _ = reads(make_world(-H), P)
    resp = (Rp - Rm) / (2 * H)                       # (5,3): d S / d d
    nd, nwin = data_counts(P)                        # charge-blind data counts
    _, varu, nsim = CC.mean_var(cs0)                 # (5,2)
    _, varm, ng = CC.mean_var(ms0)                   # (5,2)
    nsim_win = ng.sum(axis=1)
    # variance of S at data size
    vS = np.zeros((5, 3))
    vS[:, 0] = varu[:, 0] / nd[:, 0]
    vS[:, 1] = varu[:, 1] / nd[:, 1]
    fg = ng / nsim_win[:, None]
    vS[:, 2] = varm[:, 0] / (nwin * fg[:, 0]) + varm[:, 1] / (nwin * fg[:, 1])
    vd = vS / resp ** 2
    # jackknife of the baseline statistics over NB blocks, correlation matrix per cell
    csb, msb = sums(W0, P, NB, BLOCK)
    tot_c, tot_m = csb.sum(axis=2), msb.sum(axis=2)
    Sjk = np.zeros((5, NB, 3))
    for b in range(NB):
        Sjk[:, b, :] = CC.readings(tot_c - csb[:, :, b, :], tot_m - msb[:, :, b, :])
    dev = Sjk - Sjk.mean(axis=1, keepdims=True)
    covjk = (NB - 1) / NB * np.einsum("cbi,cbj->cij", dev, dev)       # sim-size covariance of (A,B,C), S units
    sd_jk = np.sqrt(np.einsum("cii->ci", covjk))
    corr = covjk / (sd_jk[:, :, None] * sd_jk[:, None, :])
    sim_vS = np.stack([varu[:, 0] / nsim[:, 0], varu[:, 1] / nsim[:, 1], varm[:, 0] / ng[:, 0] + varm[:, 1] / ng[:, 1]], axis=1)
    jk_ratio = sd_jk ** 2 / sim_vS
    sd_d = np.sqrt(vd)
    cov_cell = corr * sd_d[:, :, None] * sd_d[:, None, :]             # data size, d units
    # combination weights (inverse variance, per reading)
    _, vcomb, wts = CC.combine(np.zeros((3, 5)), vd.T)               # wts (3,5)
    cov_comb = np.zeros((3, 3))
    for i in range(3):
        for j in range(3):
            cov_comb[i, j] = CC.combine_cov(wts[i], wts[j], cov_cell[:, i, j])
    CTX[P] = dict(R0=R0, resp=resp, nd=nd, nwin=nwin, vd=vd, cov_cell=cov_cell, cov_comb=cov_comb, wts=wts, corr=corr,
                  jk_ratio=jk_ratio, nsim=nsim, ng=ng, varu=varu, varm=varm, R0cs=cs0, R0ms=ms0, vS=vS)
    print("P=%g: response A per cell %s  (2/45=%.5f)" % (P, np.array2string(resp[:, 0], precision=5), 2 / 45), flush=True)

# ---------------------------------------------------------------- efficiency worlds
def delta_for(ratio):
    return brentq(lambda dl: ndtr(-dl) / ndtr(dl) - ratio, 1e-6, 5.0)
D2, D20 = delta_for(0.98), delta_for(0.80)


def eff_thr(delta):
    return lambda pt, q: ndtr((pt - 8.0 - q * delta) / 1.0)


def eff_slow(pt, q):
    return np.where(pt >= 8.0, np.minimum(1.0, 0.80 + 0.20 * (pt - 8.0) / 22.0) * (1.0 + q * 0.005 * np.maximum(0.0, (30.0 - pt) / 22.0)), 0.0)


def eff_geo(pt, q):
    return 1.0 + (0.01 * 20.0 / pt if q > 0 else 0.0)


WORLDS = [
    ("W1 d=+1e-3", dict(d=1e-3), 1e-3), ("W1 d=-1e-3", dict(d=-1e-3), -1e-3), ("W1 d=+5e-4", dict(d=5e-4), 5e-4),
    ("W1 d=+1e-3 |eta|<1.2", dict(d=1e-3, eta_max=1.2), None),
    ("W2a 2% sharp", dict(eff=eff_thr(D2)), 0.0), ("W2a 20% sharp", dict(eff=eff_thr(D20)), 0.0),
    ("W2b slow turn-on", dict(eff=eff_slow), 0.0),
    ("W3 p=1.5", dict(d=1e-3, p=1.5), 1e-3), ("W3 p=0.5", dict(d=1e-3, p=0.5), 1e-3),
    ("W4 1/pT eff 1%", dict(eff=eff_geo), 0.0),
]


def evaluate(Wobs, P, sel_obs=None, sel_mod=None, sim_size=False, Wmod=None, ctx=None):
    c = CTX[P]
    Robs, cs_o, ms_o = reads(Wobs, P, sel=sel_obs)
    R0 = c["R0"] if Wmod is None else reads(Wmod, P, sel=sel_mod)[0]
    dh = CC.fold(Robs, R0, c["resp"])                 # (5,3)
    if sim_size:                                      # errors at SIMULATION size of the two samples
        _, vu_o, n_o = CC.mean_var(cs_o); _, vm_o, g_o = CC.mean_var(ms_o)
        _, vu_m, n_m = CC.mean_var(ctx["cs"]); _, vm_m, g_m = CC.mean_var(ctx["ms"])
        vS = np.stack([vu_o[:, 0] / n_o[:, 0] + vu_m[:, 0] / n_m[:, 0], vu_o[:, 1] / n_o[:, 1] + vu_m[:, 1] / n_m[:, 1],
                       vm_o[:, 0] / g_o[:, 0] + vm_o[:, 1] / g_o[:, 1] + vm_m[:, 0] / g_m[:, 0] + vm_m[:, 1] / g_m[:, 1]], axis=1)
        vd = vS / c["resp"] ** 2
        wts = CC.combine(np.zeros((3, 5)), vd.T)[2]
        dc = (wts * dh.T).sum(axis=1); ec = np.sqrt(1.0 / (1.0 / vd).sum(axis=0))
        return dict(d_cell=dh, err_cell=np.sqrt(vd), d_comb=dc, err_comb=ec)
    vd = c["vd"]
    wts = c["wts"]
    dc = (wts * dh.T).sum(axis=1)
    cov = c["cov_comb"]
    ec = np.sqrt(np.diag(cov))
    ln_c = CC.lines(cov[0, 0], cov[1, 1], cov[2, 2], cov[0, 2], cov[1, 2], ZLINE, cov[0, 1])
    ln_cell = []
    for i in range(5):
        cc = c["cov_cell"][i]
        ln_cell.append(CC.lines(cc[0, 0], cc[1, 1], cc[2, 2], cc[0, 2], cc[1, 2], ZLINE, cc[0, 1]))
    return dict(d_cell=dh, err_cell=np.sqrt(vd), d_comb=dc, err_comb=ec, cov_comb=cov, line_comb=ln_c, line_cell=ln_cell,
                verdict_comb=CC.verdict(dc[0], dc[1], dc[2], cov, ZLINE),
                verdict_cell=[CC.verdict(dh[i, 0], dh[i, 1], dh[i, 2], c["cov_cell"][i], ZLINE) for i in range(5)])


OUT = {}
for P in (30.0, 25.0):
    for name, kw, inj in WORLDS:
        W = make_world(**kw)
        OUT[(name, P)] = evaluate(W, P)
    # W0 as written: the identical sample on both sides
    OUT[("W0", P)] = evaluate(W0, P)
    print("P=%g worlds done %.0fs" % (P, time.time() - T0), flush=True)

# KC2b: halves (model = even pairs, pseudo-data = odd pairs), errors at simulation (half) size
KC2b = {}
for P in (30.0, 25.0):
    cs_m, ms_m = sums(W0, P, sel=~HALF)
    R_m = CC.readings(cs_m[:, :, 0, :], ms_m[:, :, 0, :])
    Wmod = W0
    ctx = {"cs": cs_m[:, :, 0, :], "ms": ms_m[:, :, 0, :]}
    res = evaluate(W0, P, sel_obs=HALF, sel_mod=~HALF, sim_size=True, Wmod=Wmod, ctx=ctx)
    z_cell = res["d_cell"] / res["err_cell"]; z_comb = res["d_comb"] / res["err_comb"]
    KC2b[P] = dict(z_cell=z_cell.tolist(), z_comb=z_comb.tolist(), max_abs_z=float(max(np.abs(z_cell).max(), np.abs(z_comb).max())), pass_=bool(max(np.abs(z_cell).max(), np.abs(z_comb).max()) < 3.0))
# KC2 as written (same events on both sides): identically zero
KC2 = {"max_abs_d_cell_and_comb": float(max(np.abs(OUT[("W0", 30.0)]["d_cell"]).max(), np.abs(OUT[("W0", 30.0)]["d_comb"]).max())), "note": "same events on both sides: zero by construction; the half-split KC2b is the real test"}
KC2["pass"] = bool(KC2["max_abs_d_cell_and_comb"] == 0.0)
print("KC2 (identity) %s ; KC2b half split max|z| P30 %.2f P25 %.2f -> %s" % (KC2["pass"], KC2b[30.0]["max_abs_z"], KC2b[25.0]["max_abs_z"], KC2b[30.0]["pass_"] and KC2b[25.0]["pass_"]), flush=True)

# KC3
KC3 = {}
for name, inj in (("W1 d=+1e-3", 1e-3), ("W1 d=-1e-3", -1e-3), ("W1 d=+5e-4", 5e-4)):
    dc = OUT[(name, 30.0)]["d_comb"]
    rel = (dc / inj - 1.0)
    KC3[name] = {"folded_ABC": dc.tolist(), "relative_deviation": rel.tolist(), "pass": bool(np.all(np.abs(rel) <= 0.05))}
KC3["pass"] = all(v["pass"] for k, v in KC3.items() if isinstance(v, dict))
print("KC3", {k: (v["pass"], np.round(v["relative_deviation"], 4).tolist()) for k, v in KC3.items() if isinstance(v, dict)}, flush=True)

# ---------------------------------------------------------------- predictions
c30, c25 = CTX[30.0], CTX[25.0]
PC = {}
r = c30["resp"]
relA = np.abs(r[:, 0] / (2 / 45) - 1); relB = np.abs(r[:, 1] / (2 / 45) - 1)
PC["PC1"] = {"prob": 0.7, "rel_dev_A_per_cell": relA.tolist(), "rel_dev_B_per_cell": relB.tolist(), "hit": bool(relA.max() < 0.03 and relB.max() < 0.10)}
eA, eB, eC = np.sqrt(np.diag(c30["cov_comb"]))
PC["PC2"] = {"prob": 0.6, "err_A": float(eA), "err_B": float(eB), "err_C": float(eC), "B_over_A": float(eB / eA),
             "hit": bool(0.5e-4 <= eA <= 3e-4 and 0.5e-4 <= eC <= 3e-4 and eB > 3 * eA)}
w2 = OUT[("W2a 2% sharp", 30.0)]
vdB = c30["vd"][:, 1]
sel_ec = np.array([c in (13, 14) for c in Z5])
dB_ec, vB_ec, _ = CC.combine(w2["d_cell"][:, 1], vdB, sel_ec)
zB = float(dB_ec / np.sqrt(vB_ec))
zA, zC = float(w2["d_comb"][0] / w2["err_comb"][0]), float(w2["d_comb"][2] / w2["err_comb"][2])
PC["PC3"] = {"prob": 0.6, "B_endcap_13_14": float(dB_ec), "B_endcap_err": float(np.sqrt(vB_ec)), "B_in_errors": zB, "A_in_errors": zA, "C_in_errors": zC,
             "hit": bool(1 <= abs(zB) <= 5 and abs(zA) < 0.5 and abs(zC) < 0.5)}
w3 = OUT[("W3 p=1.5", 30.0)]
A3, C3 = w3["d_comb"][0], w3["d_comb"][2]
PC["PC4"] = {"prob": 0.6, "A": float(A3), "C": float(C3), "A_over_d0": float(A3 / 1e-3), "C_over_d0": float(C3 / 1e-3), "abs_A_minus_C": float(abs(A3 - C3)), "line_AC": w3["line_comb"]["AC"],
             "hit": bool(abs(A3 / 1e-3 - 1) <= 0.25 and abs(C3 / 1e-3 - 1) <= 0.25 and abs(A3 - C3) < w3["line_comb"]["AC"])}
respchg = np.abs(c25["resp"][:, 0] / c30["resp"][:, 0] - 1)
eA25 = np.sqrt(c25["cov_comb"][0, 0])
A30, A25 = OUT[("W1 d=+1e-3", 30.0)]["d_comb"][0], OUT[("W1 d=+1e-3", 25.0)]["d_comb"][0]
PC["PC5"] = {"prob": 0.6, "response_A_change_per_cell": respchg.tolist(), "err_A_P25": float(eA25), "err_A_P30": float(eA), "err_A_change": float(eA25 / eA - 1),
             "folded_A_P30": float(A30), "folded_A_P25": float(A25), "folded_A_agreement_in_d": float(abs(A25 - A30) / 1e-3),
             "hit": bool(respchg.max() < 0.02 and abs(eA25 / eA - 1) < 0.10 and abs(A25 - A30) / 1e-3 < 0.03)}
A4 = OUT[("W4 1/pT eff 1%", 30.0)]["d_comb"][0]
PC["PC6"] = {"prob": 0.5, "A_folded_W4": float(A4), "hit": bool(2e-4 <= abs(A4) <= 8e-4)}
for k, v in PC.items():
    print(k, "HIT" if v["hit"] else "MISS", {a: b for a, b in v.items() if a not in ("hit", "prob")}, flush=True)

# ---------------------------------------------------------------- write json
def tolist(o):
    if isinstance(o, np.ndarray): return o.tolist()
    if isinstance(o, dict): return {k: tolist(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)): return [tolist(v) for v in o]
    if isinstance(o, (np.floating, np.integer)): return o.item()
    return o

J = {"label": "probe; full simulation as model and pseudo-data; nothing from data but charge-blind counts", "z_line": ZLINE, "p_per_comparison": PCOMP,
     "cells": list(Z5), "n_pairs_sim_ruleG": NP, "delta_threshold_2pct": D2, "delta_threshold_20pct": D20,
     "KC1": KC1, "KC2": KC2, "KC2b": {str(k): v for k, v in KC2b.items()}, "KC3": KC3, "predictions": PC,
     "context": {str(P): {k: tolist(v) for k, v in CTX[P].items() if k in ("resp", "nd", "nwin", "vd", "cov_cell", "cov_comb", "wts", "corr", "jk_ratio", "nsim", "ng")} for P in CTX},
     "worlds": {"%s|P=%g" % k: tolist(v) for k, v in OUT.items()}, "wall_s": time.time() - T0}
json.dump(J, open(os.path.join(HERE, "cc.json"), "w", encoding="utf-8"), indent=1)

# ---------------------------------------------------------------- figure
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
names = ["W0"] + [w[0] for w in WORLDS]
fig, axs = plt.subplots(2, 1, figsize=(15, 9), sharex=True)
for ax, P in zip(axs, (30.0, 25.0)):
    for i, nm in enumerate(names):
        o = OUT[(nm, P)]
        d = o["d_comb"] * 1e4; e = o["err_comb"] * 1e4
        for k, (lab, col, off) in enumerate((("A (high class)", "C0", -0.25), ("B (low class)", "C1", 0.0), ("C (mass ordering)", "C2", 0.25))):
            ax.errorbar(i + off, d[k], yerr=e[k], fmt="o", color=col, capsize=3, label=lab if i == 0 else None)
        ax.add_patch(plt.Rectangle((i - 0.05 - 0.0, d[0] - o["line_comb"]["AB"] * 1e4), 0.1, 2 * o["line_comb"]["AB"] * 1e4, color="C1", alpha=0.15))
        ax.add_patch(plt.Rectangle((i + 0.25 - 0.1, d[0] - o["line_comb"]["AC"] * 1e4), 0.2, 2 * o["line_comb"]["AC"] * 1e4, color="C2", alpha=0.15))
        inj = {w[0]: w[2] for w in WORLDS}.get(nm, 0.0 if nm == "W0" else None)
        if inj is not None:
            ax.plot([i - 0.4, i + 0.4], [inj * 1e4] * 2, "r-", lw=1, label="injected d" if i == 0 else None)
    ax.axhline(0, color="k", lw=0.5)
    ax.set_ylabel("folded d  (x 1e-4)"); ax.set_title("P = %g GeV; error bars: data-size statistical error; shaded: line(A,B) at B and line(A,C) at C, centred on A (99.7%% together, z=%.2f)" % (P, ZLINE), fontsize=9)
    ax.legend(fontsize=8, ncol=4, loc="upper left")
axs[1].set_xticks(range(len(names))); axs[1].set_xticklabels(names, rotation=30, ha="right", fontsize=8)
plt.tight_layout()
plt.savefig(os.path.join(PROBES, "..", "figures", "2026-12-09_charge_two_classes", "charge_two_classes.png"), dpi=130)
print("done %.0fs" % (time.time() - T0), flush=True)
