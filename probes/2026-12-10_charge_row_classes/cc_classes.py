# -*- coding: utf-8 -*-
"""Linear-response arithmetic for the charge rows: which class definition makes a fake charge efficiency visible.

Label: probe; linear-response arithmetic on model pairs, not solves; one implementation, no review.  CPU only.
No data file is opened.  The only data-derived input is what QB.ChargeBlock loads from qc_data_z.npz
(charge-blind counts and mean q^2).  Everything computed here is on MODEL pairs at world Q3's truth (zero fields).

Known answers (written before the run)
- KA1  A0-block reproduces the full closed-world solves (file `qe_alarm.json`, key shapes->measured): slope a = 0.0315: fake common d 4.392e-4, chi2 at the centre 43.7; step (40 GeV) a = 0.018: 7.313e-4, 8.3. Pass if both fakes agree within 25 % and both chi2 are between 0.8 and 1.5 times the solve's (the solve has more freedom than one parameter, so the arithmetic may sit above). The endcap shape (a = 0.0315: 1.928e-4, 29.9) is reported but not judged: the solve can absorb part of an eta-dependent fake, the one-parameter fit cannot.
- KA2  for A0, J_r from your finite difference agrees with the block's own jacobian (`stats_and_jac`, summed over the O unknowns) within 1e-3 relative for every kept row.
- KA3  A0-model: the model-based sigma_r is within 15 % of the block's sigma_r for rows holding at least 90 % of the total weight.
Predictions (written before the run; probabilities)
- PC1 (0.7) KA1 passes.
- PC2 (0.6) A1 raises the 40 GeV step's ratio chi2_per_a2 / fake_d_per_a^2 by at least a factor 3 over A0-model.
- PC3 (0.5) A2 raises it by at least a factor 10 over A0-model.
- PC4 (0.5) A3 raises the step's ratio by at least a factor 3 and the slope's by at least a factor 2.
- PC5 (0.6) with the existing classes the steps at 35 and 45 GeV also have a ratio below the slope's.
- PC6 (0.7) no alternative has sigma_d more than 20 % larger than A0-model's.

Follow-up (same rules), classes A5 = softer-muon pT below/above 30 GeV x FOUR classes of the reconstructed pair pT (edges at its
weighted quartiles, 8 classes) and A6 = pair pT only (four classes, same quartile edges). Predictions written by the coordinator before the rerun:
- PC7 (0.6) with A5 the fake common d at detection 0.9 is below 7e-4 for both the 40 GeV and the 45 GeV step.
- PC8 (0.6) sigma_d of A5 is within 10 % of A3's.
- PC9 (0.5) A6 is at least as good as A3 for both the 40 and the 45 GeV step (fake at detection 0.9 not larger than A3's).

Conventions fixed while writing (before the run), not in the task text:
- Quantiles / tertiles / medians: weights w*s (pair weight x soft mass window) at the truth, pairs of the groups kept by A0.
- "Existing classes" in PC5 is judged with A0-model (A0-block also printed).
- Pair pT and phi* use the chain's reconstructed cos(dphi) and eta (the direction term of the chain's mass is not included).
- The efficiency factor is applied to the weights only; class membership is held.
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
QCD = os.path.join(PROBES, "2026-12-09_charge_rows_in_the_chain")
sys.path.insert(0, QCD)
import torch  # noqa: E402

assert not torch.cuda.is_available(), "CUDA must be hidden"
import qc_block as QB  # noqa: E402
from scipy import stats as sps, optimize as spo  # noqa: E402

M, VW, ND, G, T64, NG, NU = QB.M, QB.VW, QB.ND, QB.VW.G, QB.T64, QB.NG, QB.NU
SIG = torch.sigmoid
T0 = time.time()
LOGF = open(os.path.join(HERE, "cc_classes.log"), "w", encoding="utf-8")


def log(s):
    print(s, flush=True)
    LOGF.write(s + "\n")
    LOGF.flush()


DELTA = 1e-5
A_FD = 1e-3
TAU = 0.5
SHAPES = ["slope", "step40", "endcap", "step35", "step45"]


def fshape(name, pt, aeta):
    if name == "slope":
        return 20.0 / pt
    if name.startswith("step"):
        return (pt < float(name[4:])).astype(np.float64)
    return (20.0 / pt) * (aeta >= 1.2)


def sg(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -700, 700)))


# ----------------------------------------------------------------------------------------------------- build
maps = M.load_map()
chz = M.build_chain("Z", maps)
kin = VW.DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(VW.GT, "gt_pass_map.npz")), kin["ptp"], kin["ep"], kin["ptn"], kin["en"]))
chz.mode = M.MAIN
chz.set_split(True)
chz.point(None)
cb = QB.ChargeBlock(chz, os.path.join(QCD, "qc_data_z.npz"), tau_p=0.5)
N = chz.n
log("chain %d pairs, block rows %d, min_n floor 400 (ChargeBlock default min_n=400.0: data sum s*c >= 400 and model effective number >= 400)  (%.0f s)" % (N, cb.nrow, time.time() - T0))

zero = torch.zeros(NU, dtype=torch.float64)
pts = {"x0": zero, "xp": zero.clone(), "xm": zero.clone()}
pts["xp"][NG:2 * NG] = DELTA
pts["xm"][NG:2 * NG] = -DELTA
v_o = torch.zeros(NU, dtype=torch.float64)
v_o[NG:2 * NG] = 1.0

P = {k: {n_: np.empty(N) for n_ in ("pt0", "pt1", "s", "q")} for k in pts}
w_all = chz.w.numpy().copy()
g_all = cb.g64.numpy().astype(np.int64)
cdphi = chz.cdphi.numpy().copy()
aeta0 = np.abs(np.arcsinh(chz.sh_p.numpy()))
eta1 = np.arcsinh(chz.sh_n.numpy())
eta0 = np.arcsinh(chz.sh_p.numpy())
with torch.no_grad():
    for sl in cb.chunks():
        for k, x in pts.items():
            vals = cb.vals(x, sl)
            pt, _ = cb.muons(vals, sl)
            w, s, chi, clo, q = cb.terms(vals, sl)
            assert np.allclose(w.numpy(), w_all[sl])
            P[k]["pt0"][sl] = pt[0].numpy()
            P[k]["pt1"][sl] = pt[1].numpy()
            P[k]["s"][sl] = s.numpy()
            P[k]["q"][sl] = q.numpy()
log("per-pair arrays at x0, x0+/-delta done (%.0f s)" % (time.time() - T0))

# block's own numbers
used = cb.used
sd_block = (1.0 / torch.sqrt(cb.w_r)).numpy()
St = {}
for k in ("xp", "xm"):
    St[k] = cb.stats(pts[k])["R_all"].numpy().copy()
J_block_fd = (St["xp"] - St["xm"]) / (2 * DELTA)
cb.eff_amp = A_FD
cb.truth_x = zero
R_eff_block = cb.stats("truth")["R_all"].numpy().copy()
cb.eff_amp = 0.0
R0_block = cb.stats(zero)["R_all"].numpy().copy()
cb.truth_x = None
log("block fd and eff_amp rows done (%.0f s)" % (time.time() - T0))
t1 = time.time()
_, Jauto, _, _ = cb.stats_and_jac(zero)
J_block_auto = (Jauto @ v_o).numpy()
del Jauto
log("block autograd jacobian done (%.0f s)" % (time.time() - t1))

G0 = np.unique(used // 2)
gmask = np.isin(g_all, G0)
ntot_data = float(np.sum(cb.S1d[used] ** 2 / cb.S2d[used]))
log("groups kept by A0: %d; total effective data count of kept rows %.4g" % (G0.size, ntot_data))


def wquant(x, w, qs):
    o = np.argsort(x)
    c = np.cumsum(w[o])
    c /= c[-1]
    return [float(x[o][np.searchsorted(c, q_)]) for q_ in qs]


ws0 = w_all * P["x0"]["s"]
soft0 = np.minimum(P["x0"]["pt0"], P["x0"]["pt1"])
sel = gmask
EDGES = {}
above30 = sel & (soft0 > 30.0)
EDGES["A1"] = [30.0] + wquant(soft0[above30], ws0[above30], [1 / 3, 2 / 3])
EDGES["A2"] = wquant(P["x0"]["pt0"][sel], ws0[sel], [0.25, 0.5, 0.75])


def ppair(pt0, pt1):
    return np.sqrt(np.maximum(pt0 ** 2 + pt1 ** 2 + 2 * pt0 * pt1 * cdphi, 0.0))


pp0 = ppair(P["x0"]["pt0"], P["x0"]["pt1"])
EDGES["A3"] = wquant(pp0[sel], ws0[sel], [0.5])
EDGES["A5"] = EDGES["A6"] = wquant(pp0[sel], ws0[sel], [0.25, 0.5, 0.75])
dphi = np.arccos(np.clip(cdphi, -1, 1))
cts = np.tanh(0.5 * (eta1 - eta0))
phistar = np.tan((np.pi - np.abs(dphi)) / 2) * np.sqrt(1 - cts ** 2)
EDGES["A4"] = wquant(phistar[sel], ws0[sel], [0.5])
log("edges: " + json.dumps(EDGES))


def memb(defn, pt0, pt1):
    """list of K membership arrays at a point (class 0 = the 'above' class for A0, as the block)."""
    soft = np.minimum(pt0, pt1)
    if defn in ("A0",):
        c = sg((soft - 30.0) / TAU)
        return [c, 1 - c]
    if defn == "A1":
        cum = [sg((soft - e) / TAU) for e in EDGES["A1"]]
        return [1 - cum[0], cum[0] - cum[1], cum[1] - cum[2], cum[2]]
    if defn == "A2":
        cum = [sg((pt0 - e) / TAU) for e in EDGES["A2"]]
        return [1 - cum[0], cum[0] - cum[1], cum[1] - cum[2], cum[2]]
    if defn == "A6":
        cum = [sg((ppair(pt0, pt1) - e) / TAU) for e in EDGES["A6"]]
        return [1 - cum[0], cum[0] - cum[1], cum[1] - cum[2], cum[2]]
    c = sg((soft - 30.0) / TAU)
    if defn == "A5":
        cum = [sg((ppair(pt0, pt1) - e) / TAU) for e in EDGES["A5"]]
        pc = [1 - cum[0], cum[0] - cum[1], cum[1] - cum[2], cum[2]]
        return [c * p_ for p_ in pc] + [(1 - c) * p_ for p_ in pc]
    if defn == "A3":
        cp = sg((ppair(pt0, pt1) - EDGES["A3"][0]) / TAU)
    else:
        cp = (phistar > EDGES["A4"][0]).astype(np.float64)
    return [c * (1 - cp), c * cp, (1 - c) * (1 - cp), (1 - c) * cp]


def bc(v, K):
    return np.bincount(g_all, weights=v, minlength=64)


_MC = {}


def row_sums(defn, pt, wt, sarr, q, gm=None, key=None):
    """-> arrays (K, 64): S0 = sum w s c, S1 = sum w s c q, S2q = sum w s c q^2, S2w = sum (w s c)^2"""
    if key is not None and key in _MC:
        cs = _MC[key]
    else:
        cs = memb(defn, pt["pt0"], pt["pt1"])
        if key is not None:
            _MC[key] = cs
    out = []
    for c in cs:
        ws = wt * sarr * c
        out.append([bc(ws, 0), bc(ws * q, 0), bc(ws * q * q, 0), bc(ws * ws, 0)])
    return np.array(out)  # (K, 4, 64)


def analyse(defn):
    K = {"A0": 2, "A5": 8}.get(defn, 4)
    pt0 = {k: P[k] for k in P}
    log("analyse %s start (%.0f s)" % (defn, time.time() - T0))
    _MC.clear()
    S0r = row_sums(defn, P["x0"], w_all, P["x0"]["s"], P["x0"]["q"], key="x0")
    Sp = row_sums(defn, P["xp"], w_all, P["xp"]["s"], P["xp"]["q"])
    Sm = row_sums(defn, P["xm"], w_all, P["xm"]["s"], P["xm"]["q"])
    mean = lambda S: S[:, 1] / np.maximum(S[:, 0], 1e-300)
    R0, Rp, Rm = mean(S0r), mean(Sp), mean(Sm)
    Jr = (Rp - Rm) / (2 * DELTA)  # (K, 64)
    shifts = {}
    for nm in SHAPES:
        f = fshape(nm, P["x0"]["pt0"], aeta0)
        Se = row_sums(defn, P["x0"], w_all * (1 + A_FD * f), P["x0"]["s"], P["x0"]["q"], key="x0")
        shifts[nm] = (mean(Se) - R0) / A_FD
    W = S0r[:, 0]
    var = S0r[:, 2] / np.maximum(W, 1e-300) - R0 ** 2
    neff_m = W ** 2 / np.maximum(S0r[:, 3], 1e-300)
    cs0 = _MC["x0"]
    mpp = np.array([bc(w_all * P["x0"]["s"] * c * pp0, 0) for c in cs0])
    Wg0 = float(np.sum(W[:, G0]))
    ndata = ntot_data * W / Wg0
    sig2 = var * (1.0 / np.maximum(ndata, 1e-300) + 1.0 / np.maximum(neff_m, 1e-300))
    keep = np.zeros((K, 64), bool)
    keep[:, G0] = True
    keep &= (ndata >= 400) & (neff_m >= 400) & np.isfinite(sig2) & (sig2 > 0)
    return {"K": K, "R0": R0, "J": Jr, "shift": shifts, "sig2": sig2, "keep": keep, "W": W, "mpp": mpp, "var": var, "neff_m": neff_m, "ndata": ndata}


def fit(J, shift, sig):
    iv = 1.0 / sig ** 2
    sJJ, sJS, sSS = np.sum(J * J * iv), np.sum(J * shift * iv), np.sum(shift * shift * iv)
    fpa = sJS / sJJ
    c2 = sSS - fpa ** 2 * sJJ
    return fpa, c2, 1 / np.sqrt(sJJ)


def detect(c2a, fpa, nrows):
    df = nrows - 7
    width = np.sqrt(2 * df)
    line = df + 3 * width
    ratio = c2a / fpa ** 2
    out = {"df": df, "line": float(line), "ratio": float(ratio)}
    for p in (0.5, 0.9):
        f = lambda nc: sps.ncx2.sf(line, df, nc) - p
        nc = spo.brentq(f, 1e-6, 1e5)
        out["fake_d_at_%g" % p] = float(np.sqrt(nc / ratio)) if ratio > 0 else float("inf")
        out["nc_at_%g" % p] = float(nc)
    return out


RES = {}
t1 = time.time()
A = {d: analyse(d) for d in ("A0", "A1", "A2", "A3", "A4", "A5", "A6")}
log("row sums of all class definitions done (%.0f s)" % (time.time() - t1))
KEEP0 = np.zeros(128, bool)
KEEP0[used] = True
rows0 = A["A0"]
ridx = lambda a: a.reshape(-1)  # row index = g*K + k ; for A0, K = 2 gives 2g+cls: same as the block's

DEFS = [("A0-block", "A0"), ("A0-model", "A0"), ("A1", "A1"), ("A2", "A2"), ("A3", "A3"), ("A4", "A4"), ("A5", "A5"), ("A6", "A6")]
for label, d in DEFS:
    a = A[d]
    K = a["K"]
    Jf, sig2f = ridx(a["J"].T), ridx(a["sig2"].T)  # (64,K)->(64*K,) rows g*K+k
    flat = lambda arr: arr.T.reshape(-1)
    if label == "A0-block":
        kept = np.flatnonzero(KEEP0)
        sig = sd_block
        sel_rows = used
    else:
        kept = np.flatnonzero(flat(a["keep"]))
        sig = np.sqrt(flat(a["sig2"])[kept])
        sel_rows = kept
    J = flat(a["J"])[sel_rows]
    rec = {"class_def": d, "nrows": int(sel_rows.size), "edges": EDGES.get(d)}
    for nm in SHAPES:
        sh = flat(a["shift"][nm])[sel_rows]
        fpa, c2, sd = fit(J, sh, sig)
        r = detect(c2, fpa, sel_rows.size)
        r.update({"fake_d_per_a": float(fpa), "chi2_per_a2": float(c2), "sigma_d": float(sd)})
        rec[nm] = r
    rec["sigma_d"] = float(sd)
    if label in ("A0-model", "A3", "A5"):
        keepm = flat(a["keep"])
        Wm, mp, vr, Jm = (flat(a[n_]) if n_ != "mpp" else a["mpp"].T.reshape(-1) for n_ in ("W", "mpp", "var", "J"))
        Wg = a["W"][:, G0]
        tot = Wg.sum()
        lab = {"A0-model": ["soft>=30", "soft<30"],
               "A3": ["soft>=30,pp<med", "soft>=30,pp>=med", "soft<30,pp<med", "soft<30,pp>=med"],
               "A5": ["soft>=30,pp Q%d" % i for i in (1, 2, 3, 4)] + ["soft<30,pp Q%d" % i for i in (1, 2, 3, 4)]}[label]
        per = []
        for k in range(K):
            ks = np.arange(64) * K + k
            kk = keepm[ks]
            wk = Wm[ks][kk]
            per.append({"class": lab[k], "weight_share": float(a["W"][k, G0].sum() / tot),
                        "mean_pair_pT": float(a["mpp"][k, G0].sum() / a["W"][k, G0].sum()),
                        "rms_q_in_rows": float(np.sum(wk * np.sqrt(vr[ks][kk])) / wk.sum()) if wk.size else None,
                        "mean_abs_J_over_2_45": float(np.sum(wk * np.abs(Jm[ks][kk])) / wk.sum() / (2 / 45)) if wk.size else None,
                        "kept_rows": int(kk.sum())})
        rec["per_class"] = per
        for p_ in per:
            log("   %-9s %-18s share %.3f  <ppT> %6.2f  rms q %.3e  |J|/(2/45) %.3f  rows %d" % (label, p_["class"], p_["weight_share"], p_["mean_pair_pT"], p_["rms_q_in_rows"] or 0, p_["mean_abs_J_over_2_45"] or 0, p_["kept_rows"]))
    RES[label] = rec
    log("%-9s rows %3d  sigma_d %.3e  | " % (label, sel_rows.size, rec["sigma_d"]) + "  ".join("%s: %.2f" % (nm, rec[nm]["fake_d_at_0.9"] * 1e4) for nm in SHAPES))

# ------------------------------------------------------------------------------------------ known answers
T = {}
# KA2
a0 = A["A0"]
Jmine = a0["J"].T.reshape(-1)[used]
rel = np.abs(Jmine - J_block_auto) / np.abs(J_block_auto)
rel_fd = np.abs(Jmine - J_block_fd[used]) / np.abs(J_block_fd[used])
T["KA2"] = {"max_rel_vs_autograd": float(rel.max()), "max_rel_vs_block_fd": float(rel_fd.max()), "pass": bool(rel.max() < 1e-3)}
log("KA2: J finite difference vs block autograd max rel %.3e (vs block's own fd %.3e) -> %s" % (rel.max(), rel_fd.max(), T["KA2"]["pass"]))
# cross checks of own rows vs the block's
R0mine = a0["R0"].T.reshape(-1)
T["xcheck_R0"] = float(np.max(np.abs(R0mine[used] - R0_block[used])))
sh_slope = a0["shift"]["slope"].T.reshape(-1)[used]
sh_block = (R_eff_block - R0_block)[used] / A_FD
T["xcheck_slope_shift_vs_block_eff_amp"] = float(np.max(np.abs(sh_slope - sh_block) / np.abs(sh_block)))
log("cross-check own row means vs block: max abs %.2e; own slope shift vs block eff_amp rel %.2e" % (T["xcheck_R0"], T["xcheck_slope_shift_vs_block_eff_amp"]))
# KA3
am = A["A0"]
sig_model = np.sqrt(am["sig2"].T.reshape(-1))
Wrow = am["W"].T.reshape(-1)
ok_rows = np.isin(used, np.flatnonzero(am["keep"].T.reshape(-1)))
ratio3 = sig_model[used] / sd_block
order = np.argsort(-Wrow[used])
cum = np.cumsum(Wrow[used][order]) / Wrow.sum()
top = order[: int(np.searchsorted(cum, 0.9)) + 1]
T["KA3"] = {"rows_in_top_90pct_weight": int(top.size), "ratio_range_in_those": [float(ratio3[top].min()), float(ratio3[top].max())],
            "ratio_range_all_block_rows": [float(ratio3.min()), float(ratio3.max())], "weight_share_of_block_rows": float(Wrow[used].sum() / Wrow.sum()),
            "pass": bool(np.all(np.abs(ratio3[top] - 1) < 0.15))}
log("KA3: sigma_model / sigma_block over top-90%%-weight rows (%d): %.3f to %.3f ; all block rows %.3f to %.3f -> %s"
    % (top.size, ratio3[top].min(), ratio3[top].max(), ratio3.min(), ratio3.max(), T["KA3"]["pass"]))
# KA1
b = RES["A0-block"]
ref = {"slope": (0.0315, 4.392e-4, 43.7), "step40": (0.018, 7.313e-4, 8.3), "endcap": (0.0315, 1.928e-4, 29.9)}
k1 = {}
for nm, (amp, fk, c2) in ref.items():
    mine_f, mine_c = amp * abs(b[nm]["fake_d_per_a"]), amp ** 2 * b[nm]["chi2_per_a2"]
    k1[nm] = {"amp": amp, "fake_mine": mine_f, "fake_solve": fk, "fake_ratio": mine_f / fk, "chi2_mine": mine_c, "chi2_solve": c2, "chi2_ratio": mine_c / c2}
    log("KA1 %-7s a=%.4g fake %.3e vs %.3e (x%.3f), chi2 %.1f vs %.1f (x%.3f)" % (nm, amp, mine_f, fk, mine_f / fk, mine_c, c2, mine_c / c2))
T["KA1"] = {"detail": k1, "pass": bool(all(abs(k1[n_]["fake_ratio"] - 1) <= 0.25 and 0.8 <= k1[n_]["chi2_ratio"] <= 1.5 for n_ in ("slope", "step40"))),
            "endcap_reported_not_judged": True}
log("KA1 -> %s" % T["KA1"]["pass"])
if not T["KA1"]["pass"]:
    log("WARNING: KA1 failed; the arithmetic is not validated.")

# ------------------------------------------------------------------------------------------ predictions
rt = lambda lab, nm: RES[lab][nm]["ratio"]
PR = {}
PR["PC1"] = {"hit": T["KA1"]["pass"]}
PR["PC2"] = {"factor": rt("A1", "step40") / rt("A0-model", "step40")}
PR["PC2"]["hit"] = bool(PR["PC2"]["factor"] >= 3)
PR["PC3"] = {"factor": rt("A2", "step40") / rt("A0-model", "step40")}
PR["PC3"]["hit"] = bool(PR["PC3"]["factor"] >= 10)
PR["PC4"] = {"step_factor": rt("A3", "step40") / rt("A0-model", "step40"), "slope_factor": rt("A3", "slope") / rt("A0-model", "slope")}
PR["PC4"]["hit"] = bool(PR["PC4"]["step_factor"] >= 3 and PR["PC4"]["slope_factor"] >= 2)
PR["PC5"] = {"A0-model": {n_: rt("A0-model", n_) for n_ in ("slope", "step35", "step40", "step45")}, "A0-block": {n_: rt("A0-block", n_) for n_ in ("slope", "step35", "step40", "step45")}}
PR["PC5"]["hit"] = bool(rt("A0-model", "step35") < rt("A0-model", "slope") and rt("A0-model", "step45") < rt("A0-model", "slope"))
sdm = RES["A0-model"]["sigma_d"]
PR["PC6"] = {"sigma_d_over_A0-model": {l: RES[l]["sigma_d"] / sdm for l in ("A1", "A2", "A3", "A4")}}
PR["PC6"]["hit"] = bool(max(PR["PC6"]["sigma_d_over_A0-model"].values()) <= 1.2)
PR["PC7"] = {"A5_step40_e-4": RES["A5"]["step40"]["fake_d_at_0.9"] * 1e4, "A5_step45_e-4": RES["A5"]["step45"]["fake_d_at_0.9"] * 1e4}
PR["PC7"]["hit"] = bool(PR["PC7"]["A5_step40_e-4"] < 7 and PR["PC7"]["A5_step45_e-4"] < 7)
PR["PC8"] = {"sigma_d_A5_over_A3": RES["A5"]["sigma_d"] / RES["A3"]["sigma_d"]}
PR["PC8"]["hit"] = bool(abs(PR["PC8"]["sigma_d_A5_over_A3"] - 1) <= 0.1)
PR["PC9"] = {"A6_step40_e-4": RES["A6"]["step40"]["fake_d_at_0.9"] * 1e4, "A3_step40_e-4": RES["A3"]["step40"]["fake_d_at_0.9"] * 1e4,
             "A6_step45_e-4": RES["A6"]["step45"]["fake_d_at_0.9"] * 1e4, "A3_step45_e-4": RES["A3"]["step45"]["fake_d_at_0.9"] * 1e4}
PR["PC9"]["hit"] = bool(PR["PC9"]["A6_step40_e-4"] <= PR["PC9"]["A3_step40_e-4"] and PR["PC9"]["A6_step45_e-4"] <= PR["PC9"]["A3_step45_e-4"])
for k_, v in PR.items():
    log("%s %s %s" % (k_, "HIT" if v["hit"] else "MISS", json.dumps({a: b_ for a, b_ in v.items() if a != "hit"})))

out = {"label": "probe; linear-response arithmetic on model pairs, not solves; one implementation, no review", "edges": EDGES, "delta": DELTA, "a_fd": A_FD,
       "block_min_n": 400.0, "kept_groups": int(G0.size), "ntot_data_eff": ntot_data, "results": RES, "known_answers": T, "predictions": PR,
       "wall_s": time.time() - T0}
json.dump(out, open(os.path.join(HERE, "cc_classes.json"), "w", encoding="utf-8"), indent=1)

# ------------------------------------------------------------------------------------------ figure
import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

labs = [l for l, _ in DEFS]
fig, ax = plt.subplots(figsize=(7.5, 4.5))
mk = dict(zip(SHAPES, ["o", "s", "^", "v", "D"]))
for i, nm in enumerate(SHAPES):
    ys = [RES[l][nm]["fake_d_at_0.9"] * 1e4 for l in labs]
    ax.plot(np.arange(len(labs)) + (i - 2) * 0.07, ys, mk[nm], label=nm, ms=6)
ax.axhline(10, color="k", lw=1, ls="--")
ax.text(len(labs) - 0.5, 10.4, "d line (1e-3)", ha="right", fontsize=8)
ax.set_yscale("log")
ax.set_xticks(range(len(labs)))
ax.set_xticklabels(labs)
ax.set_ylabel("fake common d at detection 0.9 [1e-4]")
ax.set_xlabel("class definition")
ax.legend(title="efficiency shape", fontsize=8)
fig.tight_layout()
fig.savefig(os.path.join(os.path.dirname(PROBES), "figures", "2026-12-10_charge_row_classes", "class_definitions.png"), dpi=140)
log("done in %.0f s" % (time.time() - T0))
