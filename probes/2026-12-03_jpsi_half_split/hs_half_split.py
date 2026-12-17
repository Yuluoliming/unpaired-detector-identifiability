# -*- coding: utf-8 -*-
"""J/psi half-split: the size of the charge-odd field O at the J/psi muons' pT (probe, sandbox; CPU, numpy).

Label: probe, sandbox; data readings are not results.

Question: does a law LINEAR in pT hold for O at J/psi muons (pT 8 to 30 GeV), per |eta| class, especially |eta| >= 1.8?
Every row (eta+, phi+, eta-, phi-) is split into two halves by which charge has the higher reconstructed pT.
D = mean mass(mu+ harder) - mean mass(mu- harder).  The amplitude a of O (relative to the fitted fields) is found from
r = D_data - D_B  against  u_E = (1-f)(D_E - D_B)  and  u_O = (1-f)(D_EO - D_E),  after the same group-mean removal as
nj_joint.Block.white.

Known answers (written before the first run):
 KH0  the mass recomputed at B (no fields) equals m_off to 1e-9 GeV for all pairs.
 KH1  data: the two halves' sums add up to nj_data_J.npz window 0 summed over the folds, to 1e-9 relative, all six sums,
      every row.  (Relative to a per-row scale: s0 (or t0) times 0.15^k for the sums with k powers of x; |x| < 0.15.)
 KH2  unsplit rows, uncentred fields of nj_joint_data.npz: the J/psi rows' chi2 (group-centred, weights as in Block) is
      929.30 without fields and 418.48 with them (nj_data_run.json, all_data.J_rows_chi2), both within 1.0.
 KH3  closure: pseudo-data = the model's half-rows with E + s O, s = 0.5 and 1.0, no noise: a = 0.5 and 1.0 within
      0.01 (the background dilution (1 - f) is applied to the pseudo-data D - D_B exactly as to u).  With Gaussian noise of
      the data's size (var(D) per row), 200 replicas at s = 1 (seeds 20263101 + k): the mean of a within 3 standard
      errors of 1, scatter / quoted error between 0.85 and 1.15.
 KH4  null: halves assigned at random with probability 1/2, in data and model alike (seed 20263001): the amplitude for
      all rows together is within 3 errors of 0.
Gate: if KH0, KH1 or KH2 fails the script stops before the data comparison.

Predictions (Fable's, written 2026-12-03 before any run; do not adjust anything to make them come out):
 PH1 (0.6)  all rows together: a between 0.85 and 1.25.
 PH2 (0.5)  class {both 1.8-2.4}: quoted error below 0.15.
 PH3 (0.55) class {both 1.8-2.4}: a within 2 of its errors of 1.05 (the linear law holds there at the J/psi's pT; 1.05
            and not 1 because the fields are fitted with a prior that shrinks them by a few percent).
 PH4 (0.6)  no |eta| class with a quoted error below 0.3 is more than 2.5 errors from 1.05.
 PH5 (0.55) by-product (i): the weighted average of the group means differs from zero by more than 2 errors.

Choices made while writing (not tuned on the data): the half is defined by pT' at B (no fields) in the model and kept
fixed; dilution f_g is computed over the surviving rows of each group; for the 3.00-3.20 window the straight-line
factor is 0.5 instead of 0.75 (window 0.2 GeV against the two 0.2 GeV bands, 0.4 GeV in all) and sum s is that of
window 1; the model's soft window uses the same lo, hi, tau as nj_joint.RES; cells are taken from the float32-rounded
generator eta, phi as in nj_joint.Block.

usage: HS_STAGE=model|data|analysis|all python -B hs_half_split.py
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
ROOT = os.path.dirname(PROBES)
NJ = os.path.join(PROBES, "2026-12-03_network_joint")
CACHE = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/j_chain.npz"
FIGDIR = os.path.join(ROOT, "figures", "2026-12-03_jpsi_half_split")
NE, NP = 8, 12
NBIN = NE * NP * NE * NP
M0 = 3.0969
M_MU = 0.1056583745
WINDOWS = ((2.95, 3.25, 0.00375), (3.00, 3.20, 0.0025))
CHUNK = 2_000_000
SEED_RAND = 20263001
LABEL = "probe, sandbox; data readings are not results"


def soft_np(m, lo, hi, tau):
    a = np.clip((m - lo) / tau, -700, 700)
    b = np.clip((hi - m) / tau, -700, 700)
    return 1.0 / ((1.0 + np.exp(-a)) * (1.0 + np.exp(-b)))


def data_rows(sums):
    s0, s1, s2, t0, t1, t2 = (sums[..., k] for k in range(6))
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = s1 / s0
        var = (t2 - 2.0 * mean * t1 + mean * mean * t0) / (s0 * s0)
    return s0, mean, var


def groups_of(bins):
    iep, jp, ien, jn = np.unravel_index(bins, (NE, NP, NE, NP))
    _, g = np.unique((iep * NE + ien) * NP + (jn - jp) % NP, return_inverse=True)
    return g, int(g.max()) + 1


def six(idx, s, x, n):
    out = np.empty((n, 6))
    for k, w in enumerate((s, s * x, s * x * x, s * s, s * s * x, s * s * x * x)):
        out[:, k] = np.bincount(idx, weights=w, minlength=n)
    return out


# ------------------------------------------------------------------------------------------------ model
VARIANTS = {  # name: (E field key, O field key, power p, O scale)
    "B": (None, None, 1.0, 1.0),
    "E": ("nom_E", None, 1.0, 1.0),
    "EO": ("nom_E", "nom_O", 1.0, 1.0),
    "EO_p1.2": ("nom_E", "nom_O", 1.2, 1.0),
    "EO_p1.5": ("nom_E", "nom_O", 1.5, 1.0),
    "EO_p2.0": ("nom_E", "nom_O", 2.0, 1.0),
    "EO_s0.5": ("nom_E", "nom_O", 1.0, 0.5),
    "Z_E": ("z_E", None, 1.0, 1.0),
    "Z_EO": ("z_E", "z_O", 1.0, 1.0),
    "U_EO": ("u_E", "u_O", 1.0, 1.0),
}


def load_fields():
    a = np.load(os.path.join(NJ, "fields_centred", "joint_finegrid.npz"))
    z = np.load(os.path.join(NJ, "fields_centred", "zonly_finegrid.npz"))
    u = np.load(os.path.join(NJ, "nj_joint_data.npz"))
    return {"nom_E": a["E"].ravel(), "nom_O": a["O"].ravel(), "z_E": z["E"].ravel(), "z_O": z["O"].ravel(),
            "u_E": u["E"].ravel(), "u_O": u["O"].ravel()}


def stage_model():
    t0 = time.time()
    z = np.load(CACHE)
    keys = ("r", "c", "gpt", "ptd", "eg", "pg", "er")
    A = {k + s: z[k + "_" + s] for k in keys for s in ("p", "n")}
    grp = {s: z["grp_" + s] for s in ("p", "n")}
    cdphi, w, row, m_off = z["cdphi"], z["w"], z["row"].astype(np.int64), z["m_off"]
    pad = lambda k: np.concatenate([z["par_" + k], [0.0]])
    kap, a_, d_, eps = pad("kappa"), pad("a"), pad("d"), pad("eps")
    n = w.size
    print("pairs", n, "load %.0f s" % (time.time() - t0), flush=True)
    F = load_fields()
    rng = np.random.default_rng(SEED_RAND)
    out = {v: np.zeros((2, 2, 2 * NBIN, 6)) for v in VARIANTS}  # [window][assign real/rand]
    neff_chk = None
    kh0_max = 0.0
    n_half0 = 0
    for a0 in range(0, n, CHUNK):
        sl = slice(a0, min(a0 + CHUNK, n))
        c = {}
        for s, q in (("p", 1.0), ("n", -1.0)):
            g = grp[s][sl].astype(np.int64)
            corr = g < 4
            r, cc, gpt, ptd, er = (A[k + s][sl] for k in ("r", "c", "gpt", "ptd", "er"))
            x = q * ptd / 45.0
            rp0 = np.where(corr, cc + (1.0 + kap[g]) * (r - cc) + x * d_[g] + a_[g] - eps[g] / ptd, r)
            e32 = A["eg" + s][sl].astype(np.float32).astype(np.float64)
            p32 = A["pg" + s][sl].astype(np.float32).astype(np.float64)
            ri = np.clip(((e32 + 2.4) * (48 / 4.8)).astype(np.int64), 0, 47)
            ci = np.clip(((p32 + np.pi) * (96 / (2.0 * np.pi))).astype(np.int64), 0, 95)
            c[s] = dict(corr=corr, fo=np.where(corr, x, 0.0), rp0=rp0, gpt=gpt, ch=np.cosh(er), sh=np.sinh(er), cell=ri * 96 + ci)
        cd = cdphi[sl]

        def mass(rp, rn):
            p1, p2 = c["p"]["gpt"] / (1.0 + rp), c["n"]["gpt"] / (1.0 + rn)
            mm = M_MU * M_MU
            e1 = np.sqrt(p1 * p1 * c["p"]["ch"] ** 2 + mm)
            e2 = np.sqrt(p2 * p2 * c["n"]["ch"] ** 2 + mm)
            return np.sqrt(np.maximum(2.0 * mm + 2.0 * (e1 * e2 - p1 * p2 * (cd + c["p"]["sh"] * c["n"]["sh"])), 0.0))

        mB = mass(c["p"]["rp0"], c["n"]["rp0"])
        kh0_max = max(kh0_max, float(np.abs(mB - m_off[sl]).max()))
        hreal = (c["p"]["gpt"] / (1.0 + c["p"]["rp0"]) <= c["n"]["gpt"] / (1.0 + c["n"]["rp0"])).astype(np.int64)  # 0 = mu+ harder
        hrand = (rng.random(hreal.size) >= 0.5).astype(np.int64)
        base = row[sl] * 2
        idxs = (base + hreal, base + hrand)
        wc = w[sl]
        for name, (ek, ok, p, osc) in VARIANTS.items():
            if name == "B":
                m = mB
            else:
                rp, rn = c["p"]["rp0"].copy(), c["n"]["rp0"].copy()
                for s, rr in (("p", rp), ("n", rn)):
                    cc = c[s]
                    if ek is not None:
                        rr += np.where(cc["corr"], F[ek][cc["cell"]], 0.0)
                    if ok is not None:
                        fo = cc["fo"] if p == 1.0 else np.sign(cc["fo"]) * np.abs(cc["fo"]) ** p
                        rr += fo * F[ok][cc["cell"]] * osc
                m = mass(rp, rn)
            x = m - M0
            for wi, (lo, hi, tau) in enumerate(WINDOWS):
                s = wc * soft_np(m, lo, hi, tau)
                for ai in range(2):
                    out[name][wi, ai] += six(idxs[ai], s, x, 2 * NBIN)
        print("  chunk %d..%d done %.0f s" % (a0, sl.stop, time.time() - t0), flush=True)
    arr = np.stack([out[v] for v in VARIANTS])
    np.savez(os.path.join(HERE, "hs_model_sums.npz"), sums=arr, names=np.array(list(VARIANTS)), kh0_max=kh0_max, n=n)
    print("KH0 max |m_B - m_off| = %.3e GeV ; %.0f s" % (kh0_max, time.time() - t0), flush=True)


# ------------------------------------------------------------------------------------------------ data
def stage_data():
    t0 = time.time()
    out = np.zeros((2, 2, 2 * NBIN, 6))
    rng = np.random.default_rng(SEED_RAND)
    ie = lambda e: np.clip(np.floor((e + 2.4) / 0.6).astype(np.int64), 0, NE - 1)
    jb = lambda f: np.clip(np.floor((f + np.pi) / (np.pi / 6.0)).astype(np.int64), 0, NP - 1)
    for p in sorted(glob.glob(os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1", "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            keep = (np.asarray(d["nMuon"]) == 2) & (m >= 2.85) & (m < 3.35)
            v = {k: np.asarray(d[k])[keep].astype(np.float64) for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1")}
            m = m[keep]
        acc = ((v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4)
               & (np.minimum(v["pt1"], v["pt2"]) >= 8.0) & (np.maximum(v["pt1"], v["pt2"]) >= 13.0))
        v, m = {k: y[acc] for k, y in v.items()}, m[acc]
        pos1 = v["q1"] > 0
        sel = lambda a, b: (np.where(pos1, v[a], v[b]), np.where(pos1, v[b], v[a]))
        (ep, en), (fp, fn), (pp, pn) = sel("eta1", "eta2"), sel("phi1", "phi2"), sel("pt1", "pt2")
        row = ((ie(ep) * NP + jb(fp)) * NE + ie(en)) * NP + jb(fn)
        hreal = (pp <= pn).astype(np.int64)
        hrand = (rng.random(m.size) >= 0.5).astype(np.int64)
        x = m - M0
        for wi, (lo, hi, tau) in enumerate(WINDOWS):
            s = 1.0 / ((1.0 + np.exp(-(m - lo) / tau)) * (1.0 + np.exp(-(hi - m) / tau)))
            for ai, h in enumerate((hreal, hrand)):
                out[wi, ai] += six(row * 2 + h, s, x, 2 * NBIN)
    ref = np.load(os.path.join(NJ, "nj_data_J.npz"))["sums"][:, :, :, :].sum(axis=1)  # [window][row][6]
    worst, ok = 0.0, True
    for wi in range(2):
        for ai in range(1):
            mine = out[wi, ai].reshape(NBIN, 2, 6).sum(axis=1)
            s0, t0_ = ref[wi][:, 0], ref[wi][:, 3]
            for k in range(6):
                scale = (s0 if k < 3 else t0_) * 0.15 ** (k % 3)
                good = scale > 0
                rel = np.abs(mine[good, k] - ref[wi][good, k]) / scale[good]
                worst = max(worst, float(rel.max()))
                bad = (~good) & (np.abs(mine[:, k] - ref[wi][:, k]) > 0)
                if bad.any():
                    ok = False
    kh1 = {"worst_relative": worst, "pass": bool(ok and worst < 1e-9)}
    np.savez(os.path.join(HERE, "hs_data_sums.npz"), sums=out)
    json.dump(kh1, open(os.path.join(HERE, "hs_kh1.json"), "w"), indent=1)
    print("KH1", kh1, "%.0f s" % (time.time() - t0), flush=True)


# ------------------------------------------------------------------------------------------------ analysis
CLASSES = [("both 1.8-2.4", (3, 3)), ("1.2-1.8 & 1.8-2.4", (2, 3)), ("both 1.2-1.8", (2, 2)), ("0.6-1.2 & 1.2-1.8", (1, 2)),
           ("both 0.6-1.2", (1, 1)), ("0-0.6 & 0.6-1.2", (0, 1)), ("both 0-0.6", (0, 0))]


def class_masks(bins):
    iep, jp, ien, jn = np.unravel_index(bins, (NE, NP, NE, NP))
    cp = 3 - np.minimum(iep, 7 - iep)
    cn = 3 - np.minimum(ien, 7 - ien)
    lo, hi = np.minimum(cp, cn), np.maximum(cp, cn)
    masks, used = {}, np.zeros(bins.size, bool)
    for name, (a, b) in CLASSES:
        masks[name] = (lo == a) & (hi == b)
        used |= masks[name]
    masks["other"] = ~used
    masks["all rows"] = np.ones(bins.size, bool)
    return masks


def whiten(V, grp, G, w):
    sw = np.bincount(grp, weights=w, minlength=G)
    m = np.bincount(grp, weights=w * V, minlength=G) / np.maximum(sw, 1e-300)
    return (V - m[grp]) * np.sqrt(w), m, sw


class Setup:
    """Half-row statistics for one window / assignment / field set."""

    def __init__(self, M, Dd, names, valid, win, assign, fieldset, ps, f_factor):
        self.win = win
        idx = lambda v: names.index(v)
        ai = 0 if assign == "real" else 1
        dd = Dd[win, ai].reshape(NBIN, 2, 6)
        s0d, md, vd = data_rows(dd)
        mm = {v: M[idx(v), win, ai].reshape(NBIN, 2, 6) for v in names}
        s0m, mmB, vmB = data_rows(mm["B"])
        neff = s0m ** 2 / np.maximum(mm["B"][..., 3], 1e-300)
        self.bins = valid
        sel = (np.isfinite(md[valid]).all(1) & np.isfinite(vd[valid]).all(1) & np.isfinite(vmB[valid]).all(1)
               & (s0d[valid] >= 30).all(1) & (neff[valid] >= 30).all(1))
        self.nvalid = int(valid.size)
        self.nsel = int(sel.sum())
        b = valid[sel]
        self.b = b
        g, self.G = groups_of(b)
        self.g = g
        D = lambda mean: mean[b, 0] - mean[b, 1]
        mean_of = lambda v: data_rows(mm[v])[1]
        self.Dd = D(md)
        self.varD = vd[b].sum(1) + vmB[b].sum(1)
        self.w = 1.0 / self.varD
        self.DB = D(mmB)
        ek, ok_, ep = {"nom": ("E", "EO", ("EO_p1.2", "EO_p1.5", "EO_p2.0")), "zonly": ("Z_E", "Z_EO", ())}[fieldset]
        self.DE, self.DEO = D(mean_of(ek)), D(mean_of(ok_))
        self.Dp = {p: D(mean_of(n_)) for p, n_ in zip((1.2, 1.5, 2.0), ep)}
        self.DEs05 = D(mean_of("EO_s0.5")) if fieldset == "nom" else None
        self.data_pairs = (s0d[b]).sum(1)
        # dilution per group
        jos, jlo, jhi = ps
        num = np.bincount(g, weights=(jlo + jhi)[b], minlength=self.G)
        den = np.bincount(g, weights=(s0d[b].sum(1)), minlength=self.G)
        self.fg = f_factor * num / den
        self.f = self.fg[g]
        self.dil = 1.0 - self.f
        self.masks = class_masks(b)
        self.compute()

    def wh(self, V):
        return whiten(V, self.g, self.G, self.w)[0]

    def compute(self):
        self.r = self.Dd - self.DB
        self.uE = self.dil * (self.DE - self.DB)
        self.uO = self.dil * (self.DEO - self.DE)
        self.rw, self.rmean, self.sw = whiten(self.r, self.g, self.G, self.w)
        self.uEw, self.uOw = self.wh(self.uE), self.wh(self.uO)
        self.uOp = {p: self.wh(self.dil * (d - self.DE)) for p, d in self.Dp.items()}

    def amp(self, mask, rw=None):
        rw = self.rw if rw is None else rw
        uO, y = self.uOw[mask], (rw - self.uEw)[mask]
        den = float(uO @ uO)
        a = float(uO @ y) / den
        e = 1.0 / np.sqrt(den)
        c = lambda aa: float(np.sum((y - aa * uO) ** 2))
        return {"a": a, "err": e, "chi2_a0": c(0.0), "chi2_a1": c(1.0), "chi2_fit": c(a), "rows": int(mask.sum()),
                "data_pairs": float(self.data_pairs[mask].sum()), "ndf_fit": int(mask.sum()) - 1}

    def table(self):
        t = {}
        for name, mk in self.masks.items():
            if mk.sum() < 2:
                t[name] = {"rows": int(mk.sum())}
                continue
            r = self.amp(mk)
            u1 = self.uOw[mk]
            r["R_p"] = {str(p): float(self.uOp[p][mk] @ u1) / float(u1 @ u1) for p in self.uOp}
            t[name] = r
        return t

    def byproduct(self):
        out = {}
        for name, mk in self.masks.items():
            gs = np.unique(self.g[mk])
            if gs.size == 0:
                continue
            W = self.sw[gs]
            m = self.rmean[gs]
            avg = float((W * m).sum() / W.sum())
            err = float(1.0 / np.sqrt(W.sum()))
            chi_gs = float(np.sum(W * (m - avg) ** 2))
            out[name] = {"avg": avg, "err": err, "n_sigma": avg / err, "groups": int(gs.size), "chi2_about_avg": chi_gs}
        return out


def stage_analysis():
    t0 = time.time()
    mz = np.load(os.path.join(HERE, "hs_model_sums.npz"))
    M, names, kh0max = mz["sums"], list(mz["names"]), float(mz["kh0_max"])
    Dd = np.load(os.path.join(HERE, "hs_data_sums.npz"))["sums"]
    kh1 = json.load(open(os.path.join(HERE, "hs_kh1.json")))
    res = {"label": LABEL, "tests": {}, "predictions": {}}
    res["tests"]["KH0"] = {"max_abs_diff_GeV": kh0max, "pass": bool(kh0max < 1e-9)}
    res["tests"]["KH1"] = kh1
    # ---- valid rows as in Block (window 0, unsplit)
    s_un_d = Dd[0, 0].reshape(NBIN, 2, 6).sum(1)
    s_un_m = M[names.index("B"), 0, 0].reshape(NBIN, 2, 6).sum(1)
    s0d, md, vd = data_rows(s_un_d)
    s0m, mmB, vmB = data_rows(s_un_m)
    neff = s0m ** 2 / np.maximum(s_un_m[:, 3], 1e-300)
    ok = (s0d >= 100) & (neff >= 100) & np.isfinite(vd) & (vd > 0)
    valid = np.flatnonzero(ok)
    g742, G742 = groups_of(valid)
    res["valid_rows"] = {"rows": int(valid.size), "groups": G742, "expected": [742, 62]}
    # ---- KH2
    wB = 1.0 / (vd[valid] + vmB[valid])
    y = md[valid]
    mu = data_rows(M[names.index("U_EO"), 0, 0].reshape(NBIN, 2, 6).sum(1))[1][valid]
    chi_null = float(np.sum(whiten(y - mmB[valid], g742, G742, wB)[0] ** 2))
    chi_fld = float(np.sum(whiten(y - mu, g742, G742, wB)[0] ** 2))
    res["tests"]["KH2"] = {"chi2_no_fields": chi_null, "chi2_with_uncentred_fields": chi_fld, "expected": [929.30, 418.48],
                           "pass": bool(abs(chi_null - 929.30) < 1.0 and abs(chi_fld - 418.48) < 1.0)}
    print("KH0", res["tests"]["KH0"], "\nKH1", kh1, "\nKH2", res["tests"]["KH2"], "\nvalid rows", res["valid_rows"], flush=True)
    if not (res["tests"]["KH0"]["pass"] and kh1["pass"] and res["tests"]["KH2"]["pass"]):
        json.dump(res, open(os.path.join(HERE, "hs_half_split.json"), "w"), indent=1)
        print("GATE FAILED: stopping before the data comparison.")
        return
    # ---- ps_data checks
    ps_ = np.load(os.path.join(PROBES, "2026-12-03_power_source", "ps_data.npz"))
    own0 = Dd[0, 0].reshape(NBIN, 2, 6)[..., 0].sum(1)
    own1 = Dd[1, 0].reshape(NBIN, 2, 6)[..., 0].sum(1)
    res["ps_data_check"] = {"max_abs_diff_sum_s_win0": float(np.abs(own0 - ps_["j_os"][0]).max()),
                            "max_rel_diff_win0_vs_total": float(np.abs(own0 - ps_["j_os"][0]).max() / own0.sum())}
    ps0 = (ps_["j_os"][0], ps_["j_lo"], ps_["j_hi"])
    S = {}
    S["main"] = Setup(M, Dd, names, valid, 0, "real", "nom", ps0, 0.75)
    S["zonly"] = Setup(M, Dd, names, valid, 0, "real", "zonly", ps0, 0.75)
    S["win1"] = Setup(M, Dd, names, valid, 1, "real", "nom", (own1, ps_["j_lo"], ps_["j_hi"]), 0.5)
    S["rand"] = Setup(M, Dd, names, valid, 0, "rand", "nom", ps0, 0.75)
    for k, s in S.items():
        res[k] = {"rows_valid": s.nvalid, "rows_surviving_d": s.nsel, "groups": s.G, "table": s.table(), "byproduct": s.byproduct()}
    # ---- KH3 closure
    m = S["main"]
    allm = m.masks["all rows"]
    clo = {}
    for s_, D_ in ((0.5, m.DEs05), (1.0, m.DEO)):
        rw_ps = m.wh(m.dil * (D_ - m.DB))
        clo["s=%.1f" % s_] = m.amp(allm, rw=rw_ps)["a"]
    a_rep, e_rep = [], []
    base_pd = m.dil * (m.DEO - m.DB)
    for k in range(200):
        rng = np.random.default_rng(20263101 + k)
        r = base_pd + rng.normal(size=base_pd.size) * np.sqrt(m.varD)
        rr = m.amp(allm, rw=m.wh(r))
        a_rep.append(rr["a"])
        e_rep.append(rr["err"])
    a_rep = np.array(a_rep)
    mean_a, scat = float(a_rep.mean()), float(a_rep.std(ddof=1))
    clo.update({"noise_mean_a": mean_a, "noise_scatter": scat, "quoted_error": float(np.mean(e_rep)),
                "scatter_over_quoted": scat / float(np.mean(e_rep)), "mean_within_se": (mean_a - 1.0) / (scat / np.sqrt(200))})
    pk3 = (abs(clo["s=0.5"] - 0.5) < 0.01 and abs(clo["s=1.0"] - 1.0) < 0.01 and abs(clo["noise_mean_a"] - 1) < 3 * scat / np.sqrt(200)
           and 0.85 < clo["scatter_over_quoted"] < 1.15)
    clo["pass"] = bool(pk3)
    res["tests"]["KH3"] = clo
    r4 = res["rand"]["table"]["all rows"]
    res["tests"]["KH4"] = {"a": r4["a"], "err": r4["err"], "n_sigma": r4["a"] / r4["err"], "pass": bool(abs(r4["a"]) < 3 * r4["err"])}
    # ---- predictions
    T = res["main"]["table"]
    al, c33 = T["all rows"], T["both 1.8-2.4"]
    res["predictions"]["PH1"] = {"a": al["a"], "hit": bool(0.85 < al["a"] < 1.25)}
    res["predictions"]["PH2"] = {"err": c33["err"], "hit": bool(c33["err"] < 0.15)}
    res["predictions"]["PH3"] = {"a": c33["a"], "err": c33["err"], "n_sigma_from_1.05": (c33["a"] - 1.05) / c33["err"],
                                 "hit": bool(abs(c33["a"] - 1.05) < 2 * c33["err"])}
    ph4 = {n: (T[n]["a"] - 1.05) / T[n]["err"] for n in T if n != "all rows" and "err" in T[n] and T[n]["err"] < 0.3}
    res["predictions"]["PH4"] = {"classes_with_err_below_0.3": ph4, "hit": bool(all(abs(v) <= 2.5 for v in ph4.values()))}
    bp = res["main"]["byproduct"]["all rows"]
    res["predictions"]["PH5"] = {"avg": bp["avg"], "err": bp["err"], "n_sigma": bp["n_sigma"], "hit": bool(abs(bp["n_sigma"]) > 2)}
    json.dump(res, open(os.path.join(HERE, "hs_half_split.json"), "w"), indent=1)
    # ---- text summary
    def fmt(tab):
        L = []
        for n, r in tab.items():
            if "a" not in r:
                L.append("  %-20s rows %d" % (n, r["rows"]))
                continue
            L.append("  %-20s rows %3d pairs %9.0f  a %6.3f +- %.3f  chi2(a=0) %7.1f (a=1) %7.1f (fit) %7.1f  R_p %s" %
                     (n, r["rows"], r["data_pairs"], r["a"], r["err"], r["chi2_a0"], r["chi2_a1"], r["chi2_fit"],
                      " ".join("%.2f" % v for v in r["R_p"].values())))
        return "\n".join(L)
    for k in S:
        print("== %s  (rows valid %d, surviving %d, groups %d)\n%s" % (k, res[k]["rows_valid"], res[k]["rows_surviving_d"], res[k]["groups"], fmt(res[k]["table"])))
        print("   by-product:", {n: (round(v["avg"] * 1e6, 2), round(v["err"] * 1e6, 2), round(v["n_sigma"], 2)) for n, v in res[k]["byproduct"].items()}, "(avg, err in 1e-6 GeV, n_sigma)")
    print("KH3", clo, "\nKH4", res["tests"]["KH4"], "\nPredictions", json.dumps(res["predictions"]), flush=True)
    make_figure(S["main"], res)
    print("done %.0f s" % (time.time() - t0))


def make_figure(m, res):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    os.makedirs(FIGDIR, exist_ok=True)
    T = res["main"]["table"]
    names = [n for n, _ in CLASSES] + ["other", "all rows"]
    names = [n for n in names if "a" in T[n]]
    fig, ax = plt.subplots(1, 2, figsize=(13, 5.2))
    x = np.arange(len(names))
    ax[0].errorbar(x, [T[n]["a"] for n in names], yerr=[T[n]["err"] for n in names], fmt="ko", capsize=3, label="amplitude a (linear-in-pT fields = 1)")
    ax[0].axhline(1.05, color="C3", ls="--", label="1.05: expected if O is linear in pT (the prior shrinks the fitted field)")
    for p, mk in (("1.2", "s"), ("1.5", "^"), ("2.0", "v")):
        ax[0].plot(x + 0.15, [T[n]["R_p"][p] for n in names], mk, color="C2" if p == "1.5" else ("C0" if p == "1.2" else "C1"), mfc="none", label="R_p, law (pT/45)^%s" % p)
    ax[0].set_xticks(x)
    ax[0].set_xticklabels(["%s\n(%d rows)" % (n.replace(" & ", "\n& "), T[n]["rows"]) for n in names], fontsize=6.5, rotation=0)
    ax[0].set_ylabel("amplitude of O relative to the fitted field")
    ax[0].set_title("J/psi half-split: amplitude per |eta| class of the two muons")
    ax[0].set_ylim(0.62, 1.78)                       # room above the points: the legend covers no error bar (Fable, after the first render)
    ax[0].legend(fontsize=7, loc="upper center", ncol=2)
    mk = m.masks["both 1.8-2.4"]
    ip = np.unravel_index(m.b[mk], (NE, NP, NE, NP))[1]
    phi = -np.pi + (ip + 0.5) * np.pi / 6
    wv = lambda V: whiten(V, m.g, m.G, m.w)[1]  # group means
    cen = lambda V: V - wv(V)[m.g]
    yd, yE, yEO = cen(m.r)[mk], cen(m.uE)[mk], cen(m.uE + m.uO)[mk]
    err = np.sqrt(m.varD[mk])
    ax[1].errorbar(phi, yd * 1e3, yerr=err * 1e3, fmt="ko", ms=3, capsize=2, label="data - model at B (group-centred)")
    ax[1].plot(phi + 0.02, yE * 1e3, "s", color="C0", ms=4, label="prediction: E only")
    ax[1].plot(phi + 0.04, yEO * 1e3, "^", color="C3", ms=4, label="prediction: E + O")
    ax[1].set_xlabel("phi of the positive muon (bin centre, rad)")
    ax[1].set_ylabel("D (MeV)")
    ax[1].set_title("class {both 1.8-2.4}: D against phi+ (%d rows)" % int(mk.sum()))
    ax[1].legend(fontsize=7)
    fig.text(0.5, 0.005, LABEL, ha="center", fontsize=7)
    fig.tight_layout(rect=(0, 0.02, 1, 1))
    fig.savefig(os.path.join(FIGDIR, "half_split.png"), dpi=140)


def main():
    stage = os.environ.get("HS_STAGE", "all")
    if stage in ("model", "all") and not (stage == "all" and os.path.exists(os.path.join(HERE, "hs_model_sums.npz"))):
        stage_model()
    if stage in ("data", "all") and not (stage == "all" and os.path.exists(os.path.join(HERE, "hs_data_sums.npz"))):
        stage_data()
    if stage in ("analysis", "all"):
        stage_analysis()


if __name__ == "__main__":
    main()
