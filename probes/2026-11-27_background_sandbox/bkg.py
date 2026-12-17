# -*- coding: utf-8 -*-
"""Probe (sandbox; its numbers are not results and cannot be quoted).

Background under the J/psi peak, handled by adding a background component to the model (Ziqing, 2026-11-27).
Kernel world, zero injection.  Pseudo-data of the J/psi get artificial background pairs: the kinematics (bin,
charge statistic) of kernel-drawn pairs, a mass drawn from a smooth density, and per cell the ratio of
background to signal in the mass window that FND5p measured in the data (_audit/FND5p/S3_jpsi.json ->
central.<cell>.N2.bs).  The Z part has no background here.

The model of a J/psi bin is a mixture: statistics of [(1 - f) signal + f background], where f is the share of
background among the entries of the bin in the mass window.  Five fits of the same pseudo-experiment:
  V0  data without background, model without (the present fit; the reference)
  V1  data with background, model without (what ignoring it costs)
  V2  data with background, model with the true background (the mixture itself, no estimation)
  V3  as V2 with the background estimated per bin from the sidebands of the same pseudo-data
  V4  as V3 with the sideband counts added over the twelve phi bins of a cell
Sidebands [2.70, 2.90) and [3.30, 3.50) (those of FND5p); in the window the density of the background is the
straight line through the two sideband densities; the signal that leaks into the sidebands is taken from the
model at theta = 0 and subtracted; the charge statistic of the background is that of the sideband entries
(after the same subtraction) and is taken to be independent of the mass inside the window.
For V3 and V4 the covariance gets the term D V D^T of the sideband counts (Poisson) and of the sideband sum of
the charge statistic.

Three true mass densities: flat; a straight line whose value at 3.40 is half that at 2.80; an exponential with
the same ratio (the straight-line assumption is then wrong).  The two non-flat ones are stress cases, not
measured in the data.

Modes: ka | calib | pe <shape> <n> | report
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-22_g3_fit_sandbox"))
os.environ.setdefault("G3FIT3_GPU_RNG", "torch")

import torch  # noqa: E402
import g3fit as G  # noqa: E402
import g3fit3 as G3  # noqa: E402
import g3fit3_gpu as GG  # noqa: E402
import run_sandbox3 as R  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEED = 73960000
SB_L, WIN, SB_R = (2.70, 2.90), (2.95, 3.25), (3.30, 3.50)
RANGE = (2.70, 3.50)
C_L, C_W, C_R = 2.80, 3.10, 3.40
W_L, W_W, W_R = 0.20, 0.30, 0.20
U = (C_W - C_L) / (C_R - C_L)
SHAPES = ("flat", "line", "exp")
SLOPE_LINE = -0.5 / 0.45                      # (1 + 0.3 s) / (1 - 0.3 s) = 0.5
RATE_EXP = np.log(2.0) / 0.6                  # exp(-0.6 k) = 0.5
N_CAL = 4000000
VARIANTS = ("V0", "V1", "V2", "V3", "V4")
GLX, GLW = np.polynomial.legendre.leggauss(24)
S3_JPSI = os.path.join(ROOT, "_audit", "FND5p", "S3_jpsi.json")

EXPECT = """Written before any pseudo-experiment was run (2026-11-27).  Shifts are (theta_hat of the variant -
theta_hat of V0) of the same pseudo-experiment, in units of V0's error.
E1  V1 (background ignored): kappa of both groups moves up by more than 20 errors (the background is about
    six times wider than the peak, so 12 to 40 percent of it inflates the variance by more than half);
    a or eps moves by more than 3 errors (the mean of the background is the centre of the window, a few MeV
    above the mean of the peak with its tail); c, s, d move by less than 1 error (the background is
    charge-symmetric here).
E2  V2 (true background in the model): no parameter shifts by more than 0.5 errors on average; its errors
    are larger than V0's by a factor between 1.1 and 1.6 for kappa and eps.
E3  V3 (estimated per bin): on the flat and the straight-line density no mean shift beyond 0.5 errors; on the
    exponential density kappa moves down by more than 2 errors (the straight line overestimates the
    background in the window by about 6 percent).
E4  V4 (estimated per cell): errors smaller than V3's and not larger than 1.2 times V2's; the same sign of
    the kappa shift on the exponential density.
"""


# ----------------------------------------------------------------------------- densities and moments
def density(shape):
    if shape == "flat":
        return lambda m: np.ones_like(m)
    if shape == "line":
        return lambda m: 1.0 + SLOPE_LINE * (m - C_W)
    return lambda m: np.exp(-RATE_EXP * (m - C_W))


def integral(fn, lo, hi):
    m = 0.5 * (hi - lo) * GLX + 0.5 * (hi + lo)
    return 0.5 * (hi - lo) * float(np.sum(GLW * fn(m)))


def window_moments(fn, m0):
    """E[(m - m0)^k], k = 1..4, of a density inside the mass window."""
    m = 0.5 * (WIN[1] - WIN[0]) * GLX + 0.5 * (WIN[1] + WIN[0])
    w = GLW * fn(m)
    return np.array([np.sum(w * (m - m0) ** k) for k in (1, 2, 3, 4)]) / np.sum(w)


def line_moments(t, m0):
    """The same for the densities 1 + t (m - C_W), t per bin: (bins, 4)."""
    m = 0.5 * (WIN[1] - WIN[0]) * GLX + 0.5 * (WIN[1] + WIN[0])
    w = GLW * np.clip(1.0 + t[:, None] * (m - C_W), 0.0, None)
    return np.stack([np.sum(w * (m - m0) ** k, axis=1) for k in (1, 2, 3, 4)], axis=1) / np.sum(w, axis=1)[:, None]


def sample_mass(shape, n, rng):
    grid = np.linspace(RANGE[0], RANGE[1], 20001)
    d = density(shape)(grid)
    cdf = np.concatenate([[0.0], np.cumsum(0.5 * (d[1:] + d[:-1]))])
    return np.interp(rng.uniform(0.0, 1.0, n), cdf / cdf[-1], grid)


def bkg_vector(xm, q1, q2):
    """The eight normalised moments of a background (columns 1..8 of the sums): x, x^2, x^3, x^4, q, q^2, x q,
    x^2 q, with the charge statistic q independent of the mass."""
    return np.stack([xm[:, 0], xm[:, 1], xm[:, 2], xm[:, 3], q1, q2, xm[:, 0] * q1, xm[:, 1] * q1], axis=1)


def mix_sums(sm, f, bm, n=None):
    """Sums (..., bins, N_S) of the mixture (1 - f) signal + f background, normalised to one entry.  Column 9
    (the number of entries, used only in n / (n - 1)) is the signal's unless n is given."""
    with np.errstate(divide="ignore", invalid="ignore"):
        out = np.empty_like(sm)
        out[..., 1:9] = (1.0 - f)[:, None] * sm[..., 1:9] / sm[..., 0:1] + f[:, None] * bm
        out[..., 0] = 1.0
        out[..., 9] = sm[..., 9] if n is None else n
    return out


# ----------------------------------------------------------------------------- the sideband estimate
def estimate(d, lk, pooled, m0, n_phi):
    """Background of every bin from the sidebands.  d: data per bin, arrays NL, NR, NW (entries in the left
    sideband, the right one, the window) and QL, QR, Q2L, Q2R (sums of q and q^2 in the sidebands).
    lk: signal of the model at theta = 0 per bin: sL, sW, sR (entries) and qL, qR, q2L, q2R (sums).
    pooled: the arrays are added over the phi bins of a cell first.  Returns f (bins), the background vector
    (bins, 8) and the estimated number of background entries in the window."""
    def pool(a):
        a = np.asarray(a, dtype=np.float64)
        return np.repeat(a.reshape(-1, n_phi).sum(axis=1), n_phi) if pooled else a

    NL, NR, NW, QL, QR, Q2L, Q2R = (pool(d[k]) for k in ("NL", "NR", "NW", "QL", "QR", "Q2L", "Q2R"))
    sL, sW, sR, qL, qR, q2L, q2R = (pool(lk[k]) for k in ("sL", "sW", "sR", "qL", "qR", "q2L", "q2R"))
    with np.errstate(divide="ignore", invalid="ignore"):
        lamL, lamR = sL / sW, sR / sW
        aL, aR, kL, kR = (NL - lamL * NW) / W_L, (NR - lamR * NW) / W_R, lamL / W_L, lamR / W_R
        Nb = W_W * (aL + (aR - aL) * U) / (1.0 - W_W * (kL + (kR - kL) * U))
        S = NW - Nb
        bL, bR = aL + kL * Nb, aR + kR * Nb
        bW = bL + (bR - bL) * U
        t = np.clip(np.where(bW > 0.0, (bR - bL) / (C_R - C_L) / bW, 0.0), -6.0, 6.0)
        den = NL + NR - (lamL + lamR) * S
        q1 = np.where(den > 0.0, (QL + QR - S * (qL + qR) / sW) / den, 0.0)
        q2 = np.where(den > 0.0, (Q2L + Q2R - S * (q2L + q2R) / sW) / den, 0.0)
        f = np.clip(Nb / NW, 0.0, 0.9)
    bad = ~(np.isfinite(f) & np.isfinite(t) & np.isfinite(q1) & np.isfinite(q2))
    f, t, q1, q2 = (np.where(bad, 0.0, a) for a in (f, t, q1, q2))
    q2 = np.maximum(q2, q1 * q1)
    return f, bkg_vector(line_moments(t, m0), q1, q2), np.where(bad, 0.0, Nb)


# ----------------------------------------------------------------------------- GPU passes
def chunk_bq(ch, par):
    b, m, p1, p2 = GG.chunk_entries("J", ch, par)
    q = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
    return b, m, q


def three_windows(model, theta, nb):
    """Entries and sums of q and q^2 of a model per bin in (left sideband, window, right sideband): (3, bins, 3)."""
    par = G.par4(theta)
    out = torch.zeros((3, nb, 3), dtype=torch.float64, device=GG.dev())
    with torch.no_grad():
        for ch in model["chunks"]:
            b, m, q = chunk_bq(ch, par)
            for k, (lo, hi) in enumerate((SB_L, WIN, SB_R)):
                sel = (b >= 0) & (m >= lo) & (m < hi)
                one = sel.to(torch.float64)
                qq = torch.where(sel, q, torch.zeros_like(q))
                out[k].index_add_(0, torch.where(sel, b, torch.zeros_like(b)), torch.stack([one, qq, qq * qq], dim=1))
    return out.cpu().numpy()


def all_entries(model, theta):
    """Bin and q of every binned entry of a model, whatever its mass (numpy)."""
    par, bs, qs = G.par4(theta), [], []
    with torch.no_grad():
        for ch in model["chunks"]:
            b, m, q = chunk_bq(ch, par)
            ok = b >= 0
            bs.append(b[ok].cpu().numpy())
            qs.append(q[ok].cpu().numpy())
    return np.concatenate(bs), np.concatenate(qs)


def leak_dict(w3):
    return {"sL": w3[0, :, 0], "sW": w3[1, :, 0], "sR": w3[2, :, 0], "qL": w3[0, :, 1], "qR": w3[2, :, 1],
            "q2L": w3[0, :, 2], "q2R": w3[2, :, 2]}


# ----------------------------------------------------------------------------- context
def context():
    f = GG.setup()
    pools = R.pools()
    P = {res: GG.pool_to_device(pools[res]) for res in pools}
    cfg = R.load_cfg("K")
    cells = list(f.RES["J"]["cells"])
    with open(S3_JPSI, "r", encoding="utf-8") as fh:
        s3 = json.load(fh)["central"]
    beta = np.array([float(s3[str(c)]["N2"]["bs"]) for c in cells])
    return {"f": f, "pools": pools, "P": P, "cfg": cfg, "cells": cells, "beta": beta, "nb": int(f.n_bins("J", "split")),
            "n_phi": int(f.N_PHI), "m0": float(f.RES["J"]["m"]), "used": cfg["used"]}


def calibrate(ctx):
    """Per bin, from one large kernel sample at theta = 0: the rate of binned entries per drawn pair, the mean
    of q and q^2 of all binned entries (the truth of the artificial background), the signal in the three windows."""
    pool, nb = ctx["pools"]["J"], ctx["nb"]
    idx = G3.draw_pairs(pool, N_CAL, np.random.default_rng([SEED, 7, 5]))
    sample = GG.make_model("J", ctx["P"]["J"], idx, [SEED, 7], n_rep=1)
    b, q = all_entries(sample, None)
    w3 = three_windows(sample, None, nb)
    GG.free(sample)
    n = np.bincount(b, minlength=nb).astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        q1 = np.bincount(b, weights=q, minlength=nb) / n
        q2 = np.bincount(b, weights=q * q, minlength=nb) / n
    np.savez(os.path.join(HERE, "calib.npz"), rate=n / N_CAL, q1=np.nan_to_num(q1), q2=np.nan_to_num(q2), w3=w3)


def truth(ctx, shape):
    """The true background of a shape: expected entries per bin in the three windows, f, the background vector."""
    with np.load(os.path.join(HERE, "calib.npz")) as z:
        cal = {k: z[k] for k in z.files}
    n_phi, es = ctx["n_phi"], ctx["cfg"]["expect_J"]
    cell = lambda a: np.repeat(a.reshape(-1, n_phi).sum(axis=1), n_phi)
    fn = density(shape)
    pL, pW, pR, pA = (integral(fn, *w) for w in (SB_L, WIN, SB_R, RANGE))
    with np.errstate(divide="ignore", invalid="ignore"):
        eb_w = np.nan_to_num(np.repeat(ctx["beta"], n_phi) * cell(es) * cal["rate"] / cell(cal["rate"]))
        keep = np.nan_to_num(np.repeat(ctx["beta"], n_phi) * cell(es) / (cell(cal["rate"]) * (pW / pA)))   # times 1 / n_bk
        f = np.nan_to_num(eb_w / (eb_w + es))
    bm = bkg_vector(np.tile(window_moments(fn, ctx["m0"]), (ctx["nb"], 1)), cal["q1"], cal["q2"])
    return {"eb": np.stack([eb_w * pL / pW, eb_w, eb_w * pR / pW]), "f": f, "bm": bm, "keep_times_n": keep, "cal": cal,
            "p": (pL, pW, pR, pA)}


def asimov(ctx, tr):
    """Expected inputs of the estimate: data and leak per bin."""
    es, w3, eb, cal = ctx["cfg"]["expect_J"], tr["cal"]["w3"], tr["eb"], tr["cal"]
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.nan_to_num(es[None, :, None] * w3 / w3[1, :, 0][None, :, None])        # signal expected in (L, W, R)
    d = {"NL": s[0, :, 0] + eb[0], "NR": s[2, :, 0] + eb[2], "NW": s[1, :, 0] + eb[1],
         "QL": s[0, :, 1] + eb[0] * cal["q1"], "QR": s[2, :, 1] + eb[2] * cal["q1"],
         "Q2L": s[0, :, 2] + eb[0] * cal["q2"], "Q2R": s[2, :, 2] + eb[2] * cal["q2"]}
    return d, leak_dict(w3)


# ----------------------------------------------------------------------------- configurations
def flat_j(ctx, st):
    return G.flat({"J": st}, {"J": ctx["used"]["J"]})


def sideband_term(ctx, tr, pooled, s0):
    """D V D^T in the J/psi block: the estimate's inputs moved one at a time (per bin, or per cell when pooled)."""
    d0, lk = asimov(ctx, tr)
    nb, n_phi, m0 = ctx["nb"], ctx["n_phi"], ctx["m0"]

    def stats(d):
        f, bm, _ = estimate(d, lk, pooled, m0, n_phi)
        with np.errstate(divide="ignore", invalid="ignore"):
            return flat_j(ctx, G3.stats3("J", mix_sums(s0, f, bm))[0])

    units = range(0, nb, n_phi) if pooled else range(nb)
    span = n_phi if pooled else 1
    cols, var = [], []
    for u in units:
        sl = slice(u, u + span)
        v = {"NL": d0["NL"][sl].sum(), "NR": d0["NR"][sl].sum(), "Q": (d0["Q2L"][sl] + d0["Q2R"][sl]).sum()}
        for kind, keys in (("NL", ("NL",)), ("NR", ("NR",)), ("Q", ("QL",))):
            if not v[kind] > 0.0:
                continue
            step = 0.5 * np.sqrt(v[kind])
            side = []
            for sign in (1.0, -1.0):
                d = {k: a.copy() for k, a in d0.items()}
                d[keys[0]][u] += sign * step
                side.append(stats(d))
            col = (side[0] - side[1]) / (2.0 * step)
            if np.isfinite(col).all():
                cols.append(col)
                var.append(v[kind])
    D = np.array(cols).T
    return D @ np.diag(var) @ D.T


def build_cfg(ctx, f, bm, extra=None):
    """The configuration of run_sandbox3.build_cfg with the J/psi sums replaced by the mixture."""
    cfg, used = ctx["cfg"], ctx["used"]
    n_d, prior = cfg["n_d"], cfg["prior"]
    refs, (vm, _) = [R.load_ref("ref1"), R.load_ref("ref2")], R.load_vm()
    a = []
    with np.errstate(divide="ignore", invalid="ignore"):
        for r in refs:
            s0, pm = r["sums0_J"].sum(axis=(0, 1)), r["sums_pm_J"].sum(axis=(2, 3))
            st, cov = G3.stats3("J", mix_sums(s0, f, bm))
            a.append({"Z": G3.ref_read(r, "Z", n_d["Z"]),
                      "J": {"stats": st, "cov": cov, "jac": G3.jac_from("J", mix_sums(pm, f, bm)),
                            "expect": float(n_d["J"]) * s0[:, 0] / (float(r["w_total_J"]) * float(r["n_rep_J"])) / (1.0 - f)}})
        ms = G.flat({"Z": G3.stats3("Z", vm["Z"])[0], "J": G3.stats3("J", mix_sums(vm["J"], f, bm))[0]}, used)
    C = G3.covariance3(used, a[0])
    if extra is not None:
        off = 3 * int(used["Z"].sum())
        C[off:, off:] += extra
    J, J2 = G.flat({r: a[0][r]["jac"] for r in "ZJ"}, used, 2), G.flat({r: a[1][r]["jac"] for r in "ZJ"}, used, 2)
    alg = G3.algebra(J, J2, C, prior, ms)
    return {"J": J, "C": C, "prior": prior, "err": np.sqrt(np.diag(alg["V_tot"])), "delivered": alg["delivered"], "rho": alg["rho"],
            "s0_ref": refs[0]["sums0_J"].sum(axis=(0, 1))}


def configs(ctx, shape):
    tr = truth(ctx, shape)
    c2 = build_cfg(ctx, tr["f"], tr["bm"])
    c3 = build_cfg(ctx, tr["f"], tr["bm"], sideband_term(ctx, tr, False, c2["s0_ref"]))
    c4 = build_cfg(ctx, tr["f"], tr["bm"], sideband_term(ctx, tr, True, c2["s0_ref"]))
    return tr, {"V2": c2, "V3": c3, "V4": c4}


# ----------------------------------------------------------------------------- one pseudo-experiment
def background_sums(ctx, tr, shape, seed):
    """Artificial background entries of one pseudo-experiment: window sums (bins, N_S) and the sidebands."""
    pool, nb, m0 = ctx["pools"]["J"], ctx["nb"], ctx["m0"]
    n_bk = 2 * int(ctx["cfg"]["n_d"]["J"])
    rng = np.random.default_rng(seed + [8])
    sample = GG.make_model("J", ctx["P"]["J"], G3.draw_pairs(pool, n_bk, np.random.default_rng(seed + [5])), seed, n_rep=1)
    b, q = all_entries(sample, None)
    GG.free(sample)
    p = tr["keep_times_n"][b] / n_bk
    if p.max() > 1.0:
        raise RuntimeError("not enough background candidates: keep probability {:.2f}".format(p.max()))
    keep = rng.uniform(0.0, 1.0, b.size) < p
    b, q = b[keep], q[keep]
    m = sample_mass(shape, b.size, rng)
    x = m - m0
    w = (m >= WIN[0]) & (m < WIN[1])
    cols = [np.ones(b.size), x, x * x, x ** 3, x ** 4, q, q * q, x * q, x * x * q, np.ones(b.size)]
    sums = np.stack([np.bincount(b[w], weights=c[w], minlength=nb) for c in cols], axis=1)
    side = {}
    for tag, (lo, hi) in (("L", SB_L), ("R", SB_R)):
        s = (m >= lo) & (m < hi)
        side[tag] = [np.bincount(b[s], weights=c[s], minlength=nb) for c in (np.ones(b.size), q, q * q)]
    return sums, side


def one_pe(ctx, shape, tr, cfgs, i):
    seed = [SEED, SHAPES.index(shape), i]
    cfg, used, P, nb = ctx["cfg"], ctx["used"], ctx["P"], ctx["nb"]
    zero = np.zeros(12)
    obs_z = GG.pseudo_data("Z", P["Z"], cfg["n_d"]["Z"], zero, seed + [1, 0])
    sample = GG.make_model("J", P["J"], G3.draw_pairs(ctx["pools"]["J"], cfg["n_d"]["J"], np.random.default_rng(seed + [1, 1, 5])),
                           seed + [1, 1], n_rep=1)
    sig_w, sig3 = GG.model_sums(sample, zero), three_windows(sample, zero, nb)
    GG.free(sample)
    bk_w, side = background_sums(ctx, tr, shape, seed + [3])
    models = {res: GG.model_for_pe(res, P[res], seed + [2, k]) for k, res in enumerate("ZJ")}
    lk = leak_dict(three_windows(models["J"], zero, nb))
    d = {"NL": sig3[0, :, 0] + side["L"][0], "NR": sig3[2, :, 0] + side["R"][0], "NW": sig_w[:, 0] + bk_w[:, 0],
         "QL": sig3[0, :, 1] + side["L"][1], "QR": sig3[2, :, 1] + side["R"][1],
         "Q2L": sig3[0, :, 2] + side["L"][2], "Q2R": sig3[2, :, 2] + side["R"][2]}

    def model_stats(f, bm):
        def fn(th):
            sj = GG.model_sums(models["J"], th)
            return G.flat({"Z": G3.stats3("Z", GG.model_sums(models["Z"], th))[0],
                           "J": G3.stats3("J", sj if f is None else mix_sums(sj, f, bm))[0]}, used)
        return fn

    with np.errstate(divide="ignore", invalid="ignore"):
        s_clean = G.flat({"Z": obs_z, "J": G3.stats3("J", sig_w)[0]}, used)
        s_bkg = G.flat({"Z": obs_z, "J": G3.stats3("J", sig_w + bk_w)[0]}, used)
        est = {"V3": estimate(d, lk, False, ctx["m0"], ctx["n_phi"]), "V4": estimate(d, lk, True, ctx["m0"], ctx["n_phi"])}
        plan = (("V0", s_clean, None, None, cfg), ("V1", s_bkg, None, None, cfg), ("V2", s_bkg, tr["f"], tr["bm"], cfgs["V2"]),
                ("V3", s_bkg, est["V3"][0], est["V3"][1], cfgs["V3"]), ("V4", s_bkg, est["V4"][0], est["V4"][1], cfgs["V4"]))
        out = {}
        for name, s_obs, f, bm, c in plan:
            r = G3.fit3(s_obs, model_stats(f, bm), c["J"], c["C"], c["prior"], c["err"])
            out[name] = {"theta": r["theta_hat"], "chi2": r["chi2"], "n_fits": r["n_fits"], "converged": r["converged"]}
    GG.free(*models.values())
    uj = used["J"]
    out["f_true_mean"] = float(tr["f"][uj].mean())
    out["f_hat_bin_minus_true"] = float((est["V3"][0] - tr["f"])[uj].mean())
    out["f_hat_cell_minus_true"] = float((est["V4"][0] - tr["f"])[uj].mean())
    out["n_bkg_window"] = float(bk_w[:, 0].sum())
    out["n_sig_window"] = float(sig_w[:, 0].sum())
    return out


def run_pe(shape, n):
    ctx = context()
    tr, cfgs = configs(ctx, shape)
    res, t0 = [], time.time()
    for i in range(n):
        res.append(one_pe(ctx, shape, tr, cfgs, i))
        if i in (0, 1) or (i + 1) % 10 == 0:
            print("pe", shape, i + 1, "of", n, "{:.0f} s".format(time.time() - t0), flush=True)
    out = {"scal_" + k: np.array([r[k] for r in res]) for k in res[0] if k not in VARIANTS}
    for v in VARIANTS:
        out["theta_" + v] = np.array([r[v]["theta"] for r in res])
        out["chi2_" + v] = np.array([r[v]["chi2"] for r in res])
        out["nfits_" + v] = np.array([r[v]["n_fits"] for r in res])
        out["conv_" + v] = np.array([r[v]["converged"] for r in res])
        c = ctx["cfg"] if v in ("V0", "V1") else cfgs[v]
        out["err_" + v], out["nstat_" + v] = c["err"], np.array(c["J"].shape[0])
        if v not in ("V0", "V1"):
            out["rho_" + v] = c["rho"]
    out["rho_V0"] = ctx["cfg"]["rho"]
    np.savez(os.path.join(HERE, "pe_{}.npz".format(shape)), **out)
    print("done", shape, n, "{:.0f} s".format(time.time() - t0))


# ----------------------------------------------------------------------------- known answers
def run_ka():
    with open(os.path.join(HERE, "expected_before_looking.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(EXPECT)
    rng = np.random.default_rng([SEED, 99])
    out = {}
    # KA1  the mixture of the sums equals the statistics of the pooled entries (three bins, synthetic entries)
    nb, m0 = 3, 3.0969
    ns, nk = np.array([900, 1200, 400]), np.array([100, 300, 250])

    def sums(x, q, b):
        cols = [np.ones(x.size), x, x * x, x ** 3, x ** 4, q, q * q, x * q, x * x * q, np.ones(x.size)]
        return np.stack([np.bincount(b, weights=c, minlength=nb) for c in cols], axis=1)

    bs, bk = np.repeat(np.arange(nb), ns), np.repeat(np.arange(nb), nk)
    xs, qs = 0.03 * rng.standard_normal(bs.size) - 0.004, 0.01 * rng.standard_normal(bs.size)
    xk, qk = rng.uniform(-0.147, 0.153, bk.size), 0.02 * rng.standard_normal(bk.size) + 0.001
    s_sig, s_bkg = sums(xs, qs, bs), sums(xk, qk, bk)
    pooled = G3.stats_core(s_sig + s_bkg)
    f = nk / (ns + nk)
    mixed = G3.stats_core(mix_sums(s_sig, f, s_bkg[:, 1:9] / s_bkg[:, 0:1], n=(ns + nk).astype(float)))
    out["KA1_mixture_statistics"] = float(np.max(np.abs(pooled[0] - mixed[0])))
    out["KA1_mixture_covariance"] = float(np.max(np.abs(pooled[1] - mixed[1])))
    # KA2  moments of a flat density in the window, and the straight-line moments against the general integral
    flat = window_moments(density("flat"), m0)
    out["KA2_flat_mean"] = float(abs(flat[0] - (C_W - m0)))
    out["KA2_flat_variance"] = float(abs(flat[1] - flat[0] ** 2 - W_W ** 2 / 12.0))
    out["KA2_line"] = float(np.max(np.abs(line_moments(np.array([SLOPE_LINE]), m0)[0] - window_moments(density("line"), m0))))
    # KA3  the mass sampler: shares of the three windows against the integrals
    worst = 0.0
    for shape in SHAPES:
        m = sample_mass(shape, 2000000, rng)
        tot = integral(density(shape), *RANGE)
        for lo, hi in (SB_L, WIN, SB_R):
            p = integral(density(shape), lo, hi) / tot
            worst = max(worst, abs(np.mean((m >= lo) & (m < hi)) - p) / np.sqrt(p * (1.0 - p) / m.size))
    out["KA3_sampler_largest_deviation_in_errors"] = float(worst)
    # KA4  the estimate on expected inputs returns the truth (straight-line density, leak in both sidebands)
    n_phi, nbin = 4, 8
    es, lam_l, lam_r = rng.uniform(500, 5000, nbin), rng.uniform(0.01, 0.05, nbin), rng.uniform(0.001, 0.004, nbin)
    beta, qb, q2b = rng.uniform(0.1, 0.4, nbin), 0.003 * rng.standard_normal(nbin), rng.uniform(1e-4, 4e-4, nbin)
    qs_l, qs_r = 0.002 * rng.standard_normal(nbin), 0.002 * rng.standard_normal(nbin)
    fn = density("line")
    pL, pW, pR = (integral(fn, *w) for w in (SB_L, WIN, SB_R))
    eb = beta * es
    d = {"NL": es * lam_l + eb * pL / pW, "NR": es * lam_r + eb * pR / pW, "NW": es + eb,
         "QL": es * lam_l * qs_l + eb * pL / pW * qb, "QR": es * lam_r * qs_r + eb * pR / pW * qb,
         "Q2L": es * lam_l * 3e-4 + eb * pL / pW * q2b, "Q2R": es * lam_r * 3e-4 + eb * pR / pW * q2b}
    lk = {"sL": 7.0 * es * lam_l, "sW": 7.0 * es, "sR": 7.0 * es * lam_r, "qL": 7.0 * es * lam_l * qs_l, "qR": 7.0 * es * lam_r * qs_r,
          "q2L": 7.0 * es * lam_l * 3e-4, "q2R": 7.0 * es * lam_r * 3e-4}
    f_hat, bm_hat, nb_hat = estimate(d, lk, False, m0, n_phi)
    bm_true = bkg_vector(np.tile(window_moments(fn, m0), (nbin, 1)), qb, q2b)
    out["KA4_estimate_f"] = float(np.max(np.abs(f_hat - eb / (es + eb))))
    out["KA4_estimate_vector"] = float(np.max(np.abs(bm_hat - bm_true)))
    out["KA4_estimate_entries_relative"] = float(np.max(np.abs(nb_hat / eb - 1.0)))
    # KA5  with f = 0 the mixed configuration is the present one
    ctx = context()
    zero = np.zeros(ctx["nb"])
    c0 = build_cfg(ctx, zero, np.zeros((ctx["nb"], 8)))
    out["KA5_J_relative"] = float(np.max(np.abs(c0["J"] - ctx["cfg"]["J"])) / np.max(np.abs(ctx["cfg"]["J"])))
    out["KA5_C_relative"] = float(np.max(np.abs(c0["C"] - ctx["cfg"]["C"])) / np.max(np.abs(ctx["cfg"]["C"])))
    out["KA5_err_relative"] = float(np.max(np.abs(c0["err"] / ctx["cfg"]["err"] - 1.0)))
    lim = {"KA1_mixture_statistics": 1e-12, "KA1_mixture_covariance": 1e-12, "KA2_flat_mean": 1e-12, "KA2_flat_variance": 1e-12,
           "KA2_line": 1e-12, "KA3_sampler_largest_deviation_in_errors": 4.0, "KA4_estimate_f": 1e-10, "KA4_estimate_vector": 1e-10,
           "KA4_estimate_entries_relative": 1e-10, "KA5_J_relative": 1e-9, "KA5_C_relative": 1e-9, "KA5_err_relative": 1e-9}
    out["pass"] = {k: bool(out[k] <= v) for k, v in lim.items()}
    out["all_pass"] = bool(all(out["pass"].values()))
    with open(os.path.join(HERE, "ka.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    for k in lim:
        print(k, "{:.3g}".format(out[k]), out["pass"][k])
    print("all_pass", out["all_pass"])


# ----------------------------------------------------------------------------- report
def run_report():
    names = [k + "_" + g for g in ("g0", "g1") for k in ("a", "kappa", "c", "s", "d", "eps")]
    rep = {}
    for shape in SHAPES:
        p = os.path.join(HERE, "pe_{}.npz".format(shape))
        if not os.path.exists(p):
            continue
        with np.load(p) as z:
            z = {k: z[k] for k in z.files}
        n, e0, t0 = z["theta_V0"].shape[0], z["err_V0"], z["theta_V0"]
        r = {"n": int(n), "f_true_mean": float(z["scal_f_true_mean"].mean()),
             "f_hat_bin_minus_true": [float(z["scal_f_hat_bin_minus_true"].mean()), float(z["scal_f_hat_bin_minus_true"].std(ddof=1) / np.sqrt(n))],
             "f_hat_cell_minus_true": [float(z["scal_f_hat_cell_minus_true"].mean()), float(z["scal_f_hat_cell_minus_true"].std(ddof=1) / np.sqrt(n))],
             "background_over_signal_in_window": float(z["scal_n_bkg_window"].mean() / z["scal_n_sig_window"].mean()), "variants": {}}
        for v in VARIANTS:
            th, ev = z["theta_" + v], z["err_" + v]
            sh = (th - t0) / e0
            r["variants"][v] = {"shift_mean": sh.mean(axis=0), "shift_se": sh.std(axis=0, ddof=1) / np.sqrt(n),
                                "sd_over_err": th.std(axis=0, ddof=1) / ev, "err_over_V0": ev / e0, "rho": z["rho_" + ("V0" if v == "V1" else v)],
                                "chi2_mean": float(z["chi2_" + v].mean()), "n_stat": int(z["nstat_" + v]),
                                "converged": float(z["conv_" + v].mean()), "n_fits_mean": float(z["nfits_" + v].mean())}
        rep[shape] = r
        print("\n=== {}: {} pseudo-experiments; f true {:.3f}; B/S in window {:.3f}; f_hat - f: per bin {:+.4f} ± {:.4f}, per cell {:+.4f} ± {:.4f}".format(
            shape, n, r["f_true_mean"], r["background_over_signal_in_window"], *r["f_hat_bin_minus_true"], *r["f_hat_cell_minus_true"]))
        for v in VARIANTS:
            q = r["variants"][v]
            print("{}  chi2 {:.0f} / {}  converged {:.2f}  fits {:.1f}".format(v, q["chi2_mean"], q["n_stat"], q["converged"], q["n_fits_mean"]))
            print("    shift/err0 : " + " ".join("{}={:+.2f}".format(nm, x) for nm, x in zip(names, q["shift_mean"])))
            print("    its error  : " + " ".join("{:.2f}".format(x) for x in q["shift_se"]))
            print("    err/err0   : " + " ".join("{:.2f}".format(x) for x in q["err_over_V0"]))
            print("    sd/err     : " + " ".join("{:.2f}".format(x) for x in q["sd_over_err"]))
    R.jdump(os.path.join(HERE, "report.json"), rep)


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "ka":
        run_ka()
    elif mode == "calib":
        calibrate(context())
    elif mode == "pe":
        run_pe(sys.argv[2], int(sys.argv[3]))
    elif mode == "report":
        run_report()
