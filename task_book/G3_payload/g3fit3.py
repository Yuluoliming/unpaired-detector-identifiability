# -*- coding: utf-8 -*-
"""g3fit3 -- third sandbox version of the multi-parameter fit (section 6 of the pre-registration draft as
rewritten on 2026-11-22).

A library: importing it reads nothing.  Call setup() first.  It imports g3fit.py and g3fit2.py (unchanged) for the
frozen load of studies\\FSH2\\fsh2.py, the parameter order and the binning of a pair.  Everything else is here.

What is new against g3fit2.py
a. Second statistic: the variance of the mass with divisor n - 1 (n: entries of the bin), not the sd; its rows
   of the covariance: var(variance) = (4th central moment - variance^2) / n, cov(mean, variance) = 3rd / n.
b. A model is a list of chunks made here (not by fsh2.prepare), so that every model can have its own generator
   pairs, symmetry copies and kernel draws.  One pass over a chunk gives the bin of every pair after the layer
   (bins follow theta, classes from reconstructed eta) and the ten sums per bin.
c. Two reference models; A = 1/2 (J^T C^-1 J2 + J2^T C^-1 J) + P^-1; V_stat = A^-1 F A^-1; V_m from independent
   models; V_tot = V_stat + V_m; expected centre m from a noise-free fit of S2(theta*) with S2 as the model.
d. Twelve parameters with their priors in every fit.
e. Pools: Z = the pairs of the val and test splits (six cells, exactly two muons, no cap); J/psi = fsh2's
   world, drawn in proportion to weight.
f. The fit of 6.3 (J kept, S re-evaluated, stop below 0.1 sqrt(V_tot), at most 5 fits, J recomputed once when
   the first step is beyond two prior widths).
g. Four out-of-family forms (6.7).

Vectors of statistics: used bins of the Z first, then of the J/psi, three numbers per bin (mean mass, unbiased
variance of the mass, mean Q), as g3fit.flat.
"""
import glob
import math
import os
import sys
import time

import numpy as np
from scipy import linalg as sla
from scipy import optimize as sopt
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import g3fit as G      # noqa: E402
import g3fit2 as G2    # noqa: E402

N_S = 10                                   # sums per bin: fsh2's nine and the number of entries
N_REP = {"Z": 16, "J": 300}                # kernel draws per generator pair in a model
COPIES = {"Z": 1, "J": 20}                 # draws in one block (the unit of the jackknife over draws)
PIECE = int(os.environ.get("G3FIT3_PIECE", "60000"))   # pair-draws in one chunk (one vectorised pass that stays in the cache)
N_F = 385185                               # the full-simulation pairs of world F
SMOKE = int(os.environ.get("G3FIT3_SMOKE", "1"))   # > 1: pools thinned by this stride (smoke runs only)
SIZES = {"K": {"Z": 385185 // SMOKE, "J": 145089 // SMOKE}, "S": {"Z": 38518 // SMOKE, "J": 14509 // SMOKE}}
N_MIN = 100.0 / SMOKE
CELLS_Z, CAP_PER_CELL = (4, 8, 9, 13, 14, 19), 100000
# seeds: none of them is used by fsh2, FSH1, fnd6b, fnd6c, idn_lib or the two earlier sandboxes
SEEDS = {"fsh2": 73510001, "ref1": 73511001, "ref2": 73512001, "out1": 73513001, "out2": 73514001,
         "vm": 73520000, "vm_fs": 73525000, "cut": 73530001, "pe": 73600000, "self_test": 73500001,
         "tail": 73540001, "timing": 73550001}


# ----------------------------------------------------------------------------- set-up, pools
def setup(threads=None):
    """Load fsh2 (frozen, through g3fit) and the kernel stack.  threads: torch threads of this process."""
    f = G.setup(SEEDS["fsh2"])
    if threads:
        import torch
        torch.set_num_threads(int(threads))
    f.stack()
    return f


def build_pool_z():
    """The Z pool from the shards of sim12353_muons_v1: pairs of the val (split 1) and test (split 2) parts,
    selection of studies\\ZCT1\\zct1.py (matched muons of caliber B', reco pT > 3.5, |reco eta| < 2.4, exactly
    two such muons, opposite reconstructed charge, nMuon == 2, cell from the generated pT and eta in the six
    cells, no cap).  Rows of the train split (split 0) are never read into an array.
    Returns the pool (2n muons: first muons, then second muons) with the full-simulation reconstruction and
    the mask inF of the 385,185 pairs of world F (val, first 100,000 pairs per cell, as fnd6b.build_world)."""
    f = G.fsh()
    grid = f.stack()["grid"]
    from otus_fastsim import caliber
    cols = ("event_index", "muon_index", "split", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge",
            "reco_pt", "reco_eta", "reco_phi", "reco_charge")
    acc = {k: [] for k in cols}
    for p in sorted(glob.glob(os.path.join(f.P_SIM, "part-*.npz"))):
        with np.load(p) as z:
            sel = z["split"] != 0
            rows = {k: z[k][sel] for k in cols + ("dR", "pass_dxy")}
        g = (caliber.mask_from_mapping(rows, "Bprime") & (rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4)
             & (rows["reco_charge"] != 0))
        for k in cols:
            acc[k].append(rows[k][g])
    good = {k: np.concatenate(v) for k, v in acc.items()}
    parts, info = [], {}
    for code, name in ((1, "val"), (2, "test")):
        m = good["split"] == code
        rows = {k: v[m] for k, v in good.items()}
        ev = rows["event_index"].astype(np.int64)
        order = np.lexsort((rows["muon_index"].astype(np.int64), ev))
        ev_s = ev[order]
        first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
        count = np.diff(np.r_[first, ev_s.size])
        a, b = order[first[count == 2]], order[first[count == 2] + 1]
        opp = rows["reco_charge"][a].astype(np.int64) * rows["reco_charge"][b].astype(np.int64) < 0
        a, b = a[opp], b[opp]
        cell = np.asarray(grid.assign(rows["gen_pt"][a], rows["gen_eta"][a], rows["gen_pt"][b], rows["gen_eta"][b])["cell"],
                          dtype=np.int64)
        cap = np.zeros(cell.size, dtype=bool)
        for c in CELLS_Z:
            cap[np.flatnonzero(cell == c)[:CAP_PER_CELL]] = True
        n2 = rows["nMuon"][a] == 2
        same = rows["gen_charge"][a].astype(np.int64) * rows["gen_charge"][b].astype(np.int64) >= 0
        keep = np.isin(cell, CELLS_Z) & n2 & ~same
        info[name] = {"n_pairs_all": int(a.size), "n_six_cells_two_muons": int(np.count_nonzero(np.isin(cell, CELLS_Z) & n2)),
                      "n_same_sign_generator_dropped": int(np.count_nonzero(np.isin(cell, CELLS_Z) & n2 & same))}
        if code == 1:                       # the val part must be the existing pair file, row by row
            with np.load(f.P_CZ) as z:
                cz = {k: z[k] for k in ("event_id", "gen_pt1", "gen_pt2", "gen_eta1", "gen_phi2", "gen_q1", "reco_pt2")}
            info["val_identical_to_pair_file"] = bool(
                a.size == cz["event_id"].size and np.array_equal(rows["event_index"][a], cz["event_id"])
                and np.array_equal(rows["gen_pt"][a], cz["gen_pt1"]) and np.array_equal(rows["gen_pt"][b], cz["gen_pt2"])
                and np.array_equal(rows["gen_eta"][a], cz["gen_eta1"]) and np.array_equal(rows["gen_phi"][b], cz["gen_phi2"])
                and np.array_equal(rows["gen_charge"][a].astype(np.int8), cz["gen_q1"])
                and np.array_equal(rows["reco_pt"][b], cz["reco_pt2"]))
        a, b = a[keep], b[keep]
        parts.append({"a": {k: rows[k][a] for k in cols}, "b": {k: rows[k][b] for k in cols},
                      "inF": (cap[keep] if code == 1 else np.zeros(a.size, dtype=bool)), "split": np.full(a.size, code, dtype=np.int8)})

    def two(key, dtype):
        return np.concatenate([p["a"][key] for p in parts] + [p["b"][key] for p in parts]).astype(dtype)

    pool = {"n": int(sum(p["split"].size for p in parts)), "q": two("gen_charge", np.int8), "pt": two("gen_pt", np.float32),
            "gpt": two("gen_pt", np.float64), "eta": two("gen_eta", np.float32), "phi": two("gen_phi", np.float32),
            "rpt": two("reco_pt", np.float64), "reta": two("reco_eta", np.float64), "rphi": two("reco_phi", np.float64),
            "inF": np.concatenate([p["inF"] for p in parts]), "split": np.concatenate([p["split"] for p in parts]),
            "event": np.concatenate([p["a"]["event_index"] for p in parts]).astype(np.int64)}
    return pool, info


def save_pool(path, pool):
    np.savez(path, **{k: np.asarray(v) for k, v in pool.items()})


def load_pool_z(path):
    with np.load(path) as z:
        pool = {k: z[k] for k in z.files}
    pool["n"] = int(pool["n"])
    return thin(pool)


def pool_j():
    """fsh2's J/psi world (19,914 generator pairs with weights)."""
    return thin(G.fsh().world("J"))


def thin(pool):
    """Smoke runs only: every SMOKE-th pair."""
    if SMOKE == 1:
        return pool
    n, idx = pool["n"], np.arange(0, pool["n"], SMOKE)
    out = {"n": int(idx.size)}
    for k, v in pool.items():
        if isinstance(v, np.ndarray) and v.ndim == 1 and v.size in (n, 2 * n):
            out[k] = v[idx] if v.size == n else v[np.concatenate([idx, n + idx])]
    return out


def sub_pool(pool, mask):
    """The pairs of the pool where mask is True, as a pool."""
    n, idx = pool["n"], np.flatnonzero(mask)
    out = {"n": int(idx.size)}
    for k, v in pool.items():
        if isinstance(v, np.ndarray) and v.ndim == 1 and v.size in (n, 2 * n):
            out[k] = v[idx] if v.size == n else v[np.concatenate([idx, n + idx])]
    return out


def draw_pairs(pool, n, rng):
    """n pair indices with replacement: uniform, or in proportion to the weight when the pool has weights."""
    if "w" not in pool or np.all(pool["w"] == pool["w"][0]):
        return rng.integers(0, pool["n"], int(n))
    cum = np.cumsum(pool["w"])
    return np.minimum(np.searchsorted(cum, rng.random(int(n)) * cum[-1], side="right"), pool["n"] - 1)


# ----------------------------------------------------------------------------- chunks and models
def kernel_center(w):
    """The kernel residual at u = 1/2 of every muon (float64, map included).  idn_lib.kernel_center builds the
    layer and calls its parts(), which evaluates kernel.rk_from_u at u = 1/2 twice; this calls it once with the
    same arguments (the driver's xcheck step compares the two bit for bit)."""
    import torch
    kernel = G.fsh().stack()["kernel"]
    tq, tpt, teta, tphi = (torch.as_tensor(w[k]) for k in ("q", "pt", "eta", "phi"))
    with torch.no_grad():
        c = kernel.rk_from_u(tq, tpt, teta, tphi, torch.full((w["q"].size,), 0.5, dtype=torch.float32))
    return c.numpy().astype(np.float64)


def make_chunk(res, pool, idx, seed, fullsim=False):
    """One vectorised set of pair-draws.  idx: pair indices into the pool (may repeat).  Every entry gets its own
    symmetry copy (rotation in phi, reflection of eta, for the J/psi a swap of the charges: fsh2.prepare, lines
    204 to 212) and one kernel draw.  seed: a list of integers.
    fullsim: no copy and no kernel draw; the full-simulation reconstruction of the pairs is used instead."""
    f = G.fsh()
    s, n0, n = f.stack(), pool["n"], int(idx.size)
    two = np.concatenate([idx, n0 + idx])
    w = {"n": n, "q": pool["q"][two], "pt": pool["pt"][two], "gpt": pool["gpt"][two], "eta": pool["eta"][two],
         "phi": pool["phi"][two]}
    seed = [int(v) for v in seed]
    if fullsim:
        ok = pool["rpt"][two] > 0.0
        r = np.where(ok, w["gpt"] / np.where(ok, pool["rpt"][two], 1.0) - 1.0, -2.0)
        eta_r, phi_r = pool["reta"][two], pool["rphi"][two]
    else:
        rng = np.random.default_rng(seed + [0])
        rot = np.tile(rng.uniform(0.0, 2.0 * np.pi, n), 2)
        fe = np.tile(rng.integers(0, 2, n) * 2 - 1, 2)
        w["eta"] = (w["eta"].astype(np.float64) * fe).astype(np.float32)
        w["phi"] = (np.mod(w["phi"].astype(np.float64) + rot + np.pi, 2.0 * np.pi) - np.pi).astype(np.float32)
        if f.CHARGE_SYMMETRIC[res]:
            w["q"] = (w["q"].astype(np.int64) * np.tile(rng.integers(0, 2, n) * 2 - 1, 2)).astype(np.int8)
        kd = s["L"].kernel_draw(s["kernel"], w, seed + [1])
        r, eta_r, phi_r = kd["r"], kd["eta"], kd["phi"]
    pos1 = w["q"][:n] > 0
    w.update({"r": r, "center": kernel_center(w), "cosh": np.cosh(eta_r),
              "sinh": np.sinh(eta_r), "cdphi": np.cos(phi_r[:n] - phi_r[n:]), "eta_r": eta_r, "pos1": pos1,
              "j": G2.phi_bin(np.where(pos1, phi_r[:n], phi_r[n:])), "cls": G2.pair_class(res, eta_r, pos1),
              "w": None, "sub": None, "seed": seed})
    return w


def make_model(res, pool, idx, seed, n_rep=None, groups=False, weights=None, fullsim=False):
    """A model: n_rep kernel draws of the generator pairs idx of the pool, each with a new symmetry copy.  The
    draws are held in chunks of at most PIECE pair-draws; a chunk carries the block of draws it belongs to
    (COPIES[res] draws per block) and the position of its pairs in idx ("pid").
    groups: every pair gets one of fsh2.N_JK groups (for the pair jackknife).  weights: per pair of idx."""
    n_rep = int(N_REP[res] if n_rep is None else n_rep)
    cp = min(COPIES[res], n_rep)
    seed = [int(v) for v in seed]
    sub = np.random.default_rng(seed + [9]).integers(0, G.fsh().N_JK, idx.size) if groups else None
    wts = None if weights is None else np.asarray(weights, dtype=np.float64)
    chunks, pid = [], np.tile(np.arange(idx.size), cp)
    for k in range(n_rep // cp):
        for p, lo in enumerate(range(0, pid.size, PIECE)):
            sl = pid[lo:lo + PIECE]
            ch = make_chunk(res, pool, idx[sl], seed + [k, p], fullsim)
            ch.update({"w": None if wts is None else wts[sl], "sub": None if sub is None else sub[sl], "block": k, "pid": sl})
            chunks.append(ch)
    return {"res": res, "chunks": chunks, "n_rep": (n_rep // cp) * cp, "n_blocks": n_rep // cp, "n_pairs": int(idx.size),
            "w_total": float(idx.size if weights is None else np.sum(weights))}


def chunk_entries(res, ch, par, form=None):
    """After the layer with parameters par (fsh2's form of twelve numbers): bin of every pair (-1: not used),
    mass, the two corrected pT.  form: an out-of-family change of the kernel residual applied before the layer.
    Formulas are those of fsh2.sums (lines 266 to 280) and g3fit2.model_bins."""
    f, n = G.fsh(), ch["n"]
    r = ch["r"] if form is None else form(ch)
    kap, shift, inside = f.layer_terms(ch["q"], ch["pt"], ch["eta"], ch["phi"], par)
    rp = np.where(inside, ch["center"] + kap * (r - ch["center"]) + shift, r)
    good = (r > -1.5) & (rp > -1.0)
    pt = ch["gpt"] / (1.0 + np.where(good, rp, 0.0))
    b = G2.pair_bins(res, pt, ch["eta_r"], ch["j"], ch["cls"], good)
    p1, p2 = pt[:n], pt[n:]
    e1 = np.sqrt(p1 * p1 * ch["cosh"][:n] ** 2 + f.M_MU * f.M_MU)
    e2 = np.sqrt(p2 * p2 * ch["cosh"][n:] ** 2 + f.M_MU * f.M_MU)
    m = np.sqrt(np.clip(2.0 * f.M_MU * f.M_MU + 2.0 * (e1 * e2 - p1 * p2 * (ch["cdphi"] + ch["sinh"][:n] * ch["sinh"][n:])), 0.0, None))
    return b, m, p1, p2


def chunk_sums(res, ch, par, form=None, groups=1):
    """Sums of every bin of one chunk: (groups, bins, N_S).  Columns 0 to 8 as fsh2.sums (w, w m, w m^2, w m^3,
    w m^4, w Q, w Q^2, w m Q, w m^2 Q; m from the nominal mass, pairs inside the window), column 9 the number
    of entries.  groups > 1: separately for the pair groups of the chunk."""
    f = G.fsh()
    cfg, nb = f.RES[res], f.n_bins(res, "split")
    b, m, p1, p2 = chunk_entries(res, ch, par, form)
    sel = np.flatnonzero((b >= 0) & (m >= cfg["win"][0]) & (m < cfg["win"][1]))
    x, ix = m[sel] - cfg["m"], b[sel].astype(np.int64)
    if groups > 1:
        ix = ix + ch["sub"][sel] * nb
    i1, i2 = 1.0 / p1[sel], 1.0 / p2[sel]
    qv = np.where(ch["pos1"][sel], i1 - i2, i2 - i1)
    ww = np.ones(sel.size) if ch["w"] is None else ch["w"][sel]
    out = np.empty((groups * nb, N_S))
    for i, v in enumerate((ww, ww * x, ww * x * x, ww * x ** 3, ww * x ** 4, ww * qv, ww * qv * qv, ww * x * qv, ww * x * x * qv)):
        out[:, i] = np.bincount(ix, weights=v, minlength=groups * nb)
    out[:, 9] = np.bincount(ix, minlength=groups * nb)
    return out.reshape(groups, nb, N_S)


def model_sums(model, theta, form=None, split=False):
    """Sums of a model at theta: (bins, N_S); split: (blocks of draws, pair groups, bins, N_S)."""
    par, res = G.par4(theta), model["res"]
    if split:
        n_jk = G.fsh().N_JK
        out = np.zeros((model["n_blocks"], n_jk, G.fsh().n_bins(res, "split"), N_S))
        for ch in model["chunks"]:
            out[ch["block"]] += chunk_sums(res, ch, par, form, n_jk)
        return out
    return sum(chunk_sums(res, ch, par, form)[0] for ch in model["chunks"])


def stats_core(sm):
    """From sums (..., bins, N_S): (mean of m, variance of m with divisor n - 1, mean Q) with m as it is in the
    sums (measured from the nominal mass), and the covariance of the three for one entry (..., bins, 3, 3):
        var(mean) = variance, var(variance) = c4 - variance^2, cov(mean, variance) = c3,
        cov(mean, Q), cov(variance, Q) = cov((m - mean)^2, Q), var(Q).
    n is the number of entries of the bin (column 9)."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s0, n = sm[..., 0], sm[..., 9]
        mu, m2, m3, m4 = (sm[..., i] / s0 for i in (1, 2, 3, 4))
        q1, q2, mq, m2q = (sm[..., i] / s0 for i in (5, 6, 7, 8))
        var = m2 - mu * mu
        c3 = m3 - 3.0 * mu * m2 + 2.0 * mu ** 3
        c4 = m4 - 4.0 * mu * m3 + 6.0 * mu * mu * m2 - 3.0 * mu ** 4
        cmq = mq - mu * q1
        cvq = m2q - 2.0 * mu * mq + mu * mu * q1 - var * q1
        unb = np.where(n > 1.0, var * n / (n - 1.0), np.nan)
        cov = np.empty(sm.shape[:-1] + (3, 3))
        cov[..., 0, 0], cov[..., 1, 1], cov[..., 2, 2] = var, c4 - var * var, q2 - q1 * q1
        cov[..., 0, 1] = cov[..., 1, 0] = c3
        cov[..., 0, 2] = cov[..., 2, 0] = cmq
        cov[..., 1, 2] = cov[..., 2, 1] = cvq
    return np.stack([mu, unb, q1], axis=-1), cov


def stats3(res, sm):
    """stats_core with the nominal mass of the resonance added to the mean: statistics (..., bins, 3) and the
    covariance for one entry."""
    st, cov = stats_core(sm)
    st[..., 0] += G.fsh().RES[res]["m"]
    return st, cov


def stat_vec(models, theta, used, form=None):
    """All statistics of the models {"Z": .., "J": ..} at theta on the bins of `used`."""
    return G.flat({res: stats3(res, model_sums(models[res], theta, form))[0] for res in used}, used)


def step_of(res, p):
    """fsh2's step of parameter p (0..11) for the central difference."""
    f, kind = G.fsh(), G.names()[p].split("_")[0]
    return f.STEP[kind] * f.STEP_RES[res].get(kind, 1.0)


def plus_minus(model, theta0=None, split=False):
    """Sums at theta0 +- step for each of the twelve parameters: (12, 2) + shape of model_sums."""
    t0, out = G.theta_array(theta0), []
    for p in range(12):
        side = []
        for sign in (1.0, -1.0):
            t = t0.copy()
            t[p] += sign * step_of(model["res"], p)
            side.append(model_sums(model, t, split=split))
        out.append(side)
    return np.array(out)


def jac_from(res, pm):
    """Derivatives (bins, 3, 12) from the sums (12, 2, bins, N_S) at +- step."""
    h = np.array([step_of(res, p) for p in range(12)])
    with np.errstate(divide="ignore", invalid="ignore"):
        d = (stats3(res, pm[:, 0])[0] - stats3(res, pm[:, 1])[0]) / (2.0 * h[:, None, None])
    return np.moveaxis(d, 0, -1)


# ----------------------------------------------------------------------------- reference models and configurations
def reference_model(res, pool, seed, mask=None):
    """A reference model of one resonance: every pair of the pool (where mask) once, N_REP draws, weights of the
    pool, fixed random numbers (the same call gives the same model again)."""
    idx = np.arange(pool["n"]) if mask is None else np.flatnonzero(mask)
    wts = pool["w"][idx] if "w" in pool and not np.all(pool["w"] == 1.0) else None
    return make_model(res, pool, idx, seed, groups=True, weights=wts)


def reference_arrays(model):
    return {"sums0": model_sums(model, None, split=True), "sums_pm": plus_minus(model, None, split=True),
            "n_rep": model["n_rep"], "w_total": model["w_total"], "n_pairs": model["n_pairs"]}


def ref_read(ref, res, n_d):
    """Of a stored reference: statistics and covariance per entry at zero, derivatives, expected pairs per bin
    of a sample of n_d pairs."""
    s0, pm = ref["sums0_" + res], ref["sums_pm_" + res]
    st, cov = stats3(res, s0.sum(axis=(0, 1)))
    return {"stats": st, "cov": cov, "jac": jac_from(res, pm.sum(axis=(2, 3))),
            "expect": float(n_d) * s0.sum(axis=(0, 1))[:, 0] / (float(ref["w_total_" + res]) * float(ref["n_rep_" + res]))}


def jac_dev(ref, res, by):
    """Changes of the derivatives with one group left out: by = "pairs" (fsh2's groups of pairs) or "draws"
    (the chunks of draws).  (groups, bins, 3, 12)."""
    pm = ref["sums_pm_" + res]
    tot = pm.sum(axis=(2, 3))
    base = jac_from(res, tot)
    ax = 3 if by == "pairs" else 2
    part = pm.sum(axis=(2 if by == "pairs" else 3))            # (12, 2, groups, bins, N_S)
    return np.stack([jac_from(res, tot - part[:, :, i]) - base for i in range(pm.shape[ax])])


def table(which, r1, r2):
    """The table of used bins: at least N_MIN expected pairs and a finite covariance in the first reference model
    at theta = 0 (6.1 item 4); finite derivatives in both reference models are also required."""
    used = {}
    for res in which:
        with np.errstate(invalid="ignore"):
            used[res] = ((r1[res]["expect"] >= N_MIN) & np.isfinite(r1[res]["cov"]).all(axis=(1, 2))
                         & np.isfinite(r1[res]["jac"]).all(axis=(1, 2)) & np.isfinite(r2[res]["jac"]).all(axis=(1, 2))
                         & np.isfinite(r2[res]["stats"]).all(axis=1))
    return used


def covariance3(used, per_res):
    """C for the fitted sample: per used bin the 3 x 3 covariance of one entry over the expected pairs of the
    bin.  per_res: {res: {"cov": .., "expect": ..}}.  Data-side fluctuation only."""
    blocks = []
    for res, msk in used.items():
        idx = np.flatnonzero(msk)
        c = np.zeros((3 * idx.size, 3 * idx.size))
        for a, bi in enumerate(idx):
            c[3 * a:3 * a + 3, 3 * a:3 * a + 3] = per_res[res]["cov"][bi] / per_res[res]["expect"][bi]
        blocks.append(c)
    return sla.block_diag(*blocks)


def algebra(J, J2, C, prior, model_stats=None):
    """The matrices of 6.4.  model_stats: (models, statistics), S_r(0) of independent models, for V_m.
    Raises if A is not positive definite."""
    Pinv = np.diag(1.0 / np.asarray(prior, dtype=np.float64) ** 2)
    Ci = np.linalg.inv(C)
    F = J.T @ Ci @ J
    A = 0.5 * (J.T @ Ci @ J2 + J2.T @ Ci @ J) + Pinv
    if np.min(np.linalg.eigvalsh(0.5 * (A + A.T))) <= 0.0:
        raise RuntimeError("A is not positive definite")
    Ai = np.linalg.inv(A)
    out = {"F": F, "A": A, "Ainv": Ai, "Pinv": Pinv, "V_stat": Ai @ F @ Ai.T, "V_prior": Ai @ Pinv @ Ai.T}
    if model_stats is not None:
        dev = model_stats - model_stats.mean(axis=0)
        dth = dev @ (Ai @ J.T @ Ci).T
        out["V_m"] = dth.T @ dth / (dth.shape[0] - 1.0)
        out["V_tot"] = out["V_stat"] + out["V_m"]
        out["delivered"] = np.sqrt(np.diag(out["V_tot"] + out["V_prior"]))
        out["rho"] = np.minimum(out["delivered"] / np.asarray(prior), 1.0)
    return out


def t_matrix(dev, Ci):
    """fsh2's estimate of the part of F made by the noise of J: (groups - 1) / groups sum dev^T C^-1 dev."""
    n = dev.shape[0]
    return (n - 1.0) / n * sum(d.T @ Ci @ d for d in dev)


# ----------------------------------------------------------------------------- the fit (6.3)
def fit3(S_obs, stat_fn, J, C, prior, err, max_fits=5, tol=0.1, recompute=None, exact_chi2=False):
    """theta_1 = K J^T C^-1 (S_obs - S(0)), K = (J^T C^-1 J + P^-1)^-1; then
    theta_(k+1) = theta_k + K [J^T C^-1 (S_obs - S(theta_k)) - P^-1 theta_k] with S re-evaluated and J kept.
    It stops when every parameter moved by less than tol * err (err: sqrt of the diagonal of V_tot) or after
    max_fits fits (the first step counts); then converged is False.
    recompute: called once with theta_1 when any parameter of theta_1 is beyond two prior widths; it returns
    (J, C, err) made at theta_1, which are kept from then on, and the count of fits starts again at 1.
    chi2 = (S_obs - S(theta_hat))^T C^-1 (S_obs - S(theta_hat)); S(theta_hat) is the last evaluated S moved by
    J times the last step unless exact_chi2 (then one more evaluation; both are returned).
    Statistics of S_obs that are not finite are left out (n_dropped).  prior may contain inf."""
    prior, err = np.asarray(prior, dtype=np.float64), np.asarray(err, dtype=np.float64)
    Pinv = np.diag(1.0 / prior ** 2)
    ok = np.isfinite(S_obs)

    def lin(Jm, Cm):
        cho = sla.cho_factor(Cm[np.ix_(ok, ok)])
        CiJ = sla.cho_solve(cho, Jm[ok])
        return cho, CiJ, np.linalg.inv(Jm[ok].T @ CiJ + Pinv)

    cho, CiJ, K = lin(J, C)
    theta, n_fits, moves, recomputed, evals = np.zeros(prior.size), 0, [], False, 0
    while True:
        S = stat_fn(theta)
        evals += 1
        d = (S_obs - S)[ok]
        if not np.isfinite(d).all():
            raise RuntimeError("the model has a statistic that is not finite in a used bin")
        step = K @ (CiJ.T @ d - Pinv @ theta)
        theta = theta + step
        n_fits += 1
        moves.append(float(np.max(np.abs(step) / err)))
        if n_fits == 1 and not recomputed and recompute is not None and np.any(np.abs(theta) > 2.0 * prior):
            J, C, err = recompute(theta)
            cho, CiJ, K = lin(J, C)
            recomputed, n_fits = True, 0
            continue
        if moves[-1] < tol or n_fits >= max_fits:
            break
    r = d - J[ok] @ step
    out = {"theta_hat": theta, "chi2": float(r @ sla.cho_solve(cho, r)), "n_fits": n_fits, "converged": bool(moves[-1] < tol),
           "moves": moves, "recomputed": recomputed, "n_stat": int(ok.sum()), "n_dropped": int(ok.size - ok.sum()),
           "evals": evals, "J": J, "C": C, "err": err}
    if exact_chi2:
        r2 = (S_obs - stat_fn(theta))[ok]
        out["chi2_exact"] = float(r2 @ sla.cho_solve(cho, r2))
    return out


def centre(theta_star, stat2_fn, J, C, prior, err, form_stats=None, recompute=None):
    """Expected centre m (6.4): S_obs = S2(theta*) handed to the same fit with S2 as its model, J and C of the
    first reference model.  The iteration is carried to its fixed point (moves below 1e-4 err, at most 15
    fits) so that m itself carries no stopping error.  form_stats: S_obs given directly (out-of-family).
    Returns the fit; its chi2 is exact."""
    S_obs = stat2_fn(G.theta_array(theta_star)) if form_stats is None else form_stats
    return fit3(S_obs, stat2_fn, J, C, prior, err, max_fits=15, tol=1.0e-4, recompute=recompute, exact_chi2=True)


# ----------------------------------------------------------------------------- pseudo-experiments
def pseudo_data(res, pool, n_d, theta_star, seed, form=None, fullsim_idx=None):
    """Statistics (bins, 3) of one pseudo-data sample.  Kernel world: n_d pairs drawn from the pool with
    replacement (in proportion to weight), a new symmetry copy and one kernel draw per pair, theta_star
    injected, binned as observed.  fullsim_idx: instead the full-simulation reconstruction of these pairs."""
    seed = [int(v) for v in seed]
    if fullsim_idx is None:
        sample = make_model(res, pool, draw_pairs(pool, n_d, np.random.default_rng(seed + [5])), seed, n_rep=1)
    else:
        sample = make_model(res, pool, fullsim_idx, seed, n_rep=1, fullsim=True)
    with np.errstate(divide="ignore", invalid="ignore"):
        return stats3(res, model_sums(sample, theta_star, form))[0]


def model_for_pe(res, pool, seed):
    """The model of one pseudo-experiment: as many pairs as the pool has, drawn with replacement (in proportion
    to weight; a drawn pair has weight one), N_REP draws each."""
    seed = [int(v) for v in seed]
    return make_model(res, pool, draw_pairs(pool, pool["n"], np.random.default_rng(seed + [5])), seed)


def one_pe(cfg, pools, theta_star, seed, form=None, recompute=None, exact_chi2=False, timer=None):
    """One kernel-world pseudo-experiment of configuration cfg (dict from the driver: used, J, C, prior, err,
    n_d).  seed: list of integers; data and model use different branches of it."""
    t0 = time.time()
    used = cfg["used"]
    obs = {res: pseudo_data(res, pools[res], cfg["n_d"][res], theta_star, list(seed) + [1, i], form)
           for i, res in enumerate(used)}
    t1 = time.time()
    models = {res: model_for_pe(res, pools[res], list(seed) + [2, i]) for i, res in enumerate(used)}
    t2 = time.time()
    with np.errstate(divide="ignore", invalid="ignore"):
        out = fit3(G.flat(obs, used), lambda t: stat_vec(models, t, used), cfg["J"], cfg["C"], cfg["prior"], cfg["err"],
                   recompute=recompute, exact_chi2=exact_chi2)
    if timer is not None:
        timer.append({"data_s": t1 - t0, "model_s": t2 - t1, "fit_s": time.time() - t2, "evals": out["evals"]})
    return out


# ----------------------------------------------------------------------------- out-of-family forms (6.7)
def core_halfwidth(ch):
    """Half of the central 68.27 per cent interval of (residual - centre), per |eta| group of the layer, from
    the valid muons of a chunk, and the fraction beyond three half-widths."""
    f = G.fsh()
    g = f.group4(ch["eta"])
    g2, d, ok = np.minimum(g // 2, 1), ch["r"] - ch["center"], (ch["r"] > -1.5) & (g < 4)
    hw, frac = [], []
    for k in (0, 1):
        x = d[ok & (g2 == k)]
        lo, hi = np.quantile(x, [0.5 - 0.341345, 0.5 + 0.341345])
        hw.append(0.5 * (hi - lo))
        frac.append(float(np.mean(np.abs(x) > 3.0 * hw[-1])))
    return np.array(hw), np.array(frac)


def tail_fraction(ch, hw):
    f = G.fsh()
    g = f.group4(ch["eta"])
    g2, d, ok = np.minimum(g // 2, 1), ch["r"] - ch["center"], (ch["r"] > -1.5) & (g < 4)
    return np.array([float(np.mean(np.abs(d[ok & (g2 == k)]) > 3.0 * hw[k])) for k in (0, 1)])


def make_form(kind, amp, hw=None):
    """An out-of-family change of the kernel residual r of a chunk (centre c, generator pT, phi, charge q):
    "a": r -> c + (1 + k (pT / 45 - 1)) (r - c)                     (kappa that varies with pT; amp = k)
    "b": r -> r + (q pT / 45) h (cos 2 phi + sin 2 phi)            (second harmonic; amp = h)
    "c": |r - c| beyond 3 half-widths: the excess times (1 + t)     (tails only; amp = t)
    "d": a draw beyond 3 half-widths is rejected with probability 1 - amp[group] and drawn again
         (amp: ratio of the tail fractions, full simulation over kernel, per group; only r is redrawn)
    All act on the muons the layer acts on (|eta| < 2.4), both groups with the same amplitude (a, b, c)."""
    def form(ch):
        f = G.fsh()
        r, c = ch["r"], ch["center"]
        g = f.group4(ch["eta"])
        act, g2 = (r > -1.5) & (g < 4), np.minimum(g // 2, 1)
        ptd = np.asarray(ch["pt"], dtype=np.float64)
        if kind == "a":
            new = c + (1.0 + amp * (ptd / f.PT_REF - 1.0)) * (r - c)
        elif kind == "b":
            ph = np.asarray(ch["phi"], dtype=np.float64)
            new = r + np.asarray(ch["q"], dtype=np.float64) * ptd / f.PT_REF * amp * (np.cos(2.0 * ph) + np.sin(2.0 * ph))
        elif kind == "c":
            d, lim = r - c, 3.0 * np.asarray(hw)[g2]
            ex = np.abs(d) - lim
            new = np.where(ex > 0.0, c + np.sign(d) * (lim + (1.0 + amp) * ex), r)
        elif kind == "d":
            s, lim, p_rej = f.stack(), 3.0 * np.asarray(hw)[g2], 1.0 - np.asarray(amp, dtype=np.float64)[g2]
            rng, new = np.random.default_rng(ch["seed"] + [7]), r.copy()
            todo = np.flatnonzero(act & (np.abs(r - c) > lim) & (rng.random(r.size) < p_rej))
            for it in range(8):
                if todo.size == 0:
                    break
                sub = {k: ch[k][todo] for k in ("q", "pt", "eta", "phi", "gpt")}
                rn = s["L"].kernel_draw(s["kernel"], sub, ch["seed"] + [8, it])["r"]
                new[todo] = rn
                todo = todo[(rn > -1.5) & (np.abs(rn - c[todo]) > lim[todo]) & (rng.random(todo.size) < p_rej[todo])]
        else:
            raise ValueError(kind)
        return np.where(act, new, r)
    return form


def lambda_target(nu, sd_ref):
    """lambda of 6.7: lambda_0 (non-central chi-square of nu degrees of freedom beyond the 95 per cent point of
    the central one with probability 0.90) times sd of the reference chi2 over sqrt(2 nu)."""
    crit = sps.chi2.ppf(0.95, nu)
    lam0 = sopt.brentq(lambda v: sps.ncx2.sf(crit, nu, v) - 0.90, 1.0, 5000.0)
    return lam0, lam0 * sd_ref / math.sqrt(2.0 * nu)


def lines(n):
    """The lines of 6.6 for n pulls: |mean| line, range of the count within +-1, least count within +-1.96
    (per-test probability 2.27e-5, half on each side)."""
    a = 2.27e-5 / 2.0
    return {"mean": float(sps.norm.isf(a) / math.sqrt(n)), "in1": [int(sps.binom.ppf(a, n, 0.6827)), int(sps.binom.isf(a, n, 0.6827))],
            "in196": int(sps.binom.ppf(a, n, 0.95))}


# ----------------------------------------------------------------------------- known answers on artificial statistics
def self_test(seed=None):
    """Known answers 0(a) to 0(d) of 6.6 and two more, on artificial statistics; items [got, wanted, tolerance,
    pass].  Needs no data and no setup()."""
    rng = np.random.default_rng(SEEDS["self_test"] if seed is None else seed)
    n, k, out = 120, 12, {}
    J = rng.standard_normal((n, k))
    B = rng.standard_normal((n // 3, 3, 3))
    C = sla.block_diag(*[b @ b.T / 3.0 + 0.5 * np.eye(3) for b in B])
    Ci, S0 = np.linalg.inv(C), rng.standard_normal(n)
    sig = np.exp(rng.uniform(-1.0, 1.0, k))
    th = 0.5 * sig * rng.standard_normal(k)
    one = np.ones(k)

    def linear(t):
        return S0 + J @ t

    # 0(a) linear statistics, input without fluctuation, no prior: the injected value comes back
    a = fit3(linear(th), linear, J, C, np.full(k, np.inf), one)
    d_a = float(np.max(np.abs(a["theta_hat"] - th) / np.abs(th)))
    out["0a_linear_recovery"] = [d_a, 0.0, 1e-8, bool(d_a <= 1e-8)]
    # 0(b) the same with the prior: independent parameters shrink by rho^2; in general by Sigma P^-1 theta*
    Jd = np.zeros((n, k))
    Jd[np.arange(k) * 3, np.arange(k)] = rng.uniform(0.5, 2.0, k)
    Cd = np.diag(rng.uniform(0.5, 2.0, n))
    b = fit3(Jd @ th, lambda t: Jd @ t, Jd, Cd, sig, one)
    alg = algebra(Jd, Jd, Cd, sig, np.zeros((3, n)))
    rho2 = (alg["delivered"] / sig) ** 2
    d_b = float(np.max(np.abs((th - b["theta_hat"]) / th - rho2)))
    out["0b_shrinkage_is_rho_squared"] = [d_b, 0.0, 1e-8, bool(d_b <= 1e-8)]
    b2 = fit3(linear(th), linear, J, C, sig, one)
    Sig = np.linalg.inv(J.T @ Ci @ J + np.diag(1.0 / sig ** 2))
    d_b2 = float(np.max(np.abs((th - b2["theta_hat"]) - Sig @ (th / sig ** 2)) / np.abs(th)))
    out["0b_shrinkage_correlated"] = [d_b2, 0.0, 1e-8, bool(d_b2 <= 1e-8)]
    alg2 = algebra(J, J, C, sig, np.zeros((3, n)))
    d_b3 = float(np.max(np.abs(alg2["delivered"] / np.sqrt(np.diag(Sig)) - 1.0)))
    out["0b_delivered_error_is_posterior_error_without_noise"] = [d_b3, 0.0, 1e-8, bool(d_b3 <= 1e-8)]
    # 0(c) a known quadratic term, J kept: converged within 5 fits; the fixed point equals the root of
    # J^T C^-1 (S_obs - S(theta)) = P^-1 theta found by another routine
    H = 0.02 * rng.standard_normal((n, k, k))
    H = H + H.transpose(0, 2, 1)

    def quad(t):
        return S0 + J @ t + 0.5 * np.einsum("ijk,j,k->i", H, t, t)

    err = np.sqrt(np.diag(Sig))
    obs = quad(th)
    c5 = fit3(obs, quad, J, C, sig, err)
    cm = centre(th, quad, J, C, sig, err)
    root = sopt.root(lambda t: J.T @ Ci @ (obs - quad(t)) - t / sig ** 2, np.zeros(k), tol=1e-14)
    d_c = float(np.max(np.abs(cm["theta_hat"] - root.x) / err))
    d_c5 = float(np.max(np.abs(c5["theta_hat"] - root.x) / err))
    out["0c_converged_within_5_fits"] = [float(c5["n_fits"]), 5.0, None,
                                         bool(c5["converged"] and 1 < c5["n_fits"] <= 5 and c5["moves"][0] > 0.1)]
    out["0c_fixed_point_equals_root"] = [d_c, 0.0, 1e-6, bool(root.success and d_c <= 1e-6)]
    out["0c_distance_of_the_fit_stopped_at_0.1 (reported, not judged against 1e-6)"] = [d_c5, 0.0, 0.1, bool(d_c5 <= 0.1)]
    # 0(d) two independent samples: statistics are bin means of n_m entries; V_m of 200 models against the algebra
    n_d, n_m, sd = 400, 900, rng.uniform(0.5, 2.0, n)
    Cs, Cm = np.diag(sd ** 2 / n_d), np.diag(sd ** 2 / n_m)
    J2 = J + 0.0
    ms = np.array([rng.standard_normal((n_m, n)).mean(axis=0) * sd + S0 for _ in range(200)])
    al = algebra(J, J2, Cs, sig, ms)
    Gm = al["Ainv"] @ J.T @ np.linalg.inv(Cs)
    want = np.diag(Gm @ Cm @ Gm.T)
    d_d = float(np.max(np.abs(np.diag(al["V_m"]) / want - 1.0)))
    out["0d_V_m_of_200_models"] = [d_d, 0.0, 0.30, bool(d_d <= 0.30)]
    # beyond 6.6: the whole chain with noisy J and J2, a model of its own per pseudo-experiment, fixed truth:
    # pull against m with sqrt(V_tot): mean 0, width 1
    Jt = J
    nJ = 0.05
    J1n, J2n = Jt + nJ * rng.standard_normal((n, k)), Jt + nJ * rng.standard_normal((n, k))
    al = algebra(J1n, J2n, Cs, sig, ms)
    e_tot = np.sqrt(np.diag(al["V_tot"]))

    def true_stat(t):
        return S0 + Jt @ t

    m_c = centre(th, true_stat, J1n, Cs, sig, e_tot)["theta_hat"]
    pulls, n_pe = [], 1500
    for _ in range(n_pe):
        noise_m = rng.standard_normal(n) * sd / math.sqrt(n_m)
        o = true_stat(th) + rng.standard_normal(n) * sd / math.sqrt(n_d)
        pulls.append((fit3(o, lambda t: true_stat(t) + noise_m, J1n, Cs, sig, e_tot)["theta_hat"] - m_c) / e_tot)
    pulls = np.array(pulls)
    d_mean, d_sd = float(np.max(np.abs(pulls.mean(axis=0)))), float(np.max(np.abs(pulls.std(axis=0, ddof=1) - 1.0)))
    out["extra_pull_mean_with_noisy_J (line 4.24 / sqrt(1500))"] = [d_mean, 0.0, 0.11, bool(d_mean <= 0.11)]
    out["extra_pull_width_with_noisy_J"] = [d_sd, 0.0, 0.08, bool(d_sd <= 0.08)]
    # the variance statistic: unbiased for small n and a skewed shape; its rows of C
    nb, ne = 200000, 30
    x = rng.gamma(2.0, 1.0, (nb, ne))
    sm = np.zeros((nb, N_S))
    qq = rng.standard_normal((nb, ne)) + 0.3 * x
    for i, v in enumerate((np.ones_like(x), x, x * x, x ** 3, x ** 4, qq, qq * qq, x * qq, x * x * qq)):
        sm[:, i] = v.sum(axis=1)
    sm[:, 9] = ne
    st = stats_core(sm)[0]
    d_v = float(abs(st[:, 1].mean() / 2.0 - 1.0))
    se_v = float(st[:, 1].std() / 2.0 / math.sqrt(nb))
    out["variance_statistic_unbiased (n = 30, gamma shape)"] = [d_v, 0.0, 4.0 * se_v, bool(d_v <= 4.0 * se_v)]
    c3, c4 = 4.0, 24.0                 # gamma(2, 1): variance 2, third central moment 4, fourth 24
    v_exact = (c4 - 4.0 * (ne - 3.0) / (ne - 1.0)) / ne
    d_vv = float(abs(st[:, 1].var() / v_exact - 1.0))
    out["variance_of_the_variance_statistic (exact small-n form)"] = [d_vv, 0.0, 0.06, bool(d_vv <= 0.06)]
    d_vv2 = float(abs(((c4 - 4.0) / ne) / v_exact - 1.0))
    out["row_of_C_against_exact_at_n_30 (reported: the row written in 6.1 is the large-n form)"] = [d_vv2, 0.0, 0.10, bool(d_vv2 <= 0.10)]
    d_cv = float(abs(np.cov(st[:, 0], st[:, 1])[0, 1] / (c3 / ne) - 1.0))
    out["covariance_of_mean_and_variance"] = [d_cv, 0.0, 0.06, bool(d_cv <= 0.06)]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out
