# -*- coding: utf-8 -*-
"""FSH1 driver -- Fisher forecast of the correction layer from Z and J/psi together (no fit to data).

Run only as: "<PY>" -B "<OUT>\\fsh1.py" --step <S1 | smoke | S2_Z | S2_J | S2_Y | S3>
Reads the generator-level pairs (Z of world F, J/psi and Upsilon(1S) pseudo samples), the installed kernel
and layer, idn_lib.py, the frozen FND6b module, and the numbers of data events recorded by FND5p.
Writes S1_checks.json, S2_smoke.json, S2_Z.json, S2_J.json, S2_Y.json, S3_fisher.json and the closing block
next to itself.

Model.  Residual r = pT_gen / pT_reco - 1 of a muon of charge q in |eta| group g:
    r' = center + (1 + kappa_g) (r - center) + (q pT / 45) (c_g cos phi + s_g sin phi + d_g) + a_g - eps_g / pT
(the installed layer plus the energy-loss term eps, in GeV).  Parameters: six per |eta| group.
Observables.  Pairs are binned by (cell, phi bin of the positive muon); in every bin three statistics of the
pairs inside a mass window: the mean mass, the standard deviation of the mass, and the mean of
Q = 1/pT(+) - 1/pT(-).  The bins hold different pairs, so the covariance is block-diagonal and follows from
the moments in the bin (delta method), scaled to the number of data events.
"""
import math
import os
import sys
import time

import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
P_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))

import taskkit as T  # noqa: E402

P_REPO = os.path.join(ROOT, "otus_fastsim", "repo")
P_SRC = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src")
P_CLO = os.path.join(ROOT, "studies", "otus_fastsim", "closure")
P_LIB = os.path.join(ROOT, "task_book", "idn", "idn_lib.py")
P_F6B = os.path.join(ROOT, "_audit", "FND6b", "fnd6b.py")
P_CZ = os.path.join(P_CLO, "cz_pseudo_val.npz")
P_SIM = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
P_PSJ = os.path.join(P_CLO, "conia_pseudo_jpsi.npz")
P_PSY = os.path.join(P_CLO, "conia_pseudo_ups1s.npz")
P_DZ = os.path.join(ROOT, "_audit", "FND5p", "S2_z.json")
P_DJ = os.path.join(ROOT, "_audit", "FND5p", "S3_jpsi.json")

P_INPUTS = (
    ("LIB", P_LIB, "9d35d79eea5aba3c1c1b17df62f8a9a5664ced3ef216d9578b43f50e48452bad"),
    ("F6B", P_F6B, "c5f2dd93ea8ae633b8dfe01edf0abafde5e09b7c51c8ba384e6c7f0f469bf584"),
    ("KMOD", os.path.join(P_SRC, "otus_fastsim", "models", "b0s_contwidth.py"),
     "21ea9a809f9a038589e53c706d8fe995074f5c855ec28ba797196939ab3481f2"),
    ("KNPZ", os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"),
     "edcf095c49ea6a1cfd1e5335980155f8f3df2412f86397da728cab4056e8b5aa"),
    ("KJSON", os.path.join(r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.json"),
     "6e028f748b9dbedc0af720eeaca7b4642b4aa6202aaae63cba30ef73cc3693de"),
    ("CMOD", os.path.join(P_SRC, "otus_fastsim", "models", "b0s_correction.py"),
     "63f3c2dc19ef94400b263b1a0b75b208e30cc53c07b0091dd4fbaec62a8f09c1"),
    ("CELLPY", os.path.join(P_SRC, "otus_fastsim", "anchors", "cells.py"),
     "d5261609f9e50bd586e880c5df12d475aaeb53bb934a99da5090a96059e113fc"),
    ("CZ", P_CZ, "30121b7cdedf2fabd26f31b75a8fd4fc2b684e0243194d9af5a4e11538bde327"),
    ("SIM", os.path.join(P_SIM, "manifest.json"), "85e623cde8d5ea22e0433d28fcaed90d469db259c26255d58fff32e2877eb323"),
    ("PSJ", P_PSJ, "6d962c8a87fd5e3b02e63fbd2725400db858c27632cb38e1bce44074f0d6732e"),
    ("PSY", P_PSY, "cab9db832c4bcd6af673235e70c75128bf284ee412463a5e11c272a5629d022b"),
    ("DZ", P_DZ, "e98a453409becc226c8258d29dc619e4d6b2c0aac22717551f0df3fc51f2f109"),
    ("DJ", P_DJ, "0f9c3a4147c852b623e6d74bc2c2fd6193cc6645970b3beada640e1d971c93ef"),
)

TASK = T.Task("FSH1", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
P_S2 = {k: TASK.path("S2_{}.json".format(k)) for k in ("Z", "J", "Y")}
P_S3 = TASK.path("S3_fisher.json")

# ----------------------------------------------------------------------------- frozen choices
TRIAL = os.environ.get("FSH1_TRIAL_SEED")        # set only in a trial run; a formal run has no such variable
SEED = 40266001 if TRIAL is None else int(TRIAL)
M_MU = 0.1056583745
PT_REF = 45.0
EDGES4 = (0.0, 0.6, 1.2, 1.8, 2.4)               # the four |eta| groups; two groups merge (0, 1) and (2, 3)
NAMES = ("a", "kappa", "c", "s", "d", "eps")
N_PHI = 12
N_MIN = 100.0                                    # a bin with fewer expected data pairs is not used
STEP = {"a": 1.0e-4, "kappa": 2.0e-2, "c": 2.0e-4, "s": 2.0e-4, "d": 2.0e-4, "eps": 1.0e-3}
# c, s, d act in proportion to pT / 45: at the pT of the J/psi the nominal steps move the mass by less than the
# width of a histogram-free window crossing can resolve, so their steps are ten times larger there
STEP_RES = {"Z": {}, "J": {"c": 10.0, "s": 10.0, "d": 10.0}, "Y": {}}
# resonance: nominal mass, window of the statistics, mass range of the recorded numbers of data events,
# cells, draws per pair
RES = {
    "Z": {"m": 91.1876, "win": (81.0, 101.0), "rng": (70.0, 110.0), "cells": (4, 8, 9, 13, 14, 19), "n_rep": 16},
    "J": {"m": 3.0969, "win": (2.95, 3.25), "rng": (2.95, 3.25),
          "cells": (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18), "n_rep": 300},
    "Y": {"m": 9.4603, "win": (9.06, 9.86), "rng": (9.06, 9.86),
          "cells": (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18), "n_rep": 300},
}
# priors (pre-registration draft, section 4; eps is a proposal of this task): one sigma, per group of four
PRIOR = {"a": (2.0e-3,) * 4, "kappa": (0.15,) * 4, "c": (2.0e-3, 2.0e-3, 8.0e-3, 8.0e-3),
         "s": (2.0e-3, 2.0e-3, 8.0e-3, 8.0e-3), "d": (2.0e-3, 2.0e-3, 8.0e-3, 8.0e-3), "eps": (3.0e-3,) * 4}
PRIOR_SCALES = (0.5, 1.0, 2.0)
FLOOR_PEAK = (0.0, 1.0e-4, 3.0e-4, 1.0e-3)       # J/psi only, relative, common to the phi bins of a cell
FLOOR_WIDTH = (0.0, 0.01, 0.03, 0.05, 0.10)
BASE_FLOOR = (3.0e-4, 0.03)
PT_TARGETS = (100.0, 200.0, 500.0, 1000.0)       # above 200 GeV: outside the range of the kernel
RHO_DATA, RHO_PRIOR = 0.5, 0.9
# single-parameter errors of FND6b at the size of world F (first read 2026-11-17, lines 30 to 32)
FND6B = {"a_all": 7.25e-5, "kappa_all": 1.13e-2, "c_all": 1.00e-4, "c_bar": 1.45e-4}
BAND = (0.5, 2.0)
N_Z, N_Z_WORLD = 385185, 438168
STACK = {}


def stack():
    if not STACK:
        sys.path.insert(0, P_SRC)
        sha = {row[0]: row[2] for row in P_INPUTS}
        lib = T.load_frozen("idn_lib", P_LIB, sha["LIB"])
        mod_f = T.load_frozen("fnd6b_mod", P_F6B, sha["F6B"])
        from otus_fastsim.anchors import cells as grid_mod
        from otus_fastsim.models.b0s_contwidth import from_artifacts
        from otus_fastsim.models import b0s_correction as mc_mod
        STACK.update({"L": lib, "F": mod_f, "grid": grid_mod, "MC": mc_mod, "kernel": from_artifacts().eval()})
    return STACK


# ----------------------------------------------------------------------------- worlds
def world_z(stride):
    s = stack()
    with np.load(P_CZ) as z:
        cz = {k: z[k] for k in z.files}
    nmu = s["F"].nmuon_by_event(P_SIM, int(cz["event_id"].max()) + 1)[cz["event_id"].astype(np.int64)]
    w = s["L"].world_f(s["F"], cz, nmu, s["grid"], stride)
    w["w"] = np.ones(w["n"])
    return w


def world_onia(path, stride):
    """Generator pairs of a pseudo sample with both muons inside the range of the kernel."""
    with np.load(path) as z:
        d = {k: np.asarray(z[k], dtype=np.float64) for k in z.files if k.startswith("gen_") or k == "weight"}
    ok = d["gen_q1"] * d["gen_q2"] < 0
    for i in ("1", "2"):
        ok &= (d["gen_pt" + i] >= EDGES_PT[0]) & (d["gen_pt" + i] < EDGES_PT[1]) & (np.abs(d["gen_eta" + i]) < EDGES4[-1])
    idx = np.flatnonzero(ok)[::stride]
    w = {"n": int(idx.size), "n_file": int(ok.size), "w": d["weight"][idx]}
    for k in ("q", "pt", "eta", "phi"):
        a = np.concatenate([d["gen_" + k + "1"][idx], d["gen_" + k + "2"][idx]])
        w[k] = a.astype(np.int8) if k == "q" else a.astype(np.float32)
    w["gpt"] = np.concatenate([d["gen_pt1"][idx], d["gen_pt2"][idx]])
    return w


EDGES_PT = (3.5, 200.0)


def world(res, stride=1):
    return world_z(stride) if res == "Z" else world_onia(P_PSJ if res == "J" else P_PSY, stride)


# ----------------------------------------------------------------------------- the model
def group4(eta):
    """|eta| group 0..3 of a muon; 4 beyond the last edge (not corrected)."""
    return np.searchsorted(np.asarray(EDGES4[1:]), np.abs(np.asarray(eta, dtype=np.float64)), side="right")


def par_zero():
    return {k: np.zeros(4) for k in NAMES}


def layer_terms(q, pt, eta, phi, par):
    """(1 + kappa, shift, inside) of every muon: r' = center + (1 + kappa) (r - center) + shift where inside."""
    g = group4(eta)

    def pick(name):
        return np.concatenate([np.asarray(par[name], dtype=np.float64), [0.0]])[g]

    ptd = np.asarray(pt, dtype=np.float64)
    x = np.asarray(q, dtype=np.float64) * ptd / PT_REF
    ph = np.asarray(phi, dtype=np.float64)
    shift = x * (pick("c") * np.cos(ph) + pick("s") * np.sin(ph) + pick("d")) + pick("a") - pick("eps") / ptd
    return 1.0 + pick("kappa"), shift, g < 4


def corrected(r, center, q, pt, eta, phi, par):
    """The formula of the docstring; par: {name: four values}."""
    kap, shift, inside = layer_terms(q, pt, eta, phi, par)
    return np.where(inside, center + kap * (r - center) + shift, r)


def prepare(res, w, n_rep, seed):
    """Everything that does not depend on the parameters: the kernel draws, the bin of every pair, and the
    group of every pair for the noise of the derivatives.
    Every draw uses a copy of the generator pairs under symmetries of the production: a rotation of the pair in
    phi (uniform), a reflection eta -> -eta (probability 1/2), and for the quarkonia a swap of the two charges
    (probability 1/2).  The detector model is applied after the copy, so its phi and eta structure is kept."""
    s, cfg, n = stack(), RES[res], w["n"]
    cells = np.asarray(cfg["cells"])
    pre = {"draws": [], "n_bad_kernel": 0, "sub": np.random.default_rng(SEED_JK).integers(0, N_JK, n)}
    for k in range(n_rep):
        rng = np.random.default_rng(SEED_SYM + k)
        rot = np.tile(rng.uniform(0.0, 2.0 * np.pi, n), 2)
        fe = np.tile(rng.integers(0, 2, n) * 2 - 1, 2)
        fq = np.tile(rng.integers(0, 2, n) * 2 - 1, 2) if CHARGE_SYMMETRIC[res] else np.ones(2 * n, dtype=np.int64)
        wk = dict(w)
        wk["eta"] = (w["eta"].astype(np.float64) * fe).astype(np.float32)
        wk["phi"] = (np.mod(w["phi"].astype(np.float64) + rot + np.pi, 2.0 * np.pi) - np.pi).astype(np.float32)
        wk["q"] = (w["q"].astype(np.int64) * fq).astype(np.int8)
        pos1 = wk["q"][:n] > 0
        kd = s["L"].kernel_draw(s["kernel"], wk, seed + k)
        good = kd["r"] > -1.5
        pt0 = w["gpt"] / (1.0 + np.where(good, kd["r"], 0.0))
        cell = np.asarray(s["grid"].assign(pt0[:n], kd["eta"][:n], pt0[n:], kd["eta"][n:])["cell"], dtype=np.int64)
        row = np.searchsorted(cells, cell)
        row = np.where((row < cells.size) & (cells[np.minimum(row, cells.size - 1)] == cell), row, -1)
        phi_p = np.where(pos1, kd["phi"][:n], kd["phi"][n:])
        j = np.clip(np.floor((phi_p + np.pi) / (2.0 * np.pi / N_PHI)).astype(np.int64), 0, N_PHI - 1)
        ok = good[:n] & good[n:] & (row >= 0)
        pre["n_bad_kernel"] += int(np.count_nonzero(~(good[:n] & good[n:])))
        pre["draws"].append({"r": kd["r"], "ch": np.cosh(kd["eta"]), "sh": np.sinh(kd["eta"]),
                             "cdphi": np.cos(kd["phi"][:n] - kd["phi"][n:]),
                             "bin": np.where(ok, row * N_PHI + j, -1).astype(np.int32),
                             "q": wk["q"], "eta": wk["eta"], "phi": wk["phi"], "pos1": pos1,
                             "center": s["L"].kernel_center(s["MC"], s["kernel"], wk)})
    return pre


N_SUM = 9      # sums per bin: w, w m, w m^2, w m^3, w m^4, w Q, w Q^2, w m Q, w m^2 Q  (m measured from the nominal mass)
N_JK = 16      # groups of pairs; the derivatives are recomputed with each group left out, which gives their noise
SEED_JK = 40266900
# The estimate of the noise contribution has 15 degrees of freedom, so it is uncertain by about 40 per cent.
# Twice the estimate is taken off: a direction that is pure noise is then not read as seen by the data.
NOISE_FACTOR = 2.0
SEED_SYM = 40266950
CHARGE_SYMMETRIC = {"Z": False, "J": True, "Y": True}   # Z production is not symmetric under a swap of the charges
ARR_KEYS = ("jac", "jac_dev", "cov_pair", "stats", "weight_bin", "weight_cell_range")


def sums(res, w, pre, par):
    """The sums of every bin under the parameters par, added over the draws, separately for the N_JK groups of
    pairs: array (N_JK, bins, N_SUM).  Also the weight per cell inside the mass range of the recorded numbers
    of data events, and the number of invalid pairs."""
    cfg, n = RES[res], w["n"]
    nb = len(cfg["cells"]) * N_PHI
    out, tot, bad = np.zeros((N_JK * nb, N_SUM)), np.zeros(len(cfg["cells"])), 0
    for d in pre["draws"]:
        kap, shift, inside = layer_terms(d["q"], w["pt"], d["eta"], d["phi"], par)   # pt as float32, as the installed layer
        rp = np.where(inside, d["center"] + kap * (d["r"] - d["center"]) + shift, d["r"])
        good = rp > -1.0
        pt = w["gpt"] / (1.0 + np.where(good, rp, 0.0))
        p1, p2 = pt[:n], pt[n:]
        e1 = np.sqrt(p1 * p1 * d["ch"][:n] ** 2 + M_MU * M_MU)
        e2 = np.sqrt(p2 * p2 * d["ch"][n:] ** 2 + M_MU * M_MU)
        m = np.sqrt(np.clip(2.0 * M_MU * M_MU + 2.0 * (e1 * e2 - p1 * p2 * (d["cdphi"] + d["sh"][:n] * d["sh"][n:])), 0.0, None))
        ok = (d["bin"] >= 0) & good[:n] & good[n:]
        bad += int(np.count_nonzero((d["bin"] >= 0) & ~(good[:n] & good[n:])))
        in_rng = ok & (m >= cfg["rng"][0]) & (m < cfg["rng"][1])
        tot += np.bincount(d["bin"][in_rng] // N_PHI, weights=w["w"][in_rng], minlength=tot.size)
        sel = ok & (m >= cfg["win"][0]) & (m < cfg["win"][1])
        b, ww, x = pre["sub"][sel] * nb + d["bin"][sel], w["w"][sel], m[sel] - cfg["m"]
        qv = np.where(d["pos1"][sel], 1.0 / p1[sel] - 1.0 / p2[sel], 1.0 / p2[sel] - 1.0 / p1[sel])
        for i, v in enumerate((ww, ww * x, ww * x * x, ww * x ** 3, ww * x ** 4, ww * qv, ww * qv * qv, ww * x * qv,
                               ww * x * x * qv)):
            out[:, i] += np.bincount(b, weights=v, minlength=N_JK * nb)
    return out.reshape(N_JK, nb, N_SUM), tot, bad


def stats_of(sm, m_nom):
    """Per bin: (mean mass, sd of the mass, mean Q) and the covariance of the three for one pair."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s0 = sm[:, 0]
        mu, m2, m3, m4 = (sm[:, i] / s0 for i in (1, 2, 3, 4))
        q1, q2, mq, m2q = (sm[:, i] / s0 for i in (5, 6, 7, 8))
        var = m2 - mu * mu
        sd = np.sqrt(var)
        c3 = m3 - 3.0 * mu * m2 + 2.0 * mu ** 3
        c4 = m4 - 4.0 * mu * m3 + 6.0 * mu * mu * m2 - 3.0 * mu ** 4
        cmq = mq - mu * q1
        cvq = m2q - 2.0 * mu * mq + mu * mu * q1 - var * q1
        cov = np.empty((sm.shape[0], 3, 3))
        cov[:, 0, 0], cov[:, 1, 1], cov[:, 2, 2] = var, (c4 - var * var) / (4.0 * var), q2 - q1 * q1
        cov[:, 0, 1] = cov[:, 1, 0] = c3 / (2.0 * sd)
        cov[:, 0, 2] = cov[:, 2, 0] = cmq
        cov[:, 1, 2] = cov[:, 2, 1] = cvq / (2.0 * sd)
    return np.stack([mu + m_nom, sd, q1], axis=1), cov


def one_par(name, g, value):
    p = par_zero()
    p[name][g] = value
    return p


def jacobian(res, w, pre, scale=1.0, groups=range(4)):
    """d(statistics) / d(parameter) of every bin: array (bins, 3, 24), central differences with the same draws;
    and the change of each derivative when one group of pairs is left out: array (N_JK, bins, 3, 24)."""
    m_nom = RES[res]["m"]
    nb = len(RES[res]["cells"]) * N_PHI
    jac, dev, bad = np.zeros((nb, 3, 4 * len(NAMES))), np.zeros((N_JK, nb, 3, 4 * len(NAMES))), 0
    for g in groups:
        for k, name in enumerate(NAMES):
            h, p = STEP[name] * STEP_RES[res].get(name, 1.0) * scale, g * len(NAMES) + k
            sp, _, b1 = sums(res, w, pre, one_par(name, g, +h))
            sn, _, b2 = sums(res, w, pre, one_par(name, g, -h))
            tp, tn = sp.sum(axis=0), sn.sum(axis=0)
            jac[:, :, p] = (stats_of(tp, m_nom)[0] - stats_of(tn, m_nom)[0]) / (2.0 * h)
            for i in range(N_JK):
                dev[i, :, :, p] = (stats_of(tp - sp[i], m_nom)[0] - stats_of(tn - sn[i], m_nom)[0]) / (2.0 * h) - jac[:, :, p]
            bad = max(bad, b1, b2)
    return jac, dev, bad


def run_resonance(res, stride, n_rep, full):
    """Baseline statistics, covariance per pair, weights, and the Jacobian of one resonance."""
    t0 = time.time()
    w = world(res, stride)
    pre = prepare(res, w, n_rep, SEED + {"Z": 0, "J": 10000, "Y": 20000}[res])
    s0, tot, bad0 = sums(res, w, pre, par_zero())
    s0 = s0.sum(axis=0)
    st, cov = stats_of(s0, RES[res]["m"])
    jac, dev, bad = jacobian(res, w, pre)
    out = {"res": res, "n_pairs": int(w["n"]), "n_rep": int(n_rep), "stride": int(stride), "seed": int(SEED),
           "trial": TRIAL is not None, "cells": list(RES[res]["cells"]), "weight_bin": s0[:, 0] / n_rep,
           "weight_cell_range": tot / n_rep, "stats": st, "cov_pair": cov, "jac": jac, "jac_dev": dev,
           "n_bad_kernel": int(pre["n_bad_kernel"]), "n_invalid_max": int(max(bad, bad0)),
           "n_eff_pairs": float(w["w"].sum() ** 2 / (w["w"] ** 2).sum())}
    fin = np.isfinite(jac).all(axis=(1, 2)) & np.isfinite(st).all(axis=1) & np.isfinite(cov).all(axis=(1, 2))
    if full:      # linearity: the information on each parameter of group 0 with steps twice as large over the nominal one
        j2 = jacobian(res, w, pre, scale=2.0, groups=(0,))[0][:, :, :len(NAMES)]
        use = fin & np.isfinite(j2).all(axis=(1, 2))
        cinv = np.linalg.inv(cov[use]) * s0[use, 0][:, None, None]

        def info(j):
            return np.einsum("bi,bij,bj->", j, cinv, j)

        out["linearity"] = {name: float(info(j2[use][:, :, k]) / info(jac[use][:, :, k])) for k, name in enumerate(NAMES)}
    d_cols = [g * len(NAMES) + NAMES.index("d") for g in range(4)]
    a_cols = [g * len(NAMES) + NAMES.index("a") for g in range(4)]
    out["check_dq_dd"] = float(np.median(jac[fin][:, 2, d_cols].sum(axis=1)) / (2.0 / PT_REF))        # 1 without the window
    out["check_dmean_da"] = float(np.median(jac[fin][:, 0, a_cols].sum(axis=1) / (-st[fin][:, 0])))  # below 1: the window is fixed
    out["wall_s"] = time.time() - t0
    return out


# ----------------------------------------------------------------------------- Fisher matrix
def arr(x):
    """A float array; a value stored as null in a JSON file becomes nan."""
    return np.array(x, dtype=np.float64)


def merge_matrix(groups):
    """24 columns (four groups) to 6 * groups columns."""
    m = np.zeros((4 * len(NAMES), groups * len(NAMES)))
    for g in range(4):
        for k in range(len(NAMES)):
            m[g * len(NAMES) + k, (g if groups == 4 else g // 2) * len(NAMES) + k] = 1.0
    return m


def prior_sigma(groups, scale=1.0):
    return np.array([PRIOR[name][g if groups == 4 else 2 * g] * scale for g in range(groups) for name in NAMES])


def par_names(groups):
    return ["{}_g{}".format(name, g) for g in range(groups) for name in NAMES]


def fisher(block, n_cell, groups, use_q, floor=(0.0, 0.0), inflate=None, debias=True, cfac=NOISE_FACTOR):
    """Fisher matrix of one resonance.  block: output of run_resonance; n_cell: data pairs per cell (inside the
    mass range); floor: relative floors of the mean and of the sd, common to the bins of a cell; inflate: factor
    on the statistical covariance per cell (background).
    The derivatives come from a finite sample, and their noise adds to J^T C^-1 J.  With debias the expected
    addition is taken off: it is (N_JK - 1) / N_JK times the sum over the groups of the same quadratic form of
    the leave-one-out changes of the derivatives; cfac times it is taken off.
    Returns (matrix, number of bins used, matrix without the subtraction, the noise contribution)."""
    mm = merge_matrix(groups)
    stackj = (arr(block["jac"]) @ mm)[None]
    if debias and block.get("jac_dev") is not None:
        stackj = np.concatenate([stackj, arr(block["jac_dev"]) @ mm])
    cov1, st = arr(block["cov_pair"]), arr(block["stats"])
    wb, wc = arr(block["weight_bin"]), arr(block["weight_cell_range"])
    npar = stackj.shape[3]
    fall = np.zeros((stackj.shape[0], npar, npar))
    n_used = 0
    kk = np.array([0, 1, 2] if use_q else [0, 1])               # mean, sd, (mean Q)
    nk = kk.size
    for c in range(len(block["cells"])):
        if not wc[c] > 0.0:
            continue
        bins = np.arange(c * N_PHI, (c + 1) * N_PHI)
        with np.errstate(invalid="ignore"):
            nb = float(n_cell[c]) * wb[bins] / wc[c]
            good = bins[(nb >= N_MIN) & np.isfinite(cov1[bins]).all(axis=(1, 2)) & np.isfinite(stackj[:, bins]).all(axis=(0, 2, 3))]
        if good.size == 0:
            continue
        infl = 1.0 if inflate is None else float(inflate[c])
        cmat = np.zeros((good.size * nk, good.size * nk))
        for a, b in enumerate(good):
            cmat[a * nk:(a + 1) * nk, a * nk:(a + 1) * nk] = infl * cov1[b][np.ix_(kk, kk)] / (float(n_cell[c]) * wb[b] / wc[c])
        cmat[0::nk, 0::nk] += (floor[0] * RES[block["res"]]["m"]) ** 2
        cmat[1::nk, 1::nk] += floor[1] ** 2 * np.outer(st[good, 1], st[good, 1])
        rows = stackj[:, good][:, :, kk, :].reshape(stackj.shape[0], good.size * nk, npar)
        fall += np.einsum("sip,siq->spq", rows, np.linalg.solve(cmat, rows))
        n_used += int(good.size)
    bias = (N_JK - 1.0) / N_JK * fall[1:].sum(axis=0)
    return fall[0] - cfac * bias, n_used, fall[0], bias


def spectrum(f, sig):
    """Eigenvalues (not below zero) and eigenvectors of the Fisher matrix in units of the prior."""
    ft = f * np.outer(sig, sig)
    lam, vec = np.linalg.eigh(0.5 * (ft + ft.T))
    return np.clip(lam, 0.0, None), vec, int(np.count_nonzero(lam < -1.0e-6 * max(float(np.abs(lam).max()), 1.0e-300)))


def read_fisher(f, sig):
    """Eigen-directions in units of the prior, rho of each, and the errors of every parameter."""
    lam, vec, n_neg = spectrum(f, sig)
    rho = 1.0 / np.sqrt(1.0 + lam)
    post = (vec * (1.0 / (1.0 + lam))) @ vec.T * np.outer(sig, sig)
    strong = lam > 1.0e-9 * max(lam.max(), 1.0e-300)
    data_only = []
    for p in range(sig.size):
        if np.any(np.abs(vec[p, ~strong]) > 1.0e-6):
            data_only.append(None)
        else:
            data_only.append(float(sig[p] * math.sqrt(np.sum(vec[p, strong] ** 2 / lam[strong]))))
    return {"rho": rho, "vec": vec, "post_cov": post, "post_err": np.sqrt(np.diag(post)), "data_only_err": data_only,
            "rho_par": np.sqrt(np.diag(post)) / sig, "n_negative": n_neg}


def tier(rho):
    return "data" if rho < RHO_DATA else ("prior" if rho > RHO_PRIOR else "partial")


def rho_of_direction(f, sig, v):
    """Posterior sd over prior sd along the direction v (given in units of the prior)."""
    lam, vec, _ = spectrum(f, sig)
    v = np.asarray(v, dtype=np.float64) / np.linalg.norm(v)
    return float(math.sqrt(v @ (vec * (1.0 / (1.0 + lam))) @ vec.T @ v))


# ----------------------------------------------------------------------------- known answers
def self_test():
    out = {}
    rng = np.random.default_rng(1)
    # (a) the layer formula against the installed one and against idn_lib (eps = 0), two and four groups
    s = stack()
    n = 4000
    q = rng.choice([-1, 1], n).astype(np.int8)
    pt, eta, phi = rng.uniform(4.0, 150.0, n), rng.uniform(-2.5, 2.5, n), rng.uniform(-np.pi, np.pi, n)
    pt, eta, phi = (v.astype(np.float32).astype(np.float64) for v in (pt, eta, phi))   # the installed layer casts them
    r, cen = rng.normal(0.0, 0.02, n), rng.normal(0.0, 0.002, n)
    p4 = {k: rng.normal(0.0, 1.0e-3, 4) for k in NAMES}
    p4["eps"][:] = 0.0
    th4 = s["MC"].Theta(eta_edges=EDGES4, **{k: [float(v) for v in p4[k]] for k in ("a", "kappa", "c", "s", "d")})
    d4 = float(np.max(np.abs(corrected(r, cen, q, pt, eta, phi, p4) - s["MC"].corrected_residual(r, cen, q, pt, eta, phi, th4))))
    p2 = {k: np.repeat(rng.normal(0.0, 1.0e-3, 2), 2) for k in NAMES}
    p2["eps"][:] = 0.0
    ref2 = s["L"].layer_residual(r, cen, q, pt, eta, phi, {k: [p2[k][0], p2[k][2]] for k in ("a", "kappa", "c", "s", "d")})
    d2 = float(np.max(np.abs(corrected(r, cen, q, pt, eta, phi, p2) - ref2)))
    pe = par_zero()
    pe["eps"][:] = 2.0e-3
    inside = np.abs(eta) < EDGES4[-1]
    de = float(np.max(np.abs((corrected(r, cen, q, pt, eta, phi, pe) - r)[inside] + 2.0e-3 / pt[inside])))
    out["layer_four_groups"] = [d4, 0.0, 1e-12, bool(d4 <= 1e-12)]
    out["layer_two_groups"] = [d2, 0.0, 1e-12, bool(d2 <= 1e-12)]
    out["layer_eps"] = [de, 0.0, 1e-15, bool(de <= 1e-15)]
    # (b) the covariance of (mean, sd, mean Q) for one pair against many repetitions
    n_ev, n_rep = 2000, 1500
    xs = rng.gamma(4.0, 0.5, (n_rep, n_ev)) - 2.0                 # skewed, variance 1
    qs = 0.3 * xs + math.sqrt(0.5 - 0.09) * rng.standard_normal((n_rep, n_ev))
    emp = np.cov(np.stack([xs.mean(axis=1), xs.std(axis=1), qs.mean(axis=1)]))
    one = np.ones(n_rep * n_ev)
    xa, qa = xs.ravel(), qs.ravel()
    sm = np.array([[v.sum() for v in (one, xa, xa * xa, xa ** 3, xa ** 4, qa, qa * qa, xa * qa, xa * xa * qa)]])
    pred = stats_of(sm, 0.0)[1][0] / n_ev
    rel = float(np.max(np.abs(emp - pred) / np.sqrt(np.outer(np.diag(pred), np.diag(pred)))))
    out["covariance_delta_method"] = [rel, 0.0, 0.12, bool(rel <= 0.12)]
    out["covariance_mean_var"] = [float(pred[0, 0] * n_ev), 1.0, 0.02, bool(abs(pred[0, 0] * n_ev - 1.0) <= 0.02)]
    # (c) the Fisher matrix of a linear model with a known answer, and rho
    jac = np.zeros((N_PHI, 3, 4 * len(NAMES)))
    jac[:, 0, 0], jac[:, 1, 1] = 2.0, 3.0                        # mean reads a_g0, sd reads kappa_g0
    cov1 = np.tile(np.diag([4.0, 9.0, 1.0]), (N_PHI, 1, 1))
    blk = {"res": "Z", "cells": [0], "jac": jac, "cov_pair": cov1, "stats": np.ones((N_PHI, 3)),
           "weight_bin": np.ones(N_PHI), "weight_cell_range": np.array([float(N_PHI)])}
    f = fisher(blk, [1200.0], 4, True)[0]
    want = 1200.0                                               # 12 bins x 100 pairs x (2^2 / 4)
    ok_f = bool(abs(f[0, 0] - want) <= 1e-6 and abs(f[1, 1] - want) <= 1e-6 and abs(f).sum() - f[0, 0] - f[1, 1] <= 1e-6)
    out["fisher_linear_model"] = [float(f[0, 0]), want, 1e-6, ok_f]
    sig = prior_sigma(4)
    rd = read_fisher(f, sig)
    want_rho = 1.0 / math.sqrt(1.0 + want * sig[0] ** 2)
    out["rho_formula"] = [float(rd["rho_par"][0]), want_rho, 1e-9, bool(abs(rd["rho_par"][0] - want_rho) <= 1e-9)]
    out["rho_unseen_parameter"] = [float(rd["rho_par"][2]), 1.0, 1e-12, bool(abs(rd["rho_par"][2] - 1.0) <= 1e-12)]
    f2 = fisher(blk, [1200.0], 4, True, floor=(1.0, 0.0))[0]    # a floor common to the 12 bins: one measurement of error m
    want2 = 4.0 / (4.0 / 1200.0 + RES["Z"]["m"] ** 2)
    out["fisher_common_floor"] = [float(f2[0, 0]), want2, 1e-9 * want2, bool(abs(f2[0, 0] - want2) <= 1e-6 * want2)]
    m2 = merge_matrix(2)
    out["merge_two_groups"] = [float(m2.sum()), 24.0, 0.0, bool(m2.shape == (24, 12) and m2.sum() == 24.0 and m2[6, 0] == 1.0)]
    # (d) the noise of the derivatives: a parameter the data do not see, with derivatives that are pure sample noise
    n_cells, n_pair = 40, 800
    nb = n_cells * N_PHI
    gsub = rng.integers(0, N_JK, (nb, n_pair))
    gval = rng.standard_normal((nb, n_pair))
    tot_n = np.array([[np.count_nonzero(gsub[b] == i) for i in range(N_JK)] for b in range(nb)], dtype=np.float64)
    tot_s = np.array([[gval[b][gsub[b] == i].sum() for i in range(N_JK)] for b in range(nb)])
    jfull = tot_s.sum(axis=1) / n_pair
    jloo = (tot_s.sum(axis=1)[:, None] - tot_s) / (n_pair - tot_n)
    jac = np.zeros((nb, 3, 4 * len(NAMES)))
    jac[:, 0, 0] = jfull
    devj = np.zeros((N_JK, nb, 3, 4 * len(NAMES)))
    devj[:, :, 0, 0] = (jloo - jfull[:, None]).T
    blk = {"res": "Z", "cells": list(range(n_cells)), "jac": jac, "jac_dev": devj, "stats": np.ones((nb, 3)),
           "cov_pair": np.tile(np.eye(3), (nb, 1, 1)), "weight_bin": np.ones(nb), "weight_cell_range": np.full(n_cells, float(N_PHI))}
    fd, _, fr, _ = fisher(blk, [float(N_PHI * n_pair)] * n_cells, 4, True, cfac=1.0)
    want_raw = float(nb)                                         # every bin adds var(J) / (1 / n_pair) = 1
    out["noise_raw_information"] = [float(fr[0, 0]), want_raw, 0.15 * want_raw, bool(abs(fr[0, 0] - want_raw) <= 0.15 * want_raw)]
    out["noise_removed"] = [float(fd[0, 0]), 0.0, 0.25 * want_raw, bool(abs(fd[0, 0]) <= 0.25 * want_raw)]
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


# ----------------------------------------------------------------------------- steps
def data_counts():
    """Numbers of data pairs per cell: Z (exactly two muons); J/psi signal for exactly two muons and for all
    records, with the background over signal of each."""
    dz, dj = T.load_json(P_DZ), T.load_json(P_DJ)
    out = {"Z": [float(T.get(dz, "data", "cell_class_counts", str(c), "N2")) for c in RES["Z"]["cells"]]}
    for cls in ("N2", "all"):
        out["J_" + cls] = [float(T.get(dj, "central", str(c), cls, "sig")) for c in RES["J"]["cells"]]
        out["J_" + cls + "_bs"] = [float(T.get(dj, "central", str(c), cls, "bs")) for c in RES["J"]["cells"]]
    return out


def run_s1():
    t0 = time.time()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "scipy", "torch")), "seed": SEED, "trial": TRIAL is not None}
    out["K1"] = T.check_inputs(P_INPUTS)
    wz = world_z(1)
    wj, wy = world("J"), world("Y")
    k2 = {"z_n_world": int(wz["n_world"]), "z_n": int(wz["n"]), "j_n": int(wj["n"]), "j_n_file": int(wj["n_file"]),
          "y_n": int(wy["n"]), "y_n_file": int(wy["n_file"])}
    k2["pass"] = bool(k2["z_n_world"] == N_Z_WORLD and k2["z_n"] == N_Z and k2["j_n"] == 19914 and k2["y_n"] == 57785)
    out["K2"] = k2
    st = self_test()
    out["K3"] = {"items": T.plain(st), "n_items": len(st) - 1, "pass": bool(st["all_pass"])}
    dc = data_counts()
    out["K4"] = {"z_total": float(sum(dc["Z"])), "j_n2_total": float(sum(dc["J_N2"])), "j_all_total": float(sum(dc["J_all"])),
                 "pass": bool(sum(dc["Z"]) == 5138589.0 and all(v > 0 for v in dc["J_N2"] + dc["J_all"]))}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_smoke():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    recs = {}
    for res, stride, n_rep in (("Z", 20, 2), ("J", 4, 6), ("Y", 4, 6)):
        blk = run_resonance(res, stride, n_rep, full=False)
        f, n_used, _, _ = fisher(blk, [1.0e5] * len(blk["cells"]), 2, True)
        recs[res] = {"n_pairs": blk["n_pairs"], "bins_used": n_used, "jac_finite_bins": int(np.isfinite(blk["jac"]).all(axis=(1, 2)).sum()),
                     "fisher_finite": bool(np.isfinite(f).all()), "fisher_trace": float(np.trace(f)), "wall_s": blk["wall_s"]}
        print("smoke {} pairs {} bins used {} finite {}".format(res, blk["n_pairs"], n_used, recs[res]["fisher_finite"]))
    ok = bool(all(r["fisher_finite"] and r["bins_used"] > 0 for r in recs.values()))
    T.write_json(P_SMOKE, {"runs": recs, "pass": ok, "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0})
    if not ok:
        raise RuntimeError("smoke: a Fisher matrix is not finite or no bin is used")
    return {"json": P_SMOKE, "summary": "pass={}".format(ok)}


def calibration(blk):
    """Single-parameter errors of the Z block at the size of world F, without the charge statistic, against the
    recorded errors of FND6b (which used fitted peaks and widths)."""
    n_world = np.asarray(blk["weight_cell_range"])
    f = fisher(blk, n_world, 2, False)[0]
    names = par_names(2)
    got = {}
    for key, cols in (("a_all", ("a_g0", "a_g1")), ("kappa_all", ("kappa_g0", "kappa_g1")), ("c_all", ("c_g0", "c_g1")),
                      ("c_bar", ("c_g0",))):
        v = np.zeros(len(names))
        v[[names.index(c) for c in cols]] = 1.0
        got[key] = float(1.0 / math.sqrt(v @ f @ v))
    ratio = {k: got[k] / FND6B[k] for k in FND6B}
    return {"errors": got, "fnd6b": dict(FND6B), "ratio": ratio, "band": list(BAND),
            "pass": bool(all(BAND[0] <= r <= BAND[1] for r in ratio.values()))}


def run_s2(res):
    TASK.freeze_check(P_S1)
    if not T.load_json(P_SMOKE)["pass"]:
        raise RuntimeError("smoke did not pass")
    blk = run_resonance(res, 1, RES[res]["n_rep"], full=True)
    summary = "{} 对，每对 {} 次抽样，导数有限的格 {}/{}，步长加倍后信息量之比 {}，dQ/dd 对解析值 {:.3f}，{:.0f} s".format(
        blk["n_pairs"], blk["n_rep"], int(np.isfinite(blk["jac"]).all(axis=(1, 2)).sum()), blk["jac"].shape[0],
        {k: round(v, 2) for k, v in blk["linearity"].items()}, blk["check_dq_dd"], blk["wall_s"])
    if res == "Z":
        blk["calibration"] = calibration(blk)
        summary += "；与 FND6b 的单参数误差之比 {}".format({k: round(v, 2) for k, v in blk["calibration"]["ratio"].items()})
    blk["script_sha256"] = TASK.script_sha256()
    T.write_json(P_S2[res], blk)
    if res == "Z" and not blk["calibration"]["pass"]:
        raise RuntimeError("calibration against FND6b is outside the band {}".format(BAND))
    return {"json": P_S2[res], "summary": summary}


def non_negative(f, sig):
    """The noise-corrected matrix of one resonance with its negative eigenvalues (in units of the prior) set to
    zero, and how many there were: a noisy resonance must not take information away from the other one."""
    lam, vec, n_neg = spectrum(f, sig)
    u = vec / sig[:, None]
    return (u * lam) @ u.T, n_neg


def scenario(blocks, dc, groups, sets, cls, use_q, floor, pscale, cfac=NOISE_FACTOR):
    """Fisher matrix of a set of resonances with cfac times the noise contribution taken off (each resonance
    made non-negative before the sum); also the per-parameter rho without the subtraction and with one."""
    sig = prior_sigma(groups, pscale)
    f = np.zeros((groups * len(NAMES),) * 2)
    f1, raw, n_neg = np.zeros_like(f), np.zeros_like(f), 0
    parts = []
    if "Z" in sets:
        parts.append((blocks["Z"], dc["Z"], (0.0, 0.0), None))
    if "J" in sets:
        parts.append((blocks["J"], dc["J_" + cls], floor, [1.0 + 2.0 * b for b in dc["J_" + cls + "_bs"]]))
    for blk, n_cell, fl, infl in parts:
        _, _, fr, bias = fisher(blk, n_cell, groups, use_q, fl, infl)
        fp, nn = non_negative(fr - cfac * bias, sig)
        f, raw, n_neg = f + fp, raw + fr, n_neg + nn
        f1 = f1 + non_negative(fr - bias, sig)[0]
    rd = read_fisher(f, sig)
    rd["rho_par_raw"] = read_fisher(raw, sig)["rho_par"]
    rd["rho_par_c1"] = read_fisher(f1, sig)["rho_par"]
    rd["n_negative"] = n_neg
    return f, sig, rd


def predictions(blocks, dc, cfac=NOISE_FACTOR):
    """The five predictions of the design draft (written before any computation), read at the base scenario:
    two groups, exactly two muons, base floors, prior scale 1."""
    names = par_names(2)
    f, sig, rd = {}, None, {}
    for sets in ("Z", "J", "ZJ"):
        for use_q in (True, False):
            f[(sets, use_q)], sig, rd[(sets, use_q)] = scenario(blocks, dc, 2, sets, "N2", use_q, BASE_FLOOR, 1.0, cfac)
    jy = arr(blocks["Y"]["jac"]) @ merge_matrix(2)
    wy = arr(blocks["Y"]["weight_bin"])
    ups = {}
    for sets in ("Z", "ZJ"):
        errs = []
        for c in range(len(blocks["Y"]["cells"])):
            b = slice(c * N_PHI, (c + 1) * N_PHI)
            ok = np.isfinite(jy[b, 0]).all(axis=1) & (wy[b] > 0)
            if ok.any():
                g = (jy[b, 0][ok] * wy[b][ok][:, None]).sum(axis=0) / wy[b][ok].sum()
                errs.append(math.sqrt(g @ rd[(sets, True)]["post_cov"] @ g))
        ups[sets] = errs
    ratio_ups = [z / zj for z, zj in zip(ups["Z"], ups["ZJ"])]
    out = {"P1": {"upsilon_peak_err_Z_over_ZJ_per_cell": ratio_ups, "median": float(np.median(ratio_ups)),
                  "holds": bool(np.median(ratio_ups) >= 3.0)}}

    def curv(post, g, pt):
        i = {n: names.index("{}_g{}".format(n, g)) for n in ("c", "s", "d")}
        return (pt / PT_REF) * math.sqrt(0.5 * post[i["c"], i["c"]] + 0.5 * post[i["s"], i["s"]] + post[i["d"], i["d"]])

    rel = [abs(curv(rd[("ZJ", True)]["post_cov"], g, 200.0) / curv(rd[("Z", True)]["post_cov"], g, 200.0) - 1.0) for g in (0, 1)]
    out["P2"] = {"curvature_200GeV_rel_change_ZJ_vs_Z": rel, "holds": bool(max(rel) < 0.20)}
    rz = rd[("Z", True)]
    idx_ae = [i for i, n in enumerate(names) if n.startswith("a_") or n.startswith("eps_")]
    cand = [k for k in range(len(names)) if rz["rho"][k] > RHO_PRIOR and float(np.sum(rz["vec"][idx_ae, k] ** 2)) >= 0.5]
    p3 = {"z_only_directions": [{"rho_Z": float(rz["rho"][k]), "weight_on_a_and_eps": float(np.sum(rz["vec"][idx_ae, k] ** 2)),
                                 "rho_ZJ": rho_of_direction(f[("ZJ", True)], sig, rz["vec"][:, k])} for k in cand]}
    p3["holds"] = bool(any(d["rho_ZJ"] < RHO_DATA for d in p3["z_only_directions"]))
    out["P3"] = p3
    f5 = scenario(blocks, dc, 2, "ZJ", "N2", True, (BASE_FLOOR[0], 0.05), 1.0, cfac)[2]
    ik = [names.index("kappa_g0"), names.index("kappa_g1")]
    relk = [abs(float(f5["post_err"][i] / rd[("Z", True)]["post_err"][i]) - 1.0) for i in ik]
    out["P4"] = {"kappa_err_rel_change_ZJ_floor5pct_vs_Z": relk, "holds": bool(max(relk) < 0.10)}
    idd = [names.index("d_g0"), names.index("d_g1")]
    p5 = {s_: [float(rd[(s_, False)]["rho_par"][i]) for i in idd] for s_ in ("Z", "J", "ZJ")}
    p5q = {s_: [float(rd[(s_, True)]["rho_par"][i]) for i in idd] for s_ in ("Z", "J", "ZJ")}
    vcom = np.zeros(len(names))
    vcom[idd] = 1.0
    vdif = np.zeros(len(names))
    vdif[idd[0]], vdif[idd[1]] = 1.0, -1.0
    out["P5"] = {"rho_d_without_charge_statistic": p5, "rho_d_with_charge_statistic": p5q,
                 "rho_common_d_without": {s_: rho_of_direction(f[(s_, False)], sig, vcom) for s_ in ("Z", "J", "ZJ")},
                 "rho_difference_d_without": {s_: rho_of_direction(f[(s_, False)], sig, vdif) for s_ in ("Z", "J", "ZJ")},
                 "holds": bool(all(v > RHO_PRIOR for vals in p5.values() for v in vals))}
    return out


def targets(post, groups):
    """Errors carried to the scale, the curvature term (rms over phi) and the resolution stretch at fixed pT."""
    names = par_names(groups)
    rows = []
    for g in range(groups):
        i = {n: names.index("{}_g{}".format(n, g)) for n in NAMES}
        for pt in PT_TARGETS:
            scale = math.sqrt(post[i["a"], i["a"]] + post[i["eps"], i["eps"]] / pt ** 2 - 2.0 * post[i["a"], i["eps"]] / pt)
            curv = (pt / PT_REF) * math.sqrt(0.5 * post[i["c"], i["c"]] + 0.5 * post[i["s"], i["s"]] + post[i["d"], i["d"]])
            rows.append({"group": g, "pt": pt, "inside_kernel_range": bool(pt <= 200.0), "scale": scale, "curvature": curv,
                         "kappa": math.sqrt(post[i["kappa"], i["kappa"]])})
    return rows


def weak_modes(rd, names, n_top=4):
    out = []
    for k in np.argsort(-rd["rho"]):
        if rd["rho"][k] <= RHO_PRIOR:
            break
        v = rd["vec"][:, k]
        top = np.argsort(-np.abs(v))[:n_top]
        out.append({"rho": float(rd["rho"][k]), "components": [[names[i], float(v[i])] for i in top]})
    return out


def run_s3():
    TASK.freeze_check(P_S1)
    blocks = {k: T.load_json(P_S2[k]) for k in ("Z", "J", "Y")}
    for b in blocks.values():
        for key in ARR_KEYS:
            b[key] = arr(b[key])
    for k, b in blocks.items():
        if b["script_sha256"] != TASK.script_sha256() or b["stride"] != 1:
            raise RuntimeError("block {} was not written by this script at full size".format(k))
    if not blocks["Z"]["calibration"]["pass"]:
        raise RuntimeError("calibration did not pass")
    dc = data_counts()
    scen = []
    for groups in (2, 4):
        names = par_names(groups)
        for sets in ("Z", "J", "ZJ"):
            for cls in (("N2",) if sets == "Z" else ("N2", "all")):
                floors = [(0.0, 0.0)] if sets == "Z" else [(a, b) for a in FLOOR_PEAK for b in FLOOR_WIDTH]
                for floor in floors:
                    for use_q in (True, False):
                        for ps in PRIOR_SCALES:
                            f, sig, rd = scenario(blocks, dc, groups, sets, cls, use_q, floor, ps)
                            rec = {"groups": groups, "sets": sets, "jpsi_class": cls, "floor_peak": floor[0], "floor_width": floor[1],
                                   "charge_statistic": use_q, "prior_scale": ps, "names": names, "prior": sig,
                                   "rho_directions": np.sort(rd["rho"]), "rho_par": rd["rho_par"], "post_err": rd["post_err"],
                                   "rho_par_raw": rd["rho_par_raw"], "rho_par_c1": rd["rho_par_c1"], "n_negative": rd["n_negative"],
                                   "data_only_err": rd["data_only_err"],
                                   "n_data": int(np.sum(rd["rho"] < RHO_DATA)), "n_prior": int(np.sum(rd["rho"] > RHO_PRIOR))}
                            base = (sets == "Z" or floor == BASE_FLOOR) and ps == 1.0 and cls == "N2"
                            if base:
                                rec["base"] = True
                                rec["weak_modes"] = weak_modes(rd, names)
                                rec["targets"] = targets(rd["post_cov"], groups)
                                rec["post_cov"] = rd["post_cov"]
                            scen.append(rec)
    out = {"scenarios": scen, "predictions": predictions(blocks, dc), "predictions_c1": predictions(blocks, dc, 1.0),
           "noise_factor": NOISE_FACTOR, "data_counts": dc,
           "calibration": blocks["Z"]["calibration"], "base_floor": list(BASE_FLOOR), "prior": {k: list(v) for k, v in PRIOR.items()},
           "frozen": {"step": STEP, "n_min": N_MIN, "rho_data": RHO_DATA, "rho_prior": RHO_PRIOR, "seed": SEED, "trial": TRIAL is not None},
           "script_sha256": TASK.script_sha256()}
    T.write_json(P_S3, out)
    print(TASK.write_block(block_lines(out, blocks)))
    return {"json": P_S3, "summary": "{} 个情形；收尾块写出".format(len(scen))}


def pick(scen, **kw):
    for r in scen:
        if all(r[k] == v for k, v in kw.items()):
            return r
    raise KeyError(str(kw))


def fmt(v):
    return "-" if v is None else "{:.2e}".format(v)


def block_lines(out, blocks):
    scen, pred = out["scenarios"], out["predictions"]
    lines = ["FSH1：情形 {} 个；种子 {}{}".format(len(scen), out["frozen"]["seed"], "（试算）" if out["frozen"]["trial"] else "")]
    lines.append("样本：Z {} 对 × {} 次抽样；J/ψ {} 对 × {}；Υ {} 对 × {}".format(
        blocks["Z"]["n_pairs"], blocks["Z"]["n_rep"], blocks["J"]["n_pairs"], blocks["J"]["n_rep"], blocks["Y"]["n_pairs"], blocks["Y"]["n_rep"]))
    cal = out["calibration"]
    lines.append("与 FND6b 单参数误差之比（世界 F 的大小，不用电荷量；应在 {} 到 {} 之间）：{}；通过 {}".format(
        BAND[0], BAND[1], {k: round(v, 2) for k, v in cal["ratio"].items()}, cal["pass"]))
    lines.append("线性度（第 0 组，步长加倍后单参数信息量之比，应接近 1）：Z {}；J/ψ {}".format(
        {k: round(v, 2) for k, v in blocks["Z"]["linearity"].items()}, {k: round(v, 2) for k, v in blocks["J"]["linearity"].items()}))
    lines.append("dQ/dd 对解析值 2/45 之比：Z {:.3f}；J/ψ {:.3f}。导数的抽样噪声已按 {} 组刀切法从 Fisher 矩阵里扣除".format(
        blocks["Z"]["check_dq_dd"], blocks["J"]["check_dq_dd"], N_JK))
    for groups in (2, 4):
        lines.append("== {} 组，基准（恰好两个 μ；J/ψ 地板：峰位 {:.0e}、宽度 {:.2f}；先验 × 1；含电荷量）".format(groups, BASE_FLOOR[0], BASE_FLOOR[1]))
        lines.append("每行：参数 | 先验 | 只凭数据的误差 Z / J/ψ / 两者 | ρ（后验 ÷ 先验）Z / J/ψ / 两者 | 两者时的分档")
        rz, rj, rb = (pick(scen, groups=groups, sets=s_, jpsi_class="N2", charge_statistic=True, prior_scale=1.0,
                           **({} if s_ == "Z" else {"floor_peak": BASE_FLOOR[0], "floor_width": BASE_FLOOR[1]})) for s_ in ("Z", "J", "ZJ"))
        for i, name in enumerate(rb["names"]):
            lines.append("{} | {:.1e} | {} / {} / {} | {:.3f} / {:.3f} / {:.3f} | {}".format(
                name, rb["prior"][i], fmt(rz["data_only_err"][i]), fmt(rj["data_only_err"][i]), fmt(rb["data_only_err"][i]),
                rz["rho_par"][i], rj["rho_par"][i], rb["rho_par"][i], tier(rb["rho_par"][i])))
        moved = ["{} {:.3f}→{:.3f}→{:.3f}".format(n, a, b, c) for n, a, b, c in
                 zip(rb["names"], rb["rho_par_raw"], rb["rho_par_c1"], rb["rho_par"]) if abs(a - c) > 0.05]
        lines.append("受样本量限制的参数（两者；ρ：不扣噪声→扣一倍→扣两倍，表里用的是扣两倍；首尾相差超过 0.05 才列）：{}；置零的负本征值 {} 个".format(
            "，".join(moved) if moved else "无", rb["n_negative"]))
        lines.append("本征方向的分档（由数据定 / 回到先验，共 {} 个）：Z {} / {}；J/ψ {} / {}；两者 {} / {}".format(
            len(rb["names"]), rz["n_data"], rz["n_prior"], rj["n_data"], rj["n_prior"], rb["n_data"], rb["n_prior"]))
        rn = pick(scen, groups=groups, sets="ZJ", jpsi_class="N2", charge_statistic=False, prior_scale=1.0,
                  floor_peak=BASE_FLOOR[0], floor_width=BASE_FLOOR[1])
        for label, r in (("含电荷量", rb), ("不含电荷量", rn)):
            lines.append("两者，{}：回到先验的方向 {} 个".format(label, len(r["weak_modes"])))
            for wm in r["weak_modes"]:
                lines.append("  ρ {:.3f}：{}".format(wm["rho"], "，".join("{} {:+.2f}".format(n, v) for n, v in wm["components"])))
        flips = []
        for ps in (0.5, 2.0):
            r2 = pick(scen, groups=groups, sets="ZJ", jpsi_class="N2", charge_statistic=True, prior_scale=ps,
                      floor_peak=BASE_FLOOR[0], floor_width=BASE_FLOOR[1])
            flips.append("× {}：{} / {}".format(ps, r2["n_data"], r2["n_prior"]))
        lines.append("先验宽度改变时两者的分档（由数据定 / 回到先验）：{}".format("；".join(flips)))
        ra = pick(scen, groups=groups, sets="ZJ", jpsi_class="all", charge_statistic=True, prior_scale=1.0,
                  floor_peak=BASE_FLOOR[0], floor_width=BASE_FLOOR[1])
        lines.append("J/ψ 换成全部事例：两者的分档 {} / {}；ρ 最大的变化 {:.3f}".format(
            ra["n_data"], ra["n_prior"], float(np.max(np.abs(np.asarray(ra["rho_par"]) - np.asarray(rb["rho_par"]))))))
        lines.append("外推（两者，基准）。每行：组 pT(GeV) | 标度的误差 | 曲率项的误差（对 φ 取方均根）| κ 的误差 | 是否在核的范围内")
        for t in rb["targets"]:
            lines.append("g{} {:.0f} | {:.2e} | {:.2e} | {:.2e} | {}".format(t["group"], t["pt"], t["scale"], t["curvature"], t["kappa"],
                                                                         "是" if t["inside_kernel_range"] else "否（外推）"))
    lines.append("== J/ψ 的地板扫描（2 组，两者，恰好两个 μ，含电荷量）。每行：峰位地板 宽度地板 | ρ：a_g0 eps_g0 kappa_g0 a_g1 eps_g1 kappa_g1")
    for fp in FLOOR_PEAK:
        for fw in FLOOR_WIDTH:
            r = pick(scen, groups=2, sets="ZJ", jpsi_class="N2", charge_statistic=True, prior_scale=1.0, floor_peak=fp, floor_width=fw)
            ii = [r["names"].index(n) for n in ("a_g0", "eps_g0", "kappa_g0", "a_g1", "eps_g1", "kappa_g1")]
            lines.append("{:.0e} {:.2f} | {}".format(fp, fw, " ".join("{:.3f}".format(r["rho_par"][i]) for i in ii)))
    lines.append("== 预测（写于任何计算之前；读数取自基准情形）")
    lines.append("P1 Υ 峰位的预测误差，只用 Z ÷ 两者，各区域的中位数 {:.2f}（预测 ≥ 3）：{}".format(pred["P1"]["median"], pred["P1"]["holds"]))
    lines.append("P2 pT = 200 GeV 处曲率项的误差，两者相对只用 Z 的变化 {}（预测 < 0.20）：{}".format(
        [round(v, 3) for v in pred["P2"]["curvature_200GeV_rel_change_ZJ_vs_Z"]], pred["P2"]["holds"]))
    lines.append("P3 只用 Z 时 ρ > 0.9 且主要落在 a、eps 上的方向 {} 个；它们在两者时的 ρ {}（预测有一个 < 0.5）：{}".format(
        len(pred["P3"]["z_only_directions"]), [round(d["rho_ZJ"], 3) for d in pred["P3"]["z_only_directions"]], pred["P3"]["holds"]))
    lines.append("P4 J/ψ 宽度地板 0.05 时 κ 的误差，两者相对只用 Z 的变化 {}（预测 < 0.10）：{}".format(
        [round(v, 3) for v in pred["P4"]["kappa_err_rel_change_ZJ_floor5pct_vs_Z"]], pred["P4"]["holds"]))
    p5 = pred["P5"]
    lines.append("P5 不含电荷量时 d 的 ρ（Z / J/ψ / 两者，各两组）{}（预测都 > 0.9）：{}；含电荷量时 {}".format(
        {k: [round(v, 3) for v in vals] for k, vals in p5["rho_d_without_charge_statistic"].items()}, p5["holds"],
        {k: [round(v, 3) for v in vals] for k, vals in p5["rho_d_with_charge_statistic"].items()}))
    lines.append("   不含电荷量：两组 d 之和的方向 ρ {}；两组 d 之差的方向 ρ {}".format(
        {k: round(v, 3) for k, v in p5["rho_common_d_without"].items()}, {k: round(v, 3) for k, v in p5["rho_difference_d_without"].items()}))
    p1 = out["predictions_c1"]
    lines.append("只扣一倍噪声时的判定：{}；两种扣法判定不同的预测记作判不了：{}".format(
        " ".join("{} {}".format(k, p1[k]["holds"]) for k in ("P1", "P2", "P3", "P4", "P5")),
        "，".join(k for k in ("P1", "P2", "P3", "P4", "P5") if p1[k]["holds"] != pred[k]["holds"]) or "无"))
    lines.append("   只扣一倍时 P5 的读数：不含电荷量 d 的 ρ {}；两组 d 之和 {}；之差 {}".format(
        {k: [round(v, 3) for v in vals] for k, vals in p1["P5"]["rho_d_without_charge_statistic"].items()},
        {k: round(v, 3) for k, v in p1["P5"]["rho_common_d_without"].items()},
        {k: round(v, 3) for k, v in p1["P5"]["rho_difference_d_without"].items()}))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    return lines


EXPECT = {
    "S1": "十三项输入 sha256 相符；Z 的世界 438168 / 385185；层的公式、协方差、Fisher 矩阵的已知答案通过；数据的事例数读到；all_pass 为真",
    "smoke": "三个共振各用小样本走一遍，Fisher 矩阵是有限数",
    "S2_Z": "Z 的导数与协方差写出；与 FND6b 的单参数误差之比在 0.5 到 2 之间",
    "S2_J": "J/ψ 的导数与协方差写出",
    "S2_Y": "Υ(1S) 的导数写出",
    "S3": "S3_fisher.json 与 FSH1_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "smoke": run_smoke, "S2_Z": lambda: run_s2("Z"), "S2_J": lambda: run_s2("J"),
         "S2_Y": lambda: run_s2("Y"), "S3": run_s3}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
