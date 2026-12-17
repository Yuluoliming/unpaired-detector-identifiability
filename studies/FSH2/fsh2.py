# -*- coding: utf-8 -*-
"""FSH2 driver -- second Fisher forecast of the correction layer: what fixes the curvature offset d (no fit to data).

Run only as: "<PY>" -B "<OUT>\\fsh2.py" --step <S1 | smoke | S2_Z | S2_J | S3>
Reads the generator-level pairs (Z of world F, J/psi pseudo sample), the installed kernel and layer,
idn_lib.py, the frozen FND6b module, the numbers of data events recorded by FND5p, and S3_fisher.json of FSH1.
Writes S1_checks.json, S2_smoke.json, S2_Z.json, S2_J.json, S3_fisher.json and the closing block next to itself.

Model.  Residual r = pT_gen / pT_reco - 1 of a muon of charge q in |eta| group g:
    r' = center + (1 + kappa_g) (r - center) + (q pT / 45) (c_g cos phi + s_g sin phi + d_g) + a_g - eps_g / pT
(the installed layer plus the energy-loss term eps, in GeV).  Parameters: six per |eta| group.
Observables.  In every bin three statistics of the pairs inside a mass window: the mean mass, the standard
deviation of the mass, and the mean of Q = 1/pT(+) - 1/pT(-).  Two binnings from the same draws:
    merged: (cell, phi bin of the positive muon), as in FSH1;
    split:  the same, and for the Z also (group of the positive muon, group of the negative muon), the two
            |eta| groups being those of the layer (edge 1.2).
The bins hold different pairs, so the covariance is block-diagonal and follows from the moments in the bin
(delta method), scaled to the number of data events.
New against FSH1: the split binning; a systematic effect on the charge statistic of the Z shaped like d
(a nuisance per group with a Gaussian prior, integrated out); the readings for a move of the two offsets d
in the same and in opposite directions; a new seed.  No Upsilon, two groups only.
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
P_DZ = os.path.join(ROOT, "_audit", "FND5p", "S2_z.json")
P_DJ = os.path.join(ROOT, "_audit", "FND5p", "S3_jpsi.json")
P_F1 = os.path.join(ROOT, "studies", "FSH1", "S3_fisher.json")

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
    ("DZ", P_DZ, "e98a453409becc226c8258d29dc619e4d6b2c0aac22717551f0df3fc51f2f109"),
    ("DJ", P_DJ, "0f9c3a4147c852b623e6d74bc2c2fd6193cc6645970b3beada640e1d971c93ef"),
    ("F1S3", P_F1, "981082af652fdf329190435fa6b28bc096b6fd40719fdd45e1fca1c73d47fb28"),
)

TASK = T.Task("FSH2", P_HERE, [os.path.abspath(__file__)])
P_S1 = TASK.path("S1_checks.json")
P_SMOKE = TASK.path("S2_smoke.json")
P_S2 = {k: TASK.path("S2_{}.json".format(k)) for k in ("Z", "J")}
P_S3 = TASK.path("S3_fisher.json")

# ----------------------------------------------------------------------------- frozen choices
TRIAL = os.environ.get("FSH2_TRIAL_SEED")        # set only in a trial run; a formal run has no such variable
SEED = 40267001 if TRIAL is None else int(TRIAL)  # FSH1: 40266001
M_MU = 0.1056583745
PT_REF = 45.0
EDGES4 = (0.0, 0.6, 1.2, 1.8, 2.4)               # the four |eta| groups; two groups merge (0, 1) and (2, 3)
NAMES = ("a", "kappa", "c", "s", "d", "eps")
N_PHI = 12
N_MIN = 100.0                                    # a bin with fewer expected data pairs is not used
STEP = {"a": 1.0e-4, "kappa": 2.0e-2, "c": 2.0e-4, "s": 2.0e-4, "d": 2.0e-4, "eps": 1.0e-3}
# c, s, d act in proportion to pT / 45: at the pT of the J/psi the nominal steps move the mass by less than the
# width of a histogram-free window crossing can resolve, so their steps are ten times larger there
STEP_RES = {"Z": {}, "J": {"c": 10.0, "s": 10.0, "d": 10.0}}
# resonance: nominal mass, window of the statistics, mass range of the recorded numbers of data events,
# cells, draws per pair
RES = {
    "Z": {"m": 91.1876, "win": (81.0, 101.0), "rng": (70.0, 110.0), "cells": (4, 8, 9, 13, 14, 19), "n_rep": 16},
    "J": {"m": 3.0969, "win": (2.95, 3.25), "rng": (2.95, 3.25),
          "cells": (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18), "n_rep": 300},
}
# priors (pre-registration draft, section 4; eps is a proposal of this task): one sigma, per group of four
PRIOR = {"a": (2.0e-3,) * 4, "kappa": (0.15,) * 4, "c": (2.0e-3, 2.0e-3, 8.0e-3, 8.0e-3),
         "s": (2.0e-3, 2.0e-3, 8.0e-3, 8.0e-3), "d": (2.0e-3, 2.0e-3, 8.0e-3, 8.0e-3), "eps": (3.0e-3,) * 4}
BASE_FLOOR = (3.0e-4, 0.03)                      # J/psi only: relative floors of the peak and of the width, as the base of FSH1
# a systematic effect on the charge statistic of the Z shaped like d, in units of d (one sigma)
FLOOR_Q = (0.0, 1.0e-4, 3.0e-4, 1.0e-3, 3.0e-3)
N_CLS = {"Z": 4, "J": 1}                         # classes of a pair in the split binning
BINNINGS = ("merged", "split")
# dQ/dd of (d_g0, d_g1) in the classes (0,0), (0,1), (1,0), (1,1), in units of 1 / PT_REF, and the tolerance
CLASS_DQ = ((2.0, 0.0), (1.0, 1.0), (1.0, 1.0), (0.0, 2.0))
CLASS_TOL = 0.2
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
    return world_z(stride) if res == "Z" else world_onia(P_PSJ, stride)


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


def n_bins(res, binning):
    return len(RES[res]["cells"]) * N_PHI * (N_CLS[res] if binning == "split" else 1)


def binned(sm, res, binning):
    """Sums (..., bins, N_SUM) in the requested binning: 'split' as they were filled, 'merged' with the classes
    of every (cell, phi bin) added up."""
    ncls = N_CLS[res]
    if binning == "split" or ncls == 1:
        return sm
    return sm.reshape(sm.shape[:-2] + (sm.shape[-2] // ncls, ncls, N_SUM)).sum(axis=-2)


def prepare(res, w, n_rep, seed):
    """Everything that does not depend on the parameters: the kernel draws, the bin of every pair, and the
    group of every pair for the noise of the derivatives.
    Every draw uses a copy of the generator pairs under symmetries of the production: a rotation of the pair in
    phi (uniform), a reflection eta -> -eta (probability 1/2), and for the quarkonia a swap of the two charges
    (probability 1/2).  The detector model is applied after the copy, so its phi and eta structure is kept.
    Bin: ((cell row) * N_PHI + phi bin of the positive muon) * classes + class, where the class of a Z pair is
    2 * (group of the positive muon) + (group of the negative muon) with the two |eta| groups of the layer."""
    s, cfg, n, ncls = stack(), RES[res], w["n"], N_CLS[res]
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
        g2 = np.minimum(group4(wk["eta"]) // 2, 1)                       # the group the layer puts the muon in
        cls = (2 * np.where(pos1, g2[:n], g2[n:]) + np.where(pos1, g2[n:], g2[:n])) if ncls == 4 else np.zeros(n, dtype=np.int64)
        ok = good[:n] & good[n:] & (row >= 0)
        pre["n_bad_kernel"] += int(np.count_nonzero(~(good[:n] & good[n:])))
        pre["draws"].append({"r": kd["r"], "ch": np.cosh(kd["eta"]), "sh": np.sinh(kd["eta"]),
                             "cdphi": np.cos(kd["phi"][:n] - kd["phi"][n:]),
                             "bin": np.where(ok, (row * N_PHI + j) * ncls + cls, -1).astype(np.int32),
                             "q": wk["q"], "eta": wk["eta"], "phi": wk["phi"], "pos1": pos1,
                             "center": s["L"].kernel_center(s["MC"], s["kernel"], wk)})
    return pre


N_SUM = 9      # sums per bin: w, w m, w m^2, w m^3, w m^4, w Q, w Q^2, w m Q, w m^2 Q  (m measured from the nominal mass)
N_JK = 16      # groups of pairs; the derivatives are recomputed with each group left out, which gives their noise
SEED_JK = SEED + 900
# The estimate of the noise contribution has 15 degrees of freedom, so it is uncertain by about 40 per cent.
# Twice the estimate is taken off: a direction that is pure noise is then not read as seen by the data.
NOISE_FACTOR = 2.0
SEED_SYM = SEED + 950
CHARGE_SYMMETRIC = {"Z": False, "J": True}       # Z production is not symmetric under a swap of the charges
SUB_KEYS = ("jac", "jac_dev", "cov_pair", "stats", "weight_bin")
CFACS = (NOISE_FACTOR, 1.0, 0.0)                 # multiples of the noise contribution taken off: the reading, and two for comparison


def sums(res, w, pre, par):
    """The sums of every bin under the parameters par, added over the draws, separately for the N_JK groups of
    pairs: array (N_JK, bins, N_SUM).  Also the weight per cell inside the mass range of the recorded numbers
    of data events, and the number of invalid pairs."""
    cfg, n = RES[res], w["n"]
    per = N_PHI * N_CLS[res]
    nb = len(cfg["cells"]) * per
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
        tot += np.bincount(d["bin"][in_rng] // per, weights=w["w"][in_rng], minlength=tot.size)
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
    """d(statistics) / d(parameter) of every bin, for both binnings: arrays (bins, 3, 24), central differences
    with the same draws; and the change of each derivative when one group of pairs is left out: arrays
    (N_JK, bins, 3, 24).  Returns ({binning: jac}, {binning: dev}, largest number of invalid pairs)."""
    m_nom = RES[res]["m"]
    jac = {b: np.zeros((n_bins(res, b), 3, 4 * len(NAMES))) for b in BINNINGS}
    dev = {b: np.zeros((N_JK, n_bins(res, b), 3, 4 * len(NAMES))) for b in BINNINGS}
    bad = 0
    for g in groups:
        for k, name in enumerate(NAMES):
            h, p = STEP[name] * STEP_RES[res].get(name, 1.0) * scale, g * len(NAMES) + k
            sp, _, b1 = sums(res, w, pre, one_par(name, g, +h))
            sn, _, b2 = sums(res, w, pre, one_par(name, g, -h))
            for b in BINNINGS:
                spb, snb = binned(sp, res, b), binned(sn, res, b)
                tp, tn = spb.sum(axis=0), snb.sum(axis=0)
                jac[b][:, :, p] = (stats_of(tp, m_nom)[0] - stats_of(tn, m_nom)[0]) / (2.0 * h)
                for i in range(N_JK):
                    dev[b][i, :, :, p] = (stats_of(tp - spb[i], m_nom)[0] - stats_of(tn - snb[i], m_nom)[0]) / (2.0 * h) - jac[b][:, :, p]
            bad = max(bad, b1, b2)
    return jac, dev, bad


def run_resonance(res, stride, n_rep, full):
    """Baseline statistics, covariance per pair, weights, and the Jacobian of one resonance, in both binnings."""
    t0 = time.time()
    w = world(res, stride)
    pre = prepare(res, w, n_rep, SEED + {"Z": 0, "J": 10000}[res])
    s0, tot, bad0 = sums(res, w, pre, par_zero())
    jac, dev, bad = jacobian(res, w, pre)
    out = {"res": res, "n_pairs": int(w["n"]), "n_rep": int(n_rep), "stride": int(stride), "seed": int(SEED),
           "trial": TRIAL is not None, "cells": list(RES[res]["cells"]), "n_cls": int(N_CLS[res]),
           "weight_cell_range": tot / n_rep, "bins": {},
           "n_bad_kernel": int(pre["n_bad_kernel"]), "n_invalid_max": int(max(bad, bad0)),
           "n_eff_pairs": float(w["w"].sum() ** 2 / (w["w"] ** 2).sum())}
    tot_w = {}
    for b in BINNINGS:
        sb = binned(s0, res, b).sum(axis=0)
        st, cov = stats_of(sb, RES[res]["m"])
        out["bins"][b] = {"weight_bin": sb[:, 0] / n_rep, "stats": st, "cov_pair": cov, "jac": jac[b], "jac_dev": dev[b]}
        tot_w[b] = sb[:, 0]
    mb = out["bins"]["merged"]
    fin = np.isfinite(mb["jac"]).all(axis=(1, 2)) & np.isfinite(mb["stats"]).all(axis=1) & np.isfinite(mb["cov_pair"]).all(axis=(1, 2))
    if full:      # linearity: the information on each parameter of group 0 with steps twice as large over the nominal one
        j2 = jacobian(res, w, pre, scale=2.0, groups=(0,))[0]["merged"][:, :, :len(NAMES)]
        use = fin & np.isfinite(j2).all(axis=(1, 2))
        cinv = np.linalg.inv(mb["cov_pair"][use]) * tot_w["merged"][use][:, None, None]

        def info(j):
            return np.einsum("bi,bij,bj->", j, cinv, j)

        out["linearity"] = {name: float(info(j2[use][:, :, k]) / info(mb["jac"][use][:, :, k])) for k, name in enumerate(NAMES)}
    d_cols = [g * len(NAMES) + NAMES.index("d") for g in range(4)]
    a_cols = [g * len(NAMES) + NAMES.index("a") for g in range(4)]
    out["check_dq_dd"] = float(np.median(mb["jac"][fin][:, 2, d_cols].sum(axis=1)) / (2.0 / PT_REF))        # 1 without the window
    out["check_dmean_da"] = float(np.median(mb["jac"][fin][:, 0, a_cols].sum(axis=1) / (-mb["stats"][fin][:, 0])))  # below 1: the window is fixed
    if N_CLS[res] == 4:   # dQ/dd of the two groups in every class, in units of 1 / PT_REF; analytic: CLASS_DQ
        sp = out["bins"]["split"]
        fs = np.isfinite(sp["jac"]).all(axis=(1, 2)) & np.isfinite(sp["stats"]).all(axis=1) & (sp["weight_bin"] > 0)
        got = []
        for c in range(4):
            sel = fs & (np.arange(fs.size) % 4 == c)
            got.append([float(np.median(sp["jac"][sel][:, 2, d_cols[2 * g:2 * g + 2]].sum(axis=1)) * PT_REF) for g in (0, 1)])
        dev_max = float(np.max(np.abs(np.asarray(got) - np.asarray(CLASS_DQ))))
        out["check_dq_dd_by_class"] = {"got": got, "want": [list(v) for v in CLASS_DQ], "tol": CLASS_TOL,
                                       "max_dev": dev_max, "pass": bool(dev_max <= CLASS_TOL),
                                       "pairs_per_class": [float(sp["weight_bin"][np.arange(fs.size) % 4 == c].sum()) for c in range(4)]}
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


def fisher(block, binning, n_cell, groups, use_q, floor=(0.0, 0.0), inflate=None, debias=True, nuisance=False):
    """Fisher matrix of one resonance in one binning.  block: output of run_resonance; n_cell: data pairs per
    cell (inside the mass range), shared among the bins of the cell as in the simulated sample; floor: relative
    floors of the mean and of the sd, common to the bins of a cell; inflate: factor on the statistical
    covariance per cell (background).
    nuisance: one more parameter per group whose derivative is that of d of the group on the charge statistic
    and zero on the two mass statistics (a systematic effect on the charge statistic that looks like d).
    The derivatives come from a finite sample, and their noise adds to J^T C^-1 J.  The expected addition is
    (N_JK - 1) / N_JK times the sum over the groups of the same quadratic form of the leave-one-out changes of
    the derivatives.  Returns (matrix without any subtraction, number of bins used, the noise contribution)."""
    sub = block["bins"][binning]
    per = N_PHI * (int(block["n_cls"]) if binning == "split" else 1)
    mm = merge_matrix(groups)
    stackj = (arr(sub["jac"]) @ mm)[None]
    if debias and sub.get("jac_dev") is not None:
        stackj = np.concatenate([stackj, arr(sub["jac_dev"]) @ mm])
    if nuisance:
        extra = np.zeros(stackj.shape[:3] + (groups,))
        extra[:, :, 2, :] = stackj[:, :, 2, [g * len(NAMES) + NAMES.index("d") for g in range(groups)]]
        stackj = np.concatenate([stackj, extra], axis=3)
    cov1, st = arr(sub["cov_pair"]), arr(sub["stats"])
    wb, wc = arr(sub["weight_bin"]), arr(block["weight_cell_range"])
    npar = stackj.shape[3]
    fall = np.zeros((stackj.shape[0], npar, npar))
    n_used = 0
    kk = np.array([0, 1, 2] if use_q else [0, 1])               # mean, sd, (mean Q)
    nk = kk.size
    for c in range(len(block["cells"])):
        if not wc[c] > 0.0:
            continue
        bins = np.arange(c * per, (c + 1) * per)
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
    return fall[0], n_used, (N_JK - 1.0) / N_JK * fall[1:].sum(axis=0)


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


# ----------------------------------------------------------------------------- known answers
def toy_block(jac, cov1, n_cells, dev=None):
    sub = {"jac": jac, "cov_pair": cov1, "stats": np.ones((jac.shape[0], 3)), "weight_bin": np.ones(jac.shape[0])}
    if dev is not None:
        sub["jac_dev"] = dev
    return {"res": "Z", "cells": list(range(n_cells)), "n_cls": 1, "bins": {"merged": sub},
            "weight_cell_range": np.full(n_cells, float(N_PHI))}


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
    blk = toy_block(jac, cov1, 1)
    f = fisher(blk, "merged", [1200.0], 4, True)[0]
    want = 1200.0                                               # 12 bins x 100 pairs x (2^2 / 4)
    ok_f = bool(abs(f[0, 0] - want) <= 1e-6 and abs(f[1, 1] - want) <= 1e-6 and abs(f).sum() - f[0, 0] - f[1, 1] <= 1e-6)
    out["fisher_linear_model"] = [float(f[0, 0]), want, 1e-6, ok_f]
    sig = prior_sigma(4)
    rd = read_fisher(f, sig)
    want_rho = 1.0 / math.sqrt(1.0 + want * sig[0] ** 2)
    out["rho_formula"] = [float(rd["rho_par"][0]), want_rho, 1e-9, bool(abs(rd["rho_par"][0] - want_rho) <= 1e-9)]
    out["rho_unseen_parameter"] = [float(rd["rho_par"][2]), 1.0, 1e-12, bool(abs(rd["rho_par"][2] - 1.0) <= 1e-12)]
    f2 = fisher(blk, "merged", [1200.0], 4, True, floor=(1.0, 0.0))[0]    # a floor common to the 12 bins: one measurement of error m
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
    blk = toy_block(jac, np.tile(np.eye(3), (nb, 1, 1)), n_cells, devj)
    fr, _, bias = fisher(blk, "merged", [float(N_PHI * n_pair)] * n_cells, 4, True)
    want_raw = float(nb)                                         # every bin adds var(J) / (1 / n_pair) = 1
    out["noise_raw_information"] = [float(fr[0, 0]), want_raw, 0.15 * want_raw, bool(abs(fr[0, 0] - want_raw) <= 0.15 * want_raw)]
    out["noise_removed"] = [float(fr[0, 0] - bias[0, 0]), 0.0, 0.25 * want_raw, bool(abs(fr[0, 0] - bias[0, 0]) <= 0.25 * want_raw)]
    self_test_new(out, rng)
    out["all_pass"] = bool(all(v[3] for v in out.values()))
    return out


def self_test_new(out, rng):
    """Known answers of what is new against FSH1; adds its items to out."""
    # (e) a nuisance with the derivative of d on the charge statistic: after it is integrated out with a prior
    # of width t the information on d is I / (1 + I t^2)
    jac = np.zeros((N_PHI, 3, 4 * len(NAMES)))
    jac[:, 2, NAMES.index("d")] = 1.0                            # mean Q reads d_g0
    blk = toy_block(jac, np.tile(np.diag([4.0, 9.0, 1.0]), (N_PHI, 1, 1)), 1)
    fe = fisher(blk, "merged", [1200.0], 2, True, nuisance=True)[0]
    sig2 = prior_sigma(2)
    got = reduce_matrix(fe, sig2, 0.05)[0][NAMES.index("d"), NAMES.index("d")]
    want_n = 1200.0 / (1.0 + 1200.0 * 0.05 ** 2)
    out["nuisance_integrated_out"] = [float(got), want_n, 1e-6, bool(fe.shape == (14, 14) and abs(got - want_n) <= 1e-6)]
    # (f) the two offsets together: a matrix that sees only their difference
    names = par_names(2)
    i0, i1 = names.index("d_g0"), names.index("d_g1")
    fd = np.zeros((12, 12))
    kval = 1.0e8
    fd[i0, i0] = fd[i1, i1] = kval
    fd[i0, i1] = fd[i1, i0] = -kval
    dp = d_plane(fd, sig2)
    pr = 0.5 * (1.0 / sig2[i0] ** 2 + 1.0 / sig2[i1] ** 2)
    want_o = math.sqrt(pr / (pr + 2.0 * kval))
    out["d_same_unseen"] = [float(dp["same"]), 1.0, 1e-12, bool(abs(dp["same"] - 1.0) <= 1e-12)]
    out["d_opposite_seen"] = [float(dp["opposite"]), want_o, 1e-9, bool(abs(dp["opposite"] - want_o) <= 1e-9)]
    # (g) the classes of a bin added up
    sm = rng.standard_normal((3, 2 * N_PHI * 4, N_SUM))
    ref = np.stack([sm[:, 4 * b:4 * b + 4].sum(axis=1) for b in range(2 * N_PHI)], axis=1)
    dm = float(np.max(np.abs(binned(sm, "Z", "merged") - ref)))
    out["classes_added_up"] = [dm, 0.0, 1e-12, bool(dm <= 1e-12 and binned(sm, "Z", "split") is sm and N_CLS["Z"] == 4)]


# ----------------------------------------------------------------------------- steps
def data_counts():
    """Numbers of data pairs per cell: Z (exactly two muons); J/psi signal for exactly two muons, with the
    background over signal."""
    dz, dj = T.load_json(P_DZ), T.load_json(P_DJ)
    return {"Z": [float(T.get(dz, "data", "cell_class_counts", str(c), "N2")) for c in RES["Z"]["cells"]],
            "J_N2": [float(T.get(dj, "central", str(c), "N2", "sig")) for c in RES["J"]["cells"]],
            "J_N2_bs": [float(T.get(dj, "central", str(c), "N2", "bs")) for c in RES["J"]["cells"]]}


def run_s1():
    t0 = time.time()
    out = {"step": "S1", "script_sha256": TASK.script_sha256(), "frozen": TASK.hashes(),
           "env": T.env_versions(("numpy", "scipy", "torch")), "seed": SEED, "trial": TRIAL is not None}
    out["K1"] = T.check_inputs(P_INPUTS)
    wz, wj = world_z(1), world("J")
    k2 = {"z_n_world": int(wz["n_world"]), "z_n": int(wz["n"]), "j_n": int(wj["n"]), "j_n_file": int(wj["n_file"])}
    k2["pass"] = bool(k2["z_n_world"] == N_Z_WORLD and k2["z_n"] == N_Z and k2["j_n"] == 19914)
    out["K2"] = k2
    st = self_test()
    out["K3"] = {"items": T.plain(st), "n_items": len(st) - 1, "pass": bool(st["all_pass"])}
    dc = data_counts()
    out["K4"] = {"z_total": float(sum(dc["Z"])), "j_n2_total": float(sum(dc["J_N2"])),
                 "pass": bool(sum(dc["Z"]) == 5138589.0 and all(v > 0 for v in dc["J_N2"]))}
    ref = fsh1_base()
    out["K5"] = {"fsh1_seed": ref["seed"], "fsh1_d_err": ref["d_err"], "pass": bool(ref["seed"] == 40266001 and not ref["trial"])}
    out["criteria"] = {k: bool(out[k]["pass"]) for k in ("K1", "K2", "K3", "K4", "K5")}
    out["all_pass"] = bool(all(out["criteria"].values()))
    out["wall_s"] = time.time() - t0
    T.write_json(P_S1, out)
    return {"json": P_S1, "summary": "all_pass={} 判据={}".format(out["all_pass"], out["criteria"])}


def run_smoke():
    t0 = time.time()
    TASK.freeze_check(P_S1)
    recs = {}
    for res, stride, n_rep in (("Z", 20, 2), ("J", 4, 6)):
        blk = run_resonance(res, stride, n_rep, full=False)
        rec = {"n_pairs": blk["n_pairs"], "wall_s": blk["wall_s"]}
        for b in BINNINGS:
            f, n_used, bias = fisher(blk, b, [1.0e5] * len(blk["cells"]), 2, True, nuisance=True)
            rec[b] = {"bins_used": n_used, "finite": bool(np.isfinite(f).all() and np.isfinite(bias).all()), "trace": float(np.trace(f))}
            print("smoke {} {} pairs {} bins used {} finite {}".format(res, b, blk["n_pairs"], n_used, rec[b]["finite"]))
        recs[res] = rec
    ok = bool(all(r[b]["finite"] and r[b]["bins_used"] > 0 for r in recs.values() for b in BINNINGS))
    T.write_json(P_SMOKE, {"runs": recs, "pass": ok, "script_sha256": TASK.script_sha256(), "wall_s": time.time() - t0})
    if not ok:
        raise RuntimeError("smoke: a Fisher matrix is not finite or no bin is used")
    return {"json": P_SMOKE, "summary": "pass={}".format(ok)}


def calibration(blk):
    """Single-parameter errors of the Z block at the size of world F, merged binning, without the charge
    statistic, against the recorded errors of FND6b (which used fitted peaks and widths)."""
    n_world = np.asarray(blk["weight_cell_range"])
    raw, _, bias = fisher(blk, "merged", n_world, 2, False)
    f = raw - NOISE_FACTOR * bias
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
    summary = "{} 对，每对 {} 次抽样，导数有限的格（不分 / 分）{} / {}，步长加倍后信息量之比 {}，dQ/dd 对解析值 {:.3f}，{:.0f} s".format(
        blk["n_pairs"], blk["n_rep"], *(int(np.isfinite(blk["bins"][b]["jac"]).all(axis=(1, 2)).sum()) for b in BINNINGS),
        {k: round(v, 2) for k, v in blk["linearity"].items()}, blk["check_dq_dd"], blk["wall_s"])
    fail = None
    if res == "Z":
        blk["calibration"] = calibration(blk)
        summary += "；与 FND6b 的单参数误差之比 {}；四类里 dQ/dd（单位 1/45）{}，与解析值最大相差 {:.3f}".format(
            {k: round(v, 2) for k, v in blk["calibration"]["ratio"].items()},
            [[round(v, 2) for v in row] for row in blk["check_dq_dd_by_class"]["got"]], blk["check_dq_dd_by_class"]["max_dev"])
        if not blk["calibration"]["pass"]:
            fail = "calibration against FND6b is outside the band {}".format(BAND)
        elif not blk["check_dq_dd_by_class"]["pass"]:
            fail = "dQ/dd by class is further than {} from the analytic values".format(CLASS_TOL)
    blk["script_sha256"] = TASK.script_sha256()
    T.write_json(P_S2[res], blk)
    if fail:
        raise RuntimeError(fail)
    return {"json": P_S2[res], "summary": summary}


def non_negative(f, sig):
    """The noise-corrected matrix of one resonance with its negative eigenvalues (in units of the prior) set to
    zero, and how many there were: a noisy resonance must not take information away from the other one."""
    lam, vec, n_neg = spectrum(f, sig)
    u = vec / sig[:, None]
    return (u * lam) @ u.T, n_neg


def reduce_matrix(m, sig, sigma_q=None):
    """A noise-corrected matrix of one resonance with its negative eigenvalues (in units of the prior) set to
    zero.  If it carries nuisance columns after the parameters, each nuisance gets a Gaussian prior of width
    sigma_q (in units of d) and is integrated out.  Returns (matrix of the parameters, negative eigenvalues)."""
    npar = sig.size
    if m.shape[0] == npar:
        return non_negative(m, sig)
    dsig = sig[[g * len(NAMES) + NAMES.index("d") for g in range(m.shape[0] - npar)]]
    mp, n_neg = non_negative(m, np.concatenate([sig, dsig]))
    a, b, d = mp[:npar, :npar], mp[:npar, npar:], mp[npar:, npar:]
    return a - b @ np.linalg.solve(d + np.eye(d.shape[0]) / sigma_q ** 2, b.T), n_neg


def d_plane(f, sig):
    """How well the data fix the two offsets d_g0, d_g1 together (two groups): posterior over prior sd for a
    move of both by the same amount, and by opposite amounts, with the other combination held and the other
    ten parameters integrated out with their priors.  1 exactly if the data do not see the move."""
    names = par_names(2)
    idd = [names.index("d_g0"), names.index("d_g1")]
    oth = [i for i in range(sig.size) if i not in idd]
    foo = f[np.ix_(oth, oth)] + np.diag(1.0 / sig[oth] ** 2)
    sch = f[np.ix_(idd, idd)] - f[np.ix_(idd, oth)] @ np.linalg.solve(foo, f[np.ix_(oth, idd)])
    out = {}
    for key, e in (("same", (1.0, 1.0)), ("opposite", (1.0, -1.0))):
        e = np.asarray(e) / math.sqrt(2.0)
        info = max(float(e @ sch @ e), 0.0)
        prior = float(np.sum(e * e / sig[idd] ** 2))
        out[key] = math.sqrt(prior / (prior + info))
    return out


def scenario(blocks, dc, sets, binning, use_q, sigma_q):
    """Fisher matrices of a set of resonances (two groups) with 2, 1 and 0 times the noise contribution taken
    off, each resonance made non-negative before the sum.  binning applies to the Z; the J/psi is always merged.
    sigma_q > 0: a systematic effect of that size (units of d) on the charge statistic of the Z, shaped like d."""
    sig = prior_sigma(2)
    f = {c: np.zeros((sig.size, sig.size)) for c in CFACS}
    n_neg = 0
    for res in sets:
        if res == "Z":
            args = (blocks["Z"], binning, dc["Z"], 2, use_q, (0.0, 0.0), None)
        else:
            args = (blocks["J"], "merged", dc["J_N2"], 2, use_q, BASE_FLOOR, [1.0 + 2.0 * b for b in dc["J_N2_bs"]])
        nuis = bool(res == "Z" and use_q and sigma_q > 0.0)
        raw, _, bias = fisher(*args, nuisance=nuis)
        for c in CFACS:
            m, nn = reduce_matrix(raw - c * bias, sig, sigma_q if nuis else None)
            f[c] = f[c] + m
            n_neg += nn if c == NOISE_FACTOR else 0
    return f, sig, n_neg


def intrinsic_offset(block):
    """The offset d per group that the baseline of the charge statistic in the simulated Z sample would be read
    as (weighted least squares of the baseline mean Q on dQ/dd of the two groups, merged binning), with the
    error that the size of the simulated sample gives it."""
    sub = block["bins"]["merged"]
    names = par_names(2)
    u = (arr(sub["jac"]) @ merge_matrix(2))[:, 2][:, [names.index("d_g0"), names.index("d_g1")]]
    q0, vq, wb = arr(sub["stats"])[:, 2], arr(sub["cov_pair"])[:, 2, 2], arr(sub["weight_bin"])
    ok = np.isfinite(u).all(axis=1) & np.isfinite(q0) & np.isfinite(vq) & (vq > 0.0) & (wb > 0.0)
    wgt = wb[ok] / vq[ok]
    amat = u[ok].T @ (wgt[:, None] * u[ok])
    val = np.linalg.solve(amat, u[ok].T @ (wgt * q0[ok]))
    return {"d_equivalent": [float(v) for v in val], "error_from_sample_size": [float(v) for v in np.sqrt(np.diag(np.linalg.inv(amat)))],
            "bins": int(np.count_nonzero(ok))}


def fsh1_base():
    """What FSH1 recorded for its base scenarios (two groups, exactly two muons, base floors, prior scale 1,
    with the charge statistic)."""
    d = T.load_json(P_F1)
    out = {"seed": int(d["frozen"]["seed"]), "trial": bool(d["frozen"]["trial"])}
    for sets in ("Z", "ZJ"):
        hit = [r for r in d["scenarios"] if r["groups"] == 2 and r["sets"] == sets and r["jpsi_class"] == "N2" and r["charge_statistic"]
               and r["prior_scale"] == 1.0 and (sets == "Z" or (r["floor_peak"] == BASE_FLOOR[0] and r["floor_width"] == BASE_FLOOR[1]))]
        if len(hit) != 1:
            raise RuntimeError("FSH1 base scenario {}: {} matches".format(sets, len(hit)))
        out[sets] = {"names": list(hit[0]["names"]), "rho_par": [float(v) for v in hit[0]["rho_par"]],
                     "post_err": [float(v) for v in hit[0]["post_err"]]}
    names = out["ZJ"]["names"]
    out["d_err"] = [out["ZJ"]["post_err"][names.index(n)] for n in ("d_g0", "d_g1")]
    return out


def verdict(with_two, with_one):
    """A prediction counts only if the readings with twice and with once the noise taken off agree."""
    return "holds" if with_two and with_one else ("fails" if not with_two and not with_one else "undecided")


def predictions(scen, intrinsic, ref):
    """The five predictions of the design notes (written before any run of this script)."""
    def get(sets, binning, use_q, sigma_q=0.0):
        return pick(scen, sets=sets, binning=binning, charge_statistic=use_q, sigma_q=sigma_q)

    out = {}
    r = get("Z", "split", False)
    out["R1"] = {"rho_opposite": r["d_opposite"], "verdict": verdict(r["d_opposite"]["2"] < RHO_DATA, r["d_opposite"]["1"] < RHO_DATA)}
    out["R2"] = {"rho_same": r["d_same"], "verdict": verdict(r["d_same"]["2"] > RHO_PRIOR, r["d_same"]["1"] > RHO_PRIOR)}
    small = bool(all(abs(v) < e for v, e in zip(intrinsic["d_equivalent"], ref["d_err"])))
    out["R3"] = {"d_equivalent": intrinsic["d_equivalent"], "error_from_sample_size": intrinsic["error_from_sample_size"],
                 "fsh1_d_err": ref["d_err"], "verdict": "holds" if small else "fails"}
    rows, ok = [], {"2": True, "1": True}
    for binning in BINNINGS:
        lo, hi = get("ZJ", binning, True, 1.0e-3), get("ZJ", binning, True, 3.0e-3)
        i = lo["names"].index("d_g0")
        rows.append({"binning": binning, "rho_d_g0_at_1e-3": [lo["rho_par"][i], lo["rho_par_c1"][i]],
                     "rho_d_g0_at_3e-3": [hi["rho_par"][i], hi["rho_par_c1"][i]]})
        ok["2"] = ok["2"] and lo["rho_par"][i] < RHO_DATA < hi["rho_par"][i]
        ok["1"] = ok["1"] and lo["rho_par_c1"][i] < RHO_DATA < hi["rho_par_c1"][i]
    out["R4"] = {"rows": rows, "verdict": verdict(ok["2"], ok["1"])}
    b = get("ZJ", "merged", True)
    moved = [n for n, x, y in zip(b["names"], ref["ZJ"]["rho_par"], b["rho_par"]) if tier(x) != tier(y)]
    moved1 = [n for n, x, y in zip(b["names"], ref["ZJ"]["rho_par"], b["rho_par_c1"]) if tier(x) != tier(y)]
    out["R5"] = {"tier_changed": moved, "tier_changed_with_one": moved1, "verdict": verdict(not moved, not moved1)}
    return out


def run_s3():
    TASK.freeze_check(P_S1)
    blocks = {k: T.load_json(P_S2[k]) for k in ("Z", "J")}
    for k, b in blocks.items():
        if b["script_sha256"] != TASK.script_sha256() or b["stride"] != 1:
            raise RuntimeError("block {} was not written by this script at full size".format(k))
        b["weight_cell_range"] = arr(b["weight_cell_range"])
        for sub in b["bins"].values():
            for key in SUB_KEYS:
                sub[key] = arr(sub[key])
    if not (blocks["Z"]["calibration"]["pass"] and blocks["Z"]["check_dq_dd_by_class"]["pass"]):
        raise RuntimeError("a check of S2_Z did not pass")
    dc = data_counts()
    names = par_names(2)
    scen = []
    for sets in ("Z", "J", "ZJ"):
        for binning in (BINNINGS if "Z" in sets else ("merged",)):
            for use_q in (True, False):
                for sigma_q in (FLOOR_Q if (use_q and "Z" in sets) else (0.0,)):
                    f, sig, n_neg = scenario(blocks, dc, sets, binning, use_q, sigma_q)
                    rd = {c: read_fisher(f[c], sig) for c in CFACS}
                    dp = {c: d_plane(f[c], sig) for c in CFACS}
                    main = rd[NOISE_FACTOR]
                    scen.append({"sets": sets, "binning": binning, "charge_statistic": use_q, "sigma_q": sigma_q, "names": names,
                                 "prior": sig, "rho_par": main["rho_par"], "rho_par_c1": rd[1.0]["rho_par"],
                                 "rho_par_raw": rd[0.0]["rho_par"], "post_err": main["post_err"], "post_cov": main["post_cov"],
                                 "rho_directions": np.sort(main["rho"]), "n_negative": n_neg,
                                 "n_data": int(np.sum(main["rho"] < RHO_DATA)), "n_prior": int(np.sum(main["rho"] > RHO_PRIOR)),
                                 "d_same": {"2": dp[NOISE_FACTOR]["same"], "1": dp[1.0]["same"], "0": dp[0.0]["same"]},
                                 "d_opposite": {"2": dp[NOISE_FACTOR]["opposite"], "1": dp[1.0]["opposite"], "0": dp[0.0]["opposite"]}})
    ref = fsh1_base()
    intrinsic = intrinsic_offset(blocks["Z"])
    rep = {}
    for sets in ("Z", "ZJ"):
        now = pick(scen, sets=sets, binning="merged", charge_statistic=True, sigma_q=0.0)
        diff = [abs(x - y) for x, y in zip(ref[sets]["rho_par"], now["rho_par"])]
        rep[sets] = {"fsh1_rho_par": ref[sets]["rho_par"], "rho_par": now["rho_par"], "max_abs_diff": max(diff),
                     "tier_changed": [n for n, x, y in zip(names, ref[sets]["rho_par"], now["rho_par"]) if tier(x) != tier(y)]}
    out = {"scenarios": scen, "predictions": predictions(scen, intrinsic, ref), "intrinsic": intrinsic, "replication": rep,
           "fsh1": ref, "noise_factor": NOISE_FACTOR, "data_counts": dc, "calibration": blocks["Z"]["calibration"],
           "check_dq_dd_by_class": blocks["Z"]["check_dq_dd_by_class"], "base_floor": list(BASE_FLOOR),
           "prior": {k: list(v) for k, v in PRIOR.items()},
           "frozen": {"step": STEP, "n_min": N_MIN, "rho_data": RHO_DATA, "rho_prior": RHO_PRIOR, "seed": SEED, "trial": TRIAL is not None,
                      "floor_q": list(FLOOR_Q), "eta_class_edge": EDGES4[2]},
           "script_sha256": TASK.script_sha256()}
    T.write_json(P_S3, out)
    print(TASK.write_block(block_lines(out, blocks)))
    return {"json": P_S3, "summary": "{} 个情形；收尾块写出".format(len(scen))}


def pick(scen, **kw):
    for r in scen:
        if all(r[k] == v for k, v in kw.items()):
            return r
    raise KeyError(str(kw))


SETS_CN = {"Z": "只用 Z", "J": "只用 J/ψ", "ZJ": "两者"}
BIN_CN = {"merged": "不分", "split": "分"}
VERDICT_CN = {"holds": "成立", "fails": "不成立", "undecided": "判不了"}


def three(v):
    return "{:.3f} / {:.3f} / {:.3f}".format(v["2"], v["1"], v["0"])


def block_lines(out, blocks):
    scen, pred = out["scenarios"], out["predictions"]
    lines = ["FSH2：情形 {} 个；种子 {}{}".format(len(scen), out["frozen"]["seed"], "（试算）" if out["frozen"]["trial"] else "")]
    lines.append("样本：Z {} 对 × {} 次抽样；J/ψ {} 对 × {}（有效 {:.0f} 对）".format(
        blocks["Z"]["n_pairs"], blocks["Z"]["n_rep"], blocks["J"]["n_pairs"], blocks["J"]["n_rep"], blocks["J"]["n_eff_pairs"]))
    cal = out["calibration"]
    lines.append("与 FND6b 单参数误差之比（世界 F 的大小，不分格，不用电荷量；应在 {} 到 {} 之间）：{}；通过 {}".format(
        BAND[0], BAND[1], {k: round(v, 2) for k, v in cal["ratio"].items()}, cal["pass"]))
    lines.append("线性度（第 0 组，步长加倍后单参数信息量之比，应接近 1）：Z {}；J/ψ {}".format(
        {k: round(v, 2) for k, v in blocks["Z"]["linearity"].items()}, {k: round(v, 2) for k, v in blocks["J"]["linearity"].items()}))
    cq = out["check_dq_dd_by_class"]
    lines.append("dQ/dd 对解析值 2/45 之比（不分格）：Z {:.3f}；J/ψ {:.3f}".format(blocks["Z"]["check_dq_dd"], blocks["J"]["check_dq_dd"]))
    lines.append("Z 按（正 μ 的组，负 μ 的组）分四类后 dQ/dd（单位 1/45；每类：对 d_g0、对 d_g1）：{}；解析值 {}；最大相差 {:.3f}（限 {}）；通过 {}".format(
        [[round(v, 3) for v in row] for row in cq["got"]], cq["want"], cq["max_dev"], cq["tol"], cq["pass"]))
    lines.append("四类各有多少对（模拟，每次抽样）：{}".format([round(v) for v in cq["pairs_per_class"]]))
    lines.append("== 两组 d 一起的读数。ρ 三个数：扣两倍噪声 / 扣一倍 / 不扣。其余十个参数按先验积掉；数据看不到的方向 ρ 是 1")
    lines.append("每行：数据 | Z 的分格 | 电荷量 | 同向 ρ | 反向 ρ | d_g0、d_g1 各自的 ρ（扣两倍）| 后验误差")
    for sets in ("Z", "J", "ZJ"):
        for binning in (BINNINGS if "Z" in sets else ("merged",)):
            for use_q in (False, True):
                r = pick(scen, sets=sets, binning=binning, charge_statistic=use_q, sigma_q=0.0)
                i = [r["names"].index(n) for n in ("d_g0", "d_g1")]
                lines.append("{} | {} | {} | {} | {} | {:.3f} {:.3f} | {:.2e} {:.2e}".format(
                    SETS_CN[sets], BIN_CN[binning] if "Z" in sets else "-", "含" if use_q else "不含", three(r["d_same"]), three(r["d_opposite"]),
                    r["rho_par"][i[0]], r["rho_par"][i[1]], r["post_err"][i[0]], r["post_err"][i[1]]))
    lines.append("== 电荷量的系统误差扫描（只加在 Z 的电荷量上，形状与 d 相同，σ_Q 用 d 的单位）")
    lines.append("每行：数据 | Z 的分格 | σ_Q | d_g0 的 ρ（扣两倍 / 扣一倍）| d_g1 的 ρ（同）| 同向 ρ（三个数）| d 的后验误差")
    for sets in ("Z", "ZJ"):
        for binning in BINNINGS:
            for sq in FLOOR_Q:
                r = pick(scen, sets=sets, binning=binning, charge_statistic=True, sigma_q=sq)
                i = [r["names"].index(n) for n in ("d_g0", "d_g1")]
                lines.append("{} | {} | {:.0e} | {:.3f} / {:.3f} | {:.3f} / {:.3f} | {} | {:.2e} {:.2e}".format(
                    SETS_CN[sets], BIN_CN[binning], sq, r["rho_par"][i[0]], r["rho_par_c1"][i[0]], r["rho_par"][i[1]], r["rho_par_c1"][i[1]],
                    three(r["d_same"]), r["post_err"][i[0]], r["post_err"][i[1]]))
    it = out["intrinsic"]
    lines.append("== 模拟里 Z 的电荷量基线折算成 d：g0 {:+.2e} ± {:.1e}；g1 {:+.2e} ± {:.1e}（± 来自模拟样本的大小；用了 {} 个格）；FSH1 里 d 的后验误差 {:.2e}、{:.2e}".format(
        it["d_equivalent"][0], it["error_from_sample_size"][0], it["d_equivalent"][1], it["error_from_sample_size"][1], it["bins"],
        out["fsh1"]["d_err"][0], out["fsh1"]["d_err"][1]))
    lines.append("== 与 FSH1 的对照（新种子；两组、不分格、含电荷量、σ_Q = 0）")
    for sets in ("Z", "ZJ"):
        rp = out["replication"][sets]
        lines.append("{}：ρ 最大相差 {:.3f}；分档不同的参数：{}".format(SETS_CN[sets], rp["max_abs_diff"], "，".join(rp["tier_changed"]) or "无"))
    rz, rb = out["replication"]["Z"], out["replication"]["ZJ"]
    lines.append("每行：参数 | 只用 Z：FSH1 的 ρ → 本次 | 两者：FSH1 的 ρ → 本次 | 两者时本次的分档")
    for i, name in enumerate(out["scenarios"][0]["names"]):
        lines.append("{} | {:.3f} → {:.3f} | {:.3f} → {:.3f} | {}".format(
            name, rz["fsh1_rho_par"][i], rz["rho_par"][i], rb["fsh1_rho_par"][i], rb["rho_par"][i], tier(rb["rho_par"][i])))
    base = pick(scen, sets="ZJ", binning="merged", charge_statistic=True, sigma_q=0.0)
    moved = ["{} {:.3f}→{:.3f}→{:.3f}".format(n, a, b, c) for n, a, b, c in
             zip(base["names"], base["rho_par_raw"], base["rho_par_c1"], base["rho_par"]) if abs(a - c) > 0.05]
    lines.append("受样本量限制的参数（两者、不分格；ρ：不扣噪声→扣一倍→扣两倍；首尾相差超过 0.05 才列）：{}；置零的负本征值 {} 个".format(
        "，".join(moved) if moved else "无", base["n_negative"]))
    lines.append("== 预测（写于本脚本任何一次运行之前；扣两倍与扣一倍噪声的判定一致才算，否则记判不了）")
    lines.append("R1 分格、不含电荷量、只用 Z：反向 ρ {}（预测 < {}）：{}".format(three(pred["R1"]["rho_opposite"]), RHO_DATA, VERDICT_CN[pred["R1"]["verdict"]]))
    lines.append("R2 同一情形：同向 ρ {}（预测 > {}）：{}".format(three(pred["R2"]["rho_same"]), RHO_PRIOR, VERDICT_CN[pred["R2"]["verdict"]]))
    lines.append("R3 电荷量基线折算成 d 的绝对值都小于 FSH1 的 d 误差：{}".format(VERDICT_CN[pred["R3"]["verdict"]]))
    for row in pred["R4"]["rows"]:
        lines.append("R4 两者、含电荷量、{}格：d_g0 的 ρ 在 σ_Q = 1e-3 时 {:.3f} / {:.3f}，3e-3 时 {:.3f} / {:.3f}（扣两倍 / 扣一倍；预测前者 < {} < 后者）".format(
            BIN_CN[row["binning"]], row["rho_d_g0_at_1e-3"][0], row["rho_d_g0_at_1e-3"][1], row["rho_d_g0_at_3e-3"][0], row["rho_d_g0_at_3e-3"][1], RHO_DATA))
    lines.append("R4 判定：{}".format(VERDICT_CN[pred["R4"]["verdict"]]))
    lines.append("R5 基准情形十二个参数的分档与 FSH1 相同：分档不同的参数 {}（扣一倍时 {}）：{}".format(
        "，".join(pred["R5"]["tier_changed"]) or "无", "，".join(pred["R5"]["tier_changed_with_one"]) or "无", VERDICT_CN[pred["R5"]["verdict"]]))
    lines.append("OUT 下文件：{}".format(", ".join(TASK.out_files())))
    return lines


EXPECT = {
    "S1": "十三项输入 sha256 相符；Z 的世界 438168 / 385185；层的公式、协方差、Fisher 矩阵、多余参数、同向反向读数的已知答案通过；数据的事例数与 FSH1 的记录读到；all_pass 为真",
    "smoke": "Z 与 J/ψ 各用小样本走一遍，两种分格的 Fisher 矩阵都是有限数",
    "S2_Z": "Z 的导数与协方差写出；与 FND6b 的单参数误差之比在 0.5 到 2 之间；四类里 dQ/dd 与解析值相差不超过 0.2",
    "S2_J": "J/ψ 的导数与协方差写出",
    "S3": "S3_fisher.json 与 FSH2_CLOSING_BLOCK.txt 写出",
}
STEPS = {"S1": run_s1, "smoke": run_smoke, "S2_Z": lambda: run_s2("Z"), "S2_J": lambda: run_s2("J"), "S3": run_s3}

if __name__ == "__main__":
    sys.exit(T.run_steps(TASK, STEPS, EXPECT))
