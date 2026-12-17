# -*- coding: utf-8 -*-
"""Probe (my reading of the formal G3-r files; numbers not to be quoted): what the twelve errors become when the
model samples grow.

In G3-r the error of a parameter at the data's sample size is V_tot = V_stat + V_m, where V_m is the scatter of
200 independent models projected onto the parameters (g3fit3.algebra).  Each model is built from the truth pool:
Z 812,985 pairs, J/psi 19,914 pairs with an effective size of 7,632.  Here the stored sums of those 200 models
(studies/G3-r/parts/vm_*.npz) are turned into the statistics vector again, and the scatter is split into the
part that comes from the Z rows and the part that comes from the J/psi rows.  The two sets of models are
independent, so V_m = V_m(Z) + V_m(J) up to a cross term that is noise.

Known answer: with nothing split, V_m must reproduce the one stored in config_D.npz.

Then a SCALING ESTIMATE, not a rebuilt configuration: V_m(Z) / fZ + V_m(J) / fJ, with fZ = 36,646,427 / 812,985
(stored rows of ZTG1 over the old pool) and fJ = 1000 (the new J/psi sample has 51 million rows above the
steps against an effective 7,632; its effective size after weighting is not known yet, so 1000 is a round
lower guess and the J/psi part is also shown at fJ = 100).  It keeps the cells, statistics and data counts of
G3-r; with the pairs below the trigger steps dropped the J/psi cells change (G3-r used cells 1, 2, 6, 7, 11, 12,
16, 17; cells 3, 8, 13, 18 were unused), which only a rebuilt configuration can answer.

Written before looking (2026-11-28, 02:50):
 E0  the known answer holds to a relative 1e-8.
 E1  the cross term is below 20% of V_m on the diagonal for every parameter.
 E2  for a, d and eps the Z part is the larger one in both groups; for kappa of the barrel the J/psi part is.
     Probability 0.5 (I do not know which resonance carries the model noise).
 E3  after the scaling, total over statistical error is below 1.15 for every parameter.  Probability 0.7.

usage: python -B errors_with_new_samples.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(os.path.dirname(os.path.dirname(HERE)), "studies", "G3-r", "parts")
PARS = ("a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1")


def stats(sm):
    """mean, variance with divisor n - 1, mean Q per bin; as g3fit3.stats_core without the nominal mass."""
    with np.errstate(divide="ignore", invalid="ignore"):
        s0, n = sm[..., 0], sm[..., 9]
        mu, m2, q1 = sm[..., 1] / s0, sm[..., 2] / s0, sm[..., 5] / s0
        var = m2 - mu * mu
        unb = np.where(n > 1.0, var * n / (n - 1.0), np.nan)
    return np.stack([mu, unb, q1], axis=-1)


def main():
    cfg = np.load(os.path.join(PARTS, "config_D.npz"), allow_pickle=True)
    vm = [np.load(os.path.join(PARTS, f)) for f in ("vm_000_100.npz", "vm_100_200.npz")]
    cols = []
    for res in ("Z", "J"):
        sm = np.concatenate([v[res] for v in vm])                       # (200, bins, 10)
        st = stats(sm)[:, cfg["used_" + res], :]                         # (200, used bins, 3)
        cols.append(st.reshape(st.shape[0], -1))
    nz = cols[0].shape[1]
    ms = np.concatenate(cols, axis=1)
    dev = ms - ms.mean(axis=0)
    proj = (cfg["Ainv"] @ cfg["J"].T @ np.linalg.inv(cfg["C"])).T        # dth = dev @ proj
    n = dev.shape[0]
    vm_of = lambda d: (d @ proj).T @ (d @ proj) / (n - 1.0)
    dz, dj = dev.copy(), dev.copy()
    dz[:, nz:] = 0.0
    dj[:, :nz] = 0.0
    v_all, v_z, v_j = vm_of(dev), vm_of(dz), vm_of(dj)
    ka = float(np.max(np.abs(v_all - cfg["V_m"])) / np.max(np.abs(cfg["V_m"])))
    f_z = 36646427.0 / 812985.0
    res = {"known_answer_relative_difference": ka, "rows_Z": int(nz), "rows_J": int(ms.shape[1] - nz), "scale_Z": f_z, "parameters": {}}
    sd = lambda v: np.sqrt(np.clip(np.diag(v), 0, None))
    st, tot = sd(cfg["V_stat"]), sd(cfg["V_tot"])
    new1000, new100 = sd(cfg["V_stat"] + v_z / f_z + v_j / 1000.0), sd(cfg["V_stat"] + v_z / f_z + v_j / 100.0)
    only_z = sd(cfg["V_stat"] + v_z / f_z + v_j)
    print("known answer, V_m rebuilt against stored: relative difference %.2e" % ka)
    print("%-9s %9s %9s %9s %6s | %9s %9s %7s | %7s %7s %7s" % ("par", "stat", "model Z", "model J", "cross", "total", "new", "new/st", "fJ=100", "only Z", "old/st"))
    for i, p in enumerate(PARS):
        cross = (v_all[i, i] - v_z[i, i] - v_j[i, i]) / v_all[i, i]
        res["parameters"][p] = {"statistical": float(st[i]), "model_part_from_Z": float(np.sqrt(v_z[i, i])), "model_part_from_Jpsi": float(np.sqrt(v_j[i, i])),
                                "cross_term_share": float(cross), "total_in_G3r": float(tot[i]), "scaled_estimate": float(new1000[i]),
                                "scaled_over_statistical": float(new1000[i] / st[i]), "scaled_with_fJ_100_over_statistical": float(new100[i] / st[i]),
                                "only_Z_enlarged_over_statistical": float(only_z[i] / st[i]), "old_total_over_statistical": float(tot[i] / st[i])}
        print("%-9s %9.2e %9.2e %9.2e %+6.2f | %9.2e %9.2e %7.3f | %7.3f %7.3f %7.2f" % (
            p, st[i], np.sqrt(v_z[i, i]), np.sqrt(v_j[i, i]), cross, tot[i], new1000[i], new1000[i] / st[i], new100[i] / st[i], only_z[i] / st[i], tot[i] / st[i]))
    with open(os.path.join(HERE, "errors_with_new_samples.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
