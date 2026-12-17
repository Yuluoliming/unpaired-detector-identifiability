# -*- coding: utf-8 -*-
"""Third independent review of section 6: check 1.  Reviewer's check, not a result.

Recomputes, with code written for this review (nothing imported from g3fit*.py), from the raw sums in
parts3\\ref1.npz, ref2.npz and vm_*.npz of the third sandbox:
  statistics (mean, variance with n - 1, Q), derivatives (central differences), C (delta method), the table of
  bins, F, A (cross product), V_stat, V_m (200 models), V_tot, delivered error, rho
and compares them with what the sandbox stored in config_K.npz, config_Z.npz, config_S.npz.
Also: the lines of 6.6, the constants 29.8, 5.68, lambda_0; single-parameter errors for known answer 0(g).
Reads only; writes check1_output.json next to this file.
"""
import glob
import json
import os
import sys

import numpy as np
from scipy import optimize as sopt
from scipy import stats as sps

try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

HERE = os.path.dirname(os.path.abspath(__file__))
PARTS = os.path.join(os.path.dirname(HERE), "2026-11-22_g3_fit_sandbox", "parts3")
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
PRIOR = np.array([2e-3, 0.15, 2e-3, 2e-3, 2e-3, 3e-3, 2e-3, 0.15, 8e-3, 8e-3, 2e-2, 3e-3])     # section 4
STEP = {"a": 1e-4, "kappa": 2e-2, "c": 2e-4, "s": 2e-4, "d": 2e-4, "eps": 1e-3}               # fsh2.STEP
STEP_J = {"c": 10.0, "s": 10.0, "d": 10.0}                                                     # fsh2.STEP_RES["J"]
M_NOM = {"Z": 91.1876, "J": 3.0969}
N_D = {"K": {"Z": 385185, "J": 145089}, "Z": {"Z": 385185}, "S": {"Z": 38518, "J": 14509}}


def stats(sm, res):
    """(bins, 3) statistics and (bins, 3, 3) covariance of one entry, from the ten sums of a bin."""
    w, n = sm[..., 0], sm[..., 9]
    with np.errstate(divide="ignore", invalid="ignore"):
        e = {k: sm[..., i] / w for k, i in (("x", 1), ("x2", 2), ("x3", 3), ("x4", 4), ("q", 5), ("q2", 6), ("xq", 7), ("x2q", 8))}
        mu = e["x"]
        v = e["x2"] - mu ** 2                                   # second central moment
        k3 = e["x3"] - 3 * mu * e["x2"] + 2 * mu ** 3           # third central moment
        k4 = e["x4"] - 4 * mu * e["x3"] + 6 * mu ** 2 * e["x2"] - 3 * mu ** 4
        cov = np.zeros(sm.shape[:-1] + (3, 3))
        cov[..., 0, 0] = v
        cov[..., 1, 1] = k4 - v ** 2
        cov[..., 2, 2] = e["q2"] - e["q"] ** 2
        cov[..., 0, 1] = cov[..., 1, 0] = k3
        cov[..., 0, 2] = cov[..., 2, 0] = e["xq"] - mu * e["q"]
        # cov((x - mu)^2, q) = E[(x - mu)^2 q] - v E[q]
        cov[..., 1, 2] = cov[..., 2, 1] = (e["x2q"] - 2 * mu * e["xq"] + mu ** 2 * e["q"]) - v * e["q"]
        st = np.stack([mu + M_NOM[res], v * n / (n - 1.0), e["q"]], axis=-1)
    return st, cov


def step(res, p):
    kind = NAMES[p].split("_")[0]
    return STEP[kind] * (STEP_J.get(kind, 1.0) if res == "J" else 1.0)


def read_ref(ref, res, n_d):
    s0 = ref["sums0_" + res].sum(axis=(0, 1))
    pm = ref["sums_pm_" + res].sum(axis=(2, 3))
    st, cov = stats(s0, res)
    jac = np.stack([(stats(pm[p, 0], res)[0] - stats(pm[p, 1], res)[0]) / (2 * step(res, p)) for p in range(12)], axis=-1)
    expect = n_d * s0[:, 0] / (float(ref["w_total_" + res]) * float(ref["n_rep_" + res]))
    return {"st": st, "cov": cov, "jac": jac, "expect": expect}


def flat(a, used):
    return a[used].reshape((-1,) + a.shape[2:])


def config(name, r1, r2, vm):
    which = list(N_D[name])
    a1 = {r: read_ref(r1, r, N_D[name][r]) for r in which}
    a2 = {r: read_ref(r2, r, N_D[name][r]) for r in which}
    used, J, J2, C, MS = {}, [], [], [], []
    for r in which:
        with np.errstate(invalid="ignore"):
            used[r] = (a1[r]["expect"] >= 100.0) & np.isfinite(a1[r]["cov"]).all(axis=(1, 2))        # 6.1 item 4, as written
            extra = np.isfinite(a1[r]["jac"]).all(axis=(1, 2)) & np.isfinite(a2[r]["jac"]).all(axis=(1, 2))
        if np.any(used[r] & ~extra):
            print("  note: rule of 6.1 keeps bins the code drops:", name, r, int(np.sum(used[r] & ~extra)))
        J.append(flat(a1[r]["jac"], used[r]))
        J2.append(flat(a2[r]["jac"], used[r]))
        idx = np.flatnonzero(used[r])
        c = np.zeros((3 * idx.size, 3 * idx.size))
        for k, b in enumerate(idx):
            c[3 * k:3 * k + 3, 3 * k:3 * k + 3] = a1[r]["cov"][b] / a1[r]["expect"][b]
        C.append(c)
        MS.append(np.stack([flat(stats(m, r)[0], used[r]) for m in vm[r]]))
    J, J2, MS = np.concatenate(J), np.concatenate(J2), np.concatenate(MS, axis=1)
    n = sum(c.shape[0] for c in C)
    Cf = np.zeros((n, n))
    o = 0
    for c in C:
        Cf[o:o + c.shape[0], o:o + c.shape[0]] = c
        o += c.shape[0]
    Ci = np.linalg.inv(Cf)
    Pinv = np.diag(1 / PRIOR ** 2)
    F = J.T @ Ci @ J
    X = J.T @ Ci @ J2
    A = 0.5 * (X + X.T) + Pinv
    Ai = np.linalg.inv(A)
    V_stat = Ai @ F @ Ai
    dth = (MS - MS.mean(axis=0)) @ Ci @ J @ Ai               # rows: delta theta of one model
    V_m = np.cov(dth.T, ddof=1)
    V_tot = V_stat + V_m
    deliv = np.sqrt(np.diag(V_tot + Ai @ Pinv @ Ai))
    # unsymmetrised form: B = J^T C^-1 J2 + P^-1 (what the fixed point of the iteration actually has)
    B = X + Pinv
    Bi = np.linalg.inv(B)
    V_stat_B = Bi @ F @ Bi.T
    return {"used": used, "n_stat": n, "J": J, "J2": J2, "C": Cf, "F": F, "A": A, "V_stat": V_stat, "V_m": V_m, "V_tot": V_tot,
            "delivered": deliv, "rho": np.minimum(deliv / PRIOR, 1.0), "V_stat_B": V_stat_B, "MS": MS, "Ci": Ci, "Ai": Ai}


def rel(a, b):
    return float(np.max(np.abs(a - b) / np.maximum(np.abs(b), 1e-300)))


def main():
    out = {"note": "reviewer's check (third review of section 6), not a result"}
    # ---- constants of 6.6 and 6.7
    per = 0.003 / 132
    a = per / 2
    z = float(sps.norm.isf(a))
    out["lines"] = {"per_test": per, "z": z}
    for n in (200, 100, 50):
        out["lines"][str(n)] = {"mean": z / np.sqrt(n), "in1": [int(sps.binom.ppf(a, n, 0.6827)), int(sps.binom.isf(a, n, 0.6827))],
                                "in196_min": int(sps.binom.ppf(a, n, 0.95)),
                                "in196_min_if_full_per_test_on_one_side": int(sps.binom.ppf(per, n, 0.95))}
    out["chi2_12_at_0.997"] = float(sps.chi2.ppf(0.997, 12))
    out["t9_two_sided_0.003_over_10"] = float(sps.t.isf(0.003 / 10 / 2, 9))
    out["t49_for_per_test"] = float(sps.t.isf(a, 49))
    lam = {}
    for nu in (924, 780, 564, 492):
        crit = sps.chi2.ppf(0.95, nu)
        lam[str(nu)] = float(sopt.brentq(lambda v: sps.ncx2.sf(crit, nu, v) - 0.90, 1.0, 5000.0))
    out["lambda0"] = lam
    print(json.dumps({k: out[k] for k in ("lines", "chi2_12_at_0.997", "t9_two_sided_0.003_over_10", "t49_for_per_test", "lambda0")}, indent=1))

    # ---- the matrices from the raw sums
    r1 = dict(np.load(os.path.join(PARTS, "ref1.npz")))
    r2 = dict(np.load(os.path.join(PARTS, "ref2.npz")))
    vz, vj, ix = [], [], []
    for p in sorted(glob.glob(os.path.join(PARTS, "vm_*.npz"))):
        with np.load(p) as f:
            vz.append(f["Z"])
            vj.append(f["J"])
            ix.append(f["index"])
    vm = {"Z": np.concatenate(vz), "J": np.concatenate(vj)}
    ix = np.concatenate(ix)
    out["n_models"] = int(ix.size)
    out["model_indices_distinct"] = bool(np.unique(ix).size == ix.size)
    out["configs"] = {}
    for name in ("K", "Z", "S"):
        mine = config(name, r1, r2, vm)
        with np.load(os.path.join(PARTS, "config_%s.npz" % name)) as f:
            st = {k: f[k] for k in f.files}
        row = {"n_stat_mine": mine["n_stat"], "n_stat_stored": int(st["J"].shape[0]),
               "bins_mine": {r: int(mine["used"][r].sum()) for r in mine["used"]},
               "table_identical": bool(all(np.array_equal(mine["used"][r], st["used_" + r]) for r in mine["used"]))}
        if row["table_identical"]:
            for k in ("J", "J2", "C", "F", "A", "V_stat", "V_m", "V_tot", "delivered", "rho"):
                row["max_rel_diff_" + k] = rel(mine[k], st[k]) if k not in ("J", "J2", "C") else float(
                    np.max(np.abs(mine[k] - st[k])) / np.max(np.abs(st[k])))
        e_tot = np.sqrt(np.diag(mine["V_tot"]))
        row["sqrt_V_stat"] = np.sqrt(np.diag(mine["V_stat"])).tolist()
        row["sqrt_V_m"] = np.sqrt(np.diag(mine["V_m"])).tolist()
        row["sqrt_V_tot"] = e_tot.tolist()
        row["ratio_tot_over_stat"] = (e_tot / np.sqrt(np.diag(mine["V_stat"]))).tolist()
        row["rho"] = mine["rho"].tolist()
        # how much the symmetrisation of the cross product matters
        row["sqrt_V_stat_unsymmetrised_over_symmetrised"] = (np.sqrt(np.diag(mine["V_stat_B"]) / np.diag(mine["V_stat"]))).tolist()
        # V_m: split-half stability (first 100 models against the last 100)
        Ci, J, Ai = mine["Ci"], mine["J"], mine["Ai"]
        halves = []
        for sl in (slice(0, 100), slice(100, 200)):
            d = (mine["MS"][sl] - mine["MS"][sl].mean(axis=0)) @ Ci @ J @ Ai
            halves.append(np.sqrt(np.diag(np.cov(d.T, ddof=1))))
        row["sqrt_V_m_first_half_over_second_half"] = (halves[0] / halves[1]).tolist()
        # mean of the 200 models against the two reference models, in units of sqrt(V_tot): a bias of the
        # bootstrap models against the "each pair once" reference is common to all pseudo-experiments
        for tag, r in (("ref1", r1), ("ref2", r2)):
            s_ref = np.concatenate([flat(stats(r["sums0_" + q].sum(axis=(0, 1)), q)[0], mine["used"][q]) for q in mine["used"]])
            d = (mine["MS"].mean(axis=0) - s_ref) @ Ci @ J @ Ai
            row["mean_of_models_minus_%s_in_errors" % tag] = (d / e_tot).tolist()
        # known answer 0(g): one parameter free at a time, both groups moved together (FND6c: A, kappa, c_all)
        if name == "Z":
            F = mine["F"]
            g = {}
            for kind, k in (("a", 0), ("kappa", 1), ("c", 2), ("d", 4)):
                v = np.zeros(12)
                v[[k, k + 6]] = 1.0
                g[kind + "_both_groups_no_prior"] = float(1 / np.sqrt(v @ F @ v))
                g[kind + "_g0_alone_no_prior"] = float(1 / np.sqrt(F[k, k]))
                Am = mine["A"]
                g[kind + "_both_groups_with_V_m"] = float(np.sqrt((v @ F @ v) / (v @ Am @ v) ** 2 + np.var(
                    (mine["MS"] - mine["MS"].mean(axis=0)) @ Ci @ J @ v / (v @ Am @ v), ddof=1)))
            fnd6c = {"a": 5.429685661132623e-05, "kappa": 0.010122825241478294, "c": 6.501904803017769e-05}
            g["ratio_to_FND6c_no_prior"] = {k: g[k + "_both_groups_no_prior"] / fnd6c[k] for k in fnd6c}
            g["ratio_to_FND6c_with_V_m"] = {k: g[k + "_both_groups_with_V_m"] / fnd6c[k] for k in fnd6c}
            row["known_answer_0g"] = g
        out["configs"][name] = row
        print(name, json.dumps({k: v for k, v in row.items() if not isinstance(v, list) or len(v) < 3}, indent=1))
        for k in ("sqrt_V_stat", "sqrt_V_m", "sqrt_V_tot", "ratio_tot_over_stat", "rho", "sqrt_V_stat_unsymmetrised_over_symmetrised",
                  "sqrt_V_m_first_half_over_second_half", "mean_of_models_minus_ref1_in_errors", "mean_of_models_minus_ref2_in_errors"):
            print("  %-45s" % k, " ".join("%.3g" % x for x in row[k]))
    with open(os.path.join(HERE, "check1_output.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)


if __name__ == "__main__":
    main()
