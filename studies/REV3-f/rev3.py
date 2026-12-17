# -*- coding: utf-8 -*-
"""REV3-f: independent recomputation of the FSH1 / FSH2 Fisher readings.

Written only from the text rules R1-R8 of the REV3-r3 task book.
Usage:  python -B rev3.py <input root> <output table> [<output json>]
The same code runs on the synthetic root and on the real root.
"""
import sys
import os
import json
import hashlib
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

K6 = ["a", "kappa", "c", "s", "d", "eps"]
M_JPSI = 3.0969
BASE_FLOOR = (3e-4, 0.03)
NMIN = 100.0

LINES = []
VAL = {}


def emit(line=""):
    LINES.append(line)


def emit_kv(label, pairs, sep=" ", store=True):
    """pairs: list of (key, value, format-spec)."""
    txt = sep.join("{}={}".format(k, format(v, f)) for k, v, f in pairs)
    emit(label + (" " if not label.endswith(" ") else "") + txt)
    if store:
        VAL[label.strip()] = {k: (None if (isinstance(v, float) and not np.isfinite(v)) else
                                  (float(v) if isinstance(v, (float, np.floating)) else int(v)))
                              for k, v, f in pairs}


def arr(x):
    return np.array(x, dtype=float)  # JSON null -> nan


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------
# input
# --------------------------------------------------------------------------
def load_block(path, sub=None):
    with open(path, encoding="utf-8") as fh:
        d = json.load(fh)
    src = d if sub is None else d["bins"][sub]
    blk = {
        "res": d["res"],
        "cells": list(d["cells"]),
        "wcr": arr(d["weight_cell_range"]),
        "wb": arr(src["weight_bin"]),
        "stats": arr(src["stats"]),
        "cov": arr(src["cov_pair"]),
        "jac": arr(src["jac"]),
        "jdev": arr(src["jac_dev"]),
        "name": os.path.basename(os.path.dirname(path)) + "/" + os.path.basename(path) + (":" + sub if sub else ""),
    }
    B = blk["wb"].shape[0]
    C = len(blk["cells"])
    assert B % C == 0, "bins not a multiple of cells"
    blk["per"] = B // C
    assert blk["stats"].shape == (B, 3)
    assert blk["cov"].shape == (B, 3, 3)
    assert blk["jac"].shape == (B, 3, 24)
    assert blk["jdev"].shape == (16, B, 3, 24)
    blk["fin"] = (np.isfinite(blk["cov"]).all(axis=(1, 2))
                  & np.isfinite(blk["jac"]).all(axis=(1, 2))
                  & np.isfinite(blk["jdev"]).all(axis=(0, 2, 3)))
    blk["fin_stats"] = np.isfinite(blk["stats"]).all(axis=1)
    return blk


def merge_groups(j, ng):
    """R1.  j[..., 24] -> j[..., 6*ng]."""
    if ng == 4:
        return j
    assert ng == 2
    sh = j.shape[:-1]
    j4 = j.reshape(sh + (4, 6))
    out = np.stack([j4[..., 0, :] + j4[..., 1, :], j4[..., 2, :] + j4[..., 3, :]], axis=-2)
    return out.reshape(sh + (12,))


def prior_sigma(ng, f=1.0):
    """R2."""
    s = []
    for g in range(ng):
        x = 2e-3 if g < ng // 2 else 8e-3
        s += [2e-3, 0.15, x, x, x, 3e-3]
    return f * np.array(s)


def pnames(ng):
    return ["{}_g{}".format(k, g) for g in range(ng) for k in K6]


# --------------------------------------------------------------------------
# R3
# --------------------------------------------------------------------------
_FCACHE = {}
DIAG = {}


def fisher(blk, ng, withQ, counts, infl, floors, nuis=False, tag=None):
    """Returns F, N (P x P).  counts, infl: one number per cell.  floors=(p, w), only used for J."""
    key = (id(blk), ng, withQ, tag, floors, nuis)
    if tag is not None and key in _FCACHE:
        return _FCACHE[key]
    per = blk["per"]
    sel = [0, 1, 2] if withQ else [0, 1]
    ns = len(sel)
    jac = merge_groups(blk["jac"], ng)
    jdev = merge_groups(blk["jdev"], ng)
    if nuis:
        assert ng == 2
        ex = np.zeros(jac.shape[:-1] + (2,))
        ex[..., 2, 0] = jac[..., 2, 4]
        ex[..., 2, 1] = jac[..., 2, 10]
        jac = np.concatenate([jac, ex], axis=-1)
        exd = np.zeros(jdev.shape[:-1] + (2,))
        exd[..., 2, 0] = jdev[..., 2, 4]
        exd[..., 2, 1] = jdev[..., 2, 10]
        jdev = np.concatenate([jdev, exd], axis=-1)
    P = jac.shape[-1]
    p_fl, w_fl = floors if blk["res"] == "J" else (0.0, 0.0)
    F = np.zeros((P, P))
    N = np.zeros((P, P))
    n_used = 0
    n_cells = 0
    n_stats_drop = 0
    for ci in range(len(blk["cells"])):
        wc = blk["wcr"][ci]
        if not (wc > 0):
            continue
        Nc = counts[ci]
        if not (np.isfinite(Nc) and np.isfinite(infl[ci])):
            continue
        idx = np.arange(ci * per, (ci + 1) * per)
        with np.errstate(invalid="ignore"):
            n = Nc * blk["wb"][idx] / wc
            ok = (n >= NMIN) & blk["fin"][idx]
        if w_fl != 0.0:
            bad = ok & ~np.isfinite(blk["stats"][idx, 1])
            n_stats_drop += int(bad.sum())
            ok = ok & ~bad
        use = idx[ok]
        nb = len(use)
        if nb == 0:
            continue
        n_cells += 1
        n_used += nb
        nn = n[ok]
        V = np.zeros((nb * ns, nb * ns))
        for i, b in enumerate(use):
            V[i * ns:(i + 1) * ns, i * ns:(i + 1) * ns] = infl[ci] * blk["cov"][b][np.ix_(sel, sel)] / nn[i]
        if p_fl != 0.0:
            V[0::ns, 0::ns] += (p_fl * M_JPSI) ** 2
        if w_fl != 0.0:
            sd = blk["stats"][use, 1]
            V[1::ns, 1::ns] += (w_fl ** 2) * np.outer(sd, sd)
        J = jac[use][:, sel, :].reshape(nb * ns, P)
        F += J.T @ np.linalg.solve(V, J)
        acc = np.zeros((P, P))
        for i in range(jdev.shape[0]):
            D = jdev[i][use][:, sel, :].reshape(nb * ns, P)
            acc += D.T @ np.linalg.solve(V, D)
        N += (15.0 / 16.0) * acc
    F = 0.5 * (F + F.T)
    N = 0.5 * (N + N.T)
    if tag is not None:
        _FCACHE[key] = (F, N)
        DIAG[(blk["name"], ng, withQ, tag, floors, nuis)] = (n_cells, n_used, n_stats_drop)
    return F, N


# --------------------------------------------------------------------------
# R4, R5
# --------------------------------------------------------------------------
def nonneg(M, sig):
    Mt = M * np.outer(sig, sig)
    Mt = 0.5 * (Mt + Mt.T)
    w, U = np.linalg.eigh(Mt)
    w = np.where(w < 0, 0.0, w)
    Mt = (U * w) @ U.T
    return Mt / np.outer(sig, sig)


def posterior(Ftot, sig):
    A = Ftot * np.outer(sig, sig)
    A = 0.5 * (A + A.T) + np.eye(len(sig))
    return np.linalg.inv(A) * np.outer(sig, sig)


def rho_err(Ftot, sig):
    S = posterior(Ftot, sig)
    err = np.sqrt(np.diag(S))
    return err / sig, err, S


def band(r):
    return "data" if r < 0.5 else ("prior" if r > 0.9 else "partial")


def eig_rho(Ftot, sig):
    A = Ftot * np.outer(sig, sig)
    A = 0.5 * (A + A.T)
    lam, U = np.linalg.eigh(A)
    return 1.0 / np.sqrt(1.0 + lam), U


def rho_dir(Ftot, sig, e):
    """R8 same / opposite direction rho (2 groups)."""
    Dn = [4, 10]
    On = [i for i in range(12) if i not in Dn]
    A = Ftot * np.outer(sig, sig)
    A = 0.5 * (A + A.T)
    St = A[np.ix_(Dn, Dn)] - A[np.ix_(Dn, On)] @ np.linalg.solve(A[np.ix_(On, On)] + np.eye(len(On)), A[np.ix_(On, Dn)])
    S = St / np.outer(sig[Dn], sig[Dn])
    e = np.asarray(e, dtype=float)
    I = max(float(e @ S @ e), 0.0)
    Pp = e[0] ** 2 / sig[4] ** 2 + e[1] ** 2 / sig[10] ** 2
    return float(np.sqrt(Pp / (Pp + I)))


# --------------------------------------------------------------------------
def main():
    root = sys.argv[1]
    out_table = sys.argv[2]
    out_json = sys.argv[3] if len(sys.argv) > 3 else None

    paths = {
        "A-Z": os.path.join(root, "studies", "FSH1", "S2_Z.json"),
        "A-J": os.path.join(root, "studies", "FSH1", "S2_J.json"),
        "A-Y": os.path.join(root, "studies", "FSH1", "S2_Y.json"),
        "B-Z": os.path.join(root, "studies", "FSH2", "S2_Z.json"),
        "B-J": os.path.join(root, "studies", "FSH2", "S2_J.json"),
        "N-Z": os.path.join(root, "_audit", "FND5p", "S2_z.json"),
        "N-J": os.path.join(root, "_audit", "FND5p", "S3_jpsi.json"),
    }
    emit("# REV3-f table; input root = " + root)
    for k in ["A-Z", "A-J", "A-Y", "B-Z", "B-J", "N-Z", "N-J"]:
        emit("# sha256 {} {}".format(k, sha256_file(paths[k])))

    AZ = load_block(paths["A-Z"])
    AJ = load_block(paths["A-J"])
    AY = load_block(paths["A-Y"])
    BZm = load_block(paths["B-Z"], "merged")
    BZs = load_block(paths["B-Z"], "split")
    BJ = load_block(paths["B-J"], "merged")
    with open(paths["N-Z"], encoding="utf-8") as fh:
        NZ = json.load(fh)
    with open(paths["N-J"], encoding="utf-8") as fh:
        NJ = json.load(fh)

    def num(x):
        return float("nan") if x is None else float(x)

    def z_counts(blk):
        cc = NZ["data"]["cell_class_counts"]
        c = np.array([num(cc.get(str(c), {}).get("N2")) for c in blk["cells"]])
        return c, np.ones(len(c))

    def j_counts(blk, which):
        ce = NJ["central"]
        c = np.array([num(ce.get(str(c), {}).get(which, {}).get("sig")) for c in blk["cells"]])
        bs = np.array([num(ce.get(str(c), {}).get(which, {}).get("bs")) for c in blk["cells"]])
        return c, 1.0 + 2.0 * bs

    def sim_counts(blk):
        return blk["wcr"].copy(), np.ones(len(blk["cells"]))

    emit("# finite-filter bins (before n_b >= 100): " + "; ".join(
        "{} {}/{}".format(nm, int(b["fin"].sum()), len(b["fin"]))
        for nm, b in [("A-Z", AZ), ("A-J", AJ), ("B-Z merged", BZm), ("B-Z split", BZs), ("B-J merged", BJ)]))
    emit("# bins passing the finite filter but with non-finite stats: " + "; ".join(
        "{} {}".format(nm, int((b["fin"] & ~b["fin_stats"]).sum()))
        for nm, b in [("A-Z", AZ), ("A-J", AJ), ("B-Z merged", BZm), ("B-Z split", BZs), ("B-J merged", BJ)]))

    def FN(blk, ng, withQ, jmode="N2", floors=BASE_FLOOR, nuis=False):
        """F and N of one resonance block with data counts."""
        if blk["res"] == "Z":
            c, infl = z_counts(blk)
            return fisher(blk, ng, withQ, c, infl, (0.0, 0.0), nuis=nuis, tag="data")
        c, infl = j_counts(blk, jmode)
        return fisher(blk, ng, withQ, c, infl, floors, nuis=nuis, tag="data-" + jmode)

    def red(blk, ng, withQ, k, f=1.0, jmode="N2", floors=BASE_FLOOR):
        """R4: one resonance, noise subtracted and made non-negative."""
        F, N = FN(blk, ng, withQ, jmode, floors)
        return nonneg(F - k * N, prior_sigma(ng, f))

    def red_z_sigq(blk, withQ, k, sigQ):
        """R8(b): Z block with the two nuisance parameters profiled out."""
        if sigQ == 0:
            return red(blk, 2, withQ, k)
        F, N = FN(blk, 2, withQ, nuis=True)
        s12 = prior_sigma(2)
        s14 = np.concatenate([s12, [s12[4], s12[10]]])
        M = nonneg(F - k * N, s14)
        A = M[:12, :12]
        B = M[:12, 12:]
        Cc = M[12:, 12:] + np.eye(2) / sigQ ** 2
        return A - B @ np.linalg.solve(Cc, B.T)

    def ftot(case, zblk, jblk, ng, withQ, k, f=1.0, jmode="N2", floors=BASE_FLOOR):
        P = 6 * ng
        Ft = np.zeros((P, P))
        if case in ("Z", "both"):
            Ft = Ft + red(zblk, ng, withQ, k, f)
        if case in ("J", "both"):
            Ft = Ft + red(jblk, ng, withQ, k, f, jmode, floors)
        return Ft

    s2 = prior_sigma(2)
    s4 = prior_sigma(4)
    n2 = pnames(2)
    n4 = pnames(4)
    QN = {True: "withQ", False: "noQ"}

    # ---------------------------------------------------------------- R7(a)
    emit("=== R7(a) baseline, 2 groups, prior x1, base floors ===")
    R7a = {}
    for case in ["Z", "J", "both"]:
        for wq in [True, False]:
            for k in [2, 1, 0]:
                r, e, S = rho_err(ftot(case, AZ, AJ, 2, wq, k), s2)
                R7a[(case, wq, k)] = (r, e, S)
            for k in [2, 1, 0]:
                r = R7a[(case, wq, k)][0]
                emit_kv("R7a {} {} k={} rho:".format(case, QN[wq], k), [(n2[i], r[i], ".4f") for i in range(12)])
            e = R7a[(case, wq, 2)][1]
            emit_kv("R7a {} {} k=2 post err:".format(case, QN[wq]), [(n2[i], e[i], ".4g") for i in range(12)])
            e = R7a[(case, wq, 1)][1]
            VAL["R7a {} {} k=1 post err:".format(case, QN[wq])] = {n2[i]: float(e[i]) for i in range(12)}
    emit("")

    # ---------------------------------------------------------------- R7(b)
    emit("=== R7(b) four groups, withQ, base floors, prior x1, both ===")
    for k in [2, 0]:
        r, e, S = rho_err(ftot("both", AZ, AJ, 4, True, k), s4)
        emit_kv("R7b both 4grp withQ k={} rho:".format(k), [(n4[i], r[i], ".4f") for i in range(24)])
    for k in [1]:
        r, e, S = rho_err(ftot("both", AZ, AJ, 4, True, k), s4)
        emit_kv("R7b both 4grp withQ k={} rho:".format(k), [(n4[i], r[i], ".4f") for i in range(24)])
    r, e, S = rho_err(ftot("both", AZ, AJ, 4, True, 2), s4)
    emit_kv("R7b both 4grp withQ k=2 post err:", [(n4[i], e[i], ".4g") for i in range(24)])
    for case in ["Z", "J"]:
        for k in [2, 0]:
            r, e, S = rho_err(ftot(case, AZ, AJ, 4, True, k), s4)
            emit_kv("R7b {} 4grp withQ k={} rho:".format(case, k), [(n4[i], r[i], ".4f") for i in range(24)])
    emit("")

    # ---------------------------------------------------------------- R7(c)
    emit("=== R7(c) floor scan, both withQ, prior x1 ===")
    emit("floor_p floor_w | a_g0 eps_g0 kappa_g0 a_g1 eps_g1 kappa_g1")
    cidx = [0, 5, 1, 6, 11, 7]
    VAL["R7c"] = {}
    for k in [2, 1]:
        if k == 1:
            emit("R7c k=1 (extra; same layout, prefixed)")
        for p in [0.0, 1e-4, 3e-4, 1e-3]:
            for w in [0.0, 0.01, 0.03, 0.05, 0.10]:
                r, e, S = rho_err(ftot("both", AZ, AJ, 2, True, k, floors=(p, w)), s2)
                lab = "{} {} |".format(format(p, "g"), format(w, "g"))
                if k == 1:
                    lab = "R7c-k1 " + lab
                emit(lab + " " + " ".join(format(r[i], ".4f") for i in cidx))
                VAL["R7c"]["k={} p={} w={}".format(k, format(p, "g"), format(w, "g"))] = {n2[i]: float(r[i]) for i in range(12)}
    emit("")

    # ---------------------------------------------------------------- R7(d)
    emit("=== R7(d) eigen-direction bands of diag(sigma) F_tot diag(sigma), both withQ ===")
    for k in [2, 1]:
        for f in [0.5, 1.0, 2.0]:
            sf = prior_sigma(2, f)
            ri, U = eig_rho(ftot("both", AZ, AJ, 2, True, k, f=f), sf)
            ri = np.sort(ri)
            nd = int((ri < 0.5).sum())
            npr = int((ri > 0.9).sum())
            lab = "R7d f={}".format(format(f, "g")) if k == 2 else "R7d-k1 f={}".format(format(f, "g"))
            emit_kv(lab, [("n(data)", nd, "d"), ("n(prior)", npr, "d"), ("n(partial)", 12 - nd - npr, "d")])
            emit("    rho_i sorted: " + " ".join(format(x, ".3f") for x in ri))
            VAL[lab + " rho_i"] = [float(x) for x in ri]
            # parameter-wise bands as an extra
            r, e, S = rho_err(ftot("both", AZ, AJ, 2, True, k, f=f), sf)
            VAL[lab + " rho_param"] = {n2[i]: float(r[i]) for i in range(12)}
            emit("    (extra) per-parameter rho: " + " ".join("{}={}".format(n2[i], format(r[i], ".4f")) for i in range(12)))
    emit("")

    # ---------------------------------------------------------------- R7(e)
    emit("=== R7(e) J/psi all events, both withQ, base floors ===")
    for k in [2, 1, 0]:
        r, e, S = rho_err(ftot("both", AZ, AJ, 2, True, k, jmode="all"), s2)
        emit_kv("R7e all k={} rho:".format(k), [(n2[i], r[i], ".4f") for i in range(12)])
        d = np.abs(r - R7a[("both", True, k)][0])
        emit("R7e all k={} max|rho - rho_N2| = {}".format(k, format(d.max(), ".4f")))
        VAL["R7e all k={} maxdiff".format(k)] = {"max": float(d.max()), "param": n2[int(d.argmax())]}
        if k == 2:
            emit_kv("R7e all k=2 post err:", [(n2[i], e[i], ".4g") for i in range(12)])
    emit("")

    # ---------------------------------------------------------------- R7(f)
    def extrap(S, G, pT):
        a, c, s, d, ee = 6 * G + 0, 6 * G + 2, 6 * G + 3, 6 * G + 4, 6 * G + 5
        scale = np.sqrt(S[a, a] + S[ee, ee] / pT ** 2 - 2 * S[a, ee] / pT)
        curv = (pT / 45.0) * np.sqrt(0.5 * S[c, c] + 0.5 * S[s, s] + S[d, d])
        return float(scale), float(curv)

    emit("=== R7(f) extrapolation, both withQ base ===")
    for k in [2, 1]:
        S = R7a[("both", True, k)][2]
        for G in [0, 1]:
            for pT in [100, 200, 500, 1000]:
                sc, cu = extrap(S, G, pT)
                emit_kv("R7f k={} G={} pT={}".format(k, G, pT), [("scale", sc, ".4g"), ("curvature", cu, ".4g")])
    for case in ["Z", "J"]:
        for k in [2, 1]:
            S = R7a[(case, True, k)][2]
            for G in [0, 1]:
                for pT in [100, 200, 500, 1000]:
                    sc, cu = extrap(S, G, pT)
                    emit_kv("R7f-{} k={} G={} pT={}".format(case, k, G, pT), [("scale", sc, ".4g"), ("curvature", cu, ".4g")])
    emit("")

    # ---------------------------------------------------------------- R7(g) / R8(d)
    def oldstyle(blk, label):
        c, infl = sim_counts(blk)
        F, N = fisher(blk, 2, False, c, infl, (0.0, 0.0), tag="sim")
        M = F - 2.0 * N

        def one(ix):
            v = np.zeros(12)
            v[ix] = 1.0
            q = float(v @ M @ v)
            return 1.0 / np.sqrt(q) if q > 0 else float("nan")

        a = one([0, 6])
        kp = one([1, 7])
        cb = one([2, 8])
        c0 = one([2])
        emit("{} a(a_g0=a_g1=1)={} ratio/7.25e-5={} | kappa={} ratio/1.13e-2={} | c(c_g0=c_g1=1)={} ratio/1.00e-4={} | c(c_g0 only)={} ratio/1.45e-4={}".format(
            label, format(a, ".4g"), format(a / 7.25e-5, ".4g"), format(kp, ".4g"), format(kp / 1.13e-2, ".4g"),
            format(cb, ".4g"), format(cb / 1.00e-4, ".4g"), format(c0, ".4g"), format(c0 / 1.45e-4, ".4g")))
        VAL[label] = {"a": a, "a_ratio": a / 7.25e-5, "kappa": kp, "kappa_ratio": kp / 1.13e-2,
                      "c_both": cb, "c_both_ratio": cb / 1.00e-4, "c_g0": c0, "c_g0_ratio": c0 / 1.45e-4}

    emit("=== R7(g) FSH1 old-style: only Z, noQ, N_c=weight_cell_range, M=F-2N, no non-neg ===")
    oldstyle(AZ, "R7g")
    emit("")

    # ---------------------------------------------------------------- R7(h)
    emit("=== R7(h) predictions ===")
    for k in [2, 1]:
        parts = []
        st = {}
        for G in [0, 1]:
            cb = extrap(R7a[("both", True, k)][2], G, 200)[1]
            cz = extrap(R7a[("Z", True, k)][2], G, 200)[1]
            parts.append("G{} both={} Z={} ratio-1={} abs={}".format(G, format(cb, ".4g"), format(cz, ".4g"),
                                                                    format(cb / cz - 1, ".4g"), format(abs(cb / cz - 1), ".3f")))
            st["G{}".format(G)] = {"both": cb, "Z": cz, "ratio-1": cb / cz - 1, "abs": abs(cb / cz - 1)}
        emit("R7h P2 k={} | ".format(k) + " | ".join(parts))
        VAL["R7h P2 k={}".format(k)] = st
    for k in [2, 1]:
        rb, eb, Sb = rho_err(ftot("both", AZ, AJ, 2, True, k, floors=(3e-4, 0.05)), s2)
        ez = R7a[("Z", True, k)][1]
        parts = []
        st = {}
        for G in [0, 1]:
            i = 6 * G + 1
            parts.append("kappa_g{} both={} Z={} ratio-1={} abs={}".format(G, format(eb[i], ".4g"), format(ez[i], ".4g"),
                                                                          format(eb[i] / ez[i] - 1, ".4g"), format(abs(eb[i] / ez[i] - 1), ".3f")))
            st["kappa_g{}".format(G)] = {"both": float(eb[i]), "Z": float(ez[i]), "ratio-1": float(eb[i] / ez[i] - 1),
                                         "abs": float(abs(eb[i] / ez[i] - 1))}
        emit("R7h P4 k={} | ".format(k) + " | ".join(parts))
        VAL["R7h P4 k={}".format(k)] = st
    for case in ["both", "Z", "J"]:
        for k in [2, 1]:
            rn = R7a[(case, False, k)][0]
            rw = R7a[(case, True, k)][0]
            lab = "R7h P5 k={}".format(k) if case == "both" else "R7h P5-{} k={}".format(case, k)
            emit("{} d_g0 noQ={} withQ={} ; d_g1 noQ={} withQ={}".format(lab, format(rn[4], ".4f"), format(rw[4], ".4f"),
                                                                          format(rn[10], ".4f"), format(rw[10], ".4f")))
            VAL[lab] = {"d_g0 noQ": float(rn[4]), "d_g0 withQ": float(rw[4]), "d_g1 noQ": float(rn[10]), "d_g1 withQ": float(rw[10])}
    jy = merge_groups(AY["jac"], 2)[:, 0, :]
    for k in [2, 1]:
        Sb = R7a[("both", True, k)][2]
        Sz = R7a[("Z", True, k)][2]
        emit("R7h P1 k={}:".format(k))
        ratios = []
        st = {}
        for ci, cell in enumerate(AY["cells"]):
            idx = np.arange(ci * AY["per"], (ci + 1) * AY["per"])
            with np.errstate(invalid="ignore"):
                ok = np.isfinite(jy[idx]).all(axis=1) & (AY["wb"][idx] > 0)
            ok_alt = ok & np.isfinite(AY["jac"][idx]).all(axis=(1, 2))
            use = idx[ok]
            if len(use) == 0:
                emit("    cell {} nbins=0 (skipped)".format(cell))
                continue
            w = AY["wb"][use]
            g = (w[:, None] * jy[use]).sum(axis=0) / w.sum()
            eb = float(np.sqrt(g @ Sb @ g))
            ez = float(np.sqrt(g @ Sz @ g))
            ratios.append(ez / eb)
            emit("    cell {} nbins={} errY_both={} errY_Z={} Z/both={}".format(cell, len(use), format(eb, ".4g"), format(ez, ".4g"),
                                                                              format(ez / eb, ".4f"))
                 + ("" if int(ok_alt.sum()) == len(use) else " (nbins with whole jac finite={})".format(int(ok_alt.sum()))))
            st[str(cell)] = {"nbins": len(use), "errY_both": eb, "errY_Z": ez, "ratio": ez / eb}
        ratios = np.array(ratios)
        emit("R7h P1 k={} median={} min={} max={}".format(k, format(np.median(ratios), ".4f"), format(ratios.min(), ".4f"),
                                                          format(ratios.max(), ".4f")))
        st["median"] = float(np.median(ratios))
        st["min"] = float(ratios.min())
        st["max"] = float(ratios.max())
        VAL["R7h P1 k={}".format(k)] = st
    aeix = [0, 5, 6, 11]
    for k in [2, 1]:
        ri, U = eig_rho(ftot("Z", AZ, AJ, 2, True, k), s2)
        Ab = ftot("both", AZ, AJ, 2, True, k) * np.outer(s2, s2)
        Cb = np.linalg.inv(0.5 * (Ab + Ab.T) + np.eye(12))
        st = []
        for i in np.argsort(-ri):
            v = U[:, i]
            fr = float((v[aeix] ** 2).sum())
            if ri[i] > 0.9 and fr >= 0.5:
                rb = float(np.sqrt(v @ Cb @ v))
                st.append({"rho_Z": float(ri[i]), "a_eps_frac": fr, "rho_both": rb,
                           "vec": {n2[j]: float(v[j]) for j in range(12)}})
        emit("R7h P3 k={} n_directions={}".format(k, len(st)))
        for j, s in enumerate(st):
            emit("    dir {} rho_Z={} a_eps_frac={} rho_both={}".format(j, format(s["rho_Z"], ".4f"), format(s["a_eps_frac"], ".4f"),
                                                                       format(s["rho_both"], ".4f")))
        emit("    (all Z-only rho_i sorted: " + " ".join(format(x, ".4f") for x in np.sort(ri)) + ")")
        VAL["R7h P3 k={}".format(k)] = st
    emit("")

    # ---------------------------------------------------------------- R8(a)
    def ftot2(case, zblk, wq, k, sigQ=0):
        Ft = np.zeros((12, 12))
        if case in ("Z", "both"):
            Ft = Ft + red_z_sigq(zblk, wq, k, sigQ)
        if case in ("J", "both"):
            Ft = Ft + red(BJ, 2, wq, k)
        return Ft

    e_same = np.array([1.0, 1.0]) / np.sqrt(2.0)
    e_opp = np.array([1.0, -1.0]) / np.sqrt(2.0)

    def dread(Ft):
        r, e, S = rho_err(Ft, s2)
        return {"rho0": float(r[4]), "rho1": float(r[10]), "err0": float(e[4]), "err1": float(e[10]),
                "sdm": float(np.sqrt(S[4, 4] + S[10, 10] - 2 * S[4, 10])), "sdp": float(np.sqrt(S[4, 4] + S[10, 10] + 2 * S[4, 10])),
                "same": rho_dir(Ft, s2, e_same), "opp": rho_dir(Ft, s2, e_opp)}

    emit("=== R8(a) FSH2, d_g0/d_g1, 2 groups, prior x1, base floors, J/psi merged ===")
    combos = [("Z", "merged"), ("Z", "split"), ("J", "merged"), ("both", "merged"), ("both", "split")]
    for case, zb in combos:
        zblk = BZm if zb == "merged" else BZs
        for wq in [True, False]:
            for k in [2, 1, 0]:
                x = dread(ftot2(case, zblk, wq, k))
                lab = "R8a {} Z={} {} k={}".format(case, zb, QN[wq], k)
                emit_kv(lab, [("rho(d_g0)", x["rho0"], ".4f"), ("rho(d_g1)", x["rho1"], ".4f"),
                              ("rho_same", x["same"], ".4f"), ("rho_opp", x["opp"], ".4f")], store=False)
                if k in (2, 1):
                    emit_kv(lab, [("err(d_g0)", x["err0"], ".4g"), ("err(d_g1)", x["err1"], ".4g"),
                                  ("sd(d0-d1)", x["sdm"], ".4g"), ("sd(d0+d1)", x["sdp"], ".4g")], store=False)
                VAL[lab] = x
    emit("")

    # ---------------------------------------------------------------- R8(b)
    emit("=== R8(b) Q systematic sigma_Q, FSH2 withQ ===")
    for sq in [0, 1e-4, 3e-4, 1e-3, 3e-3]:
        for case in ["Z", "both"]:
            for zb in ["merged", "split"]:
                zblk = BZm if zb == "merged" else BZs
                for k in [2, 1]:
                    x = dread(ftot2(case, zblk, True, k, sq))
                    lab = "R8b sigQ={} {} Z={} k={}".format(format(sq, "g"), case, zb, k)
                    emit_kv(lab, [("rho(d_g0)", x["rho0"], ".4f"), ("rho(d_g1)", x["rho1"], ".4f"),
                                  ("err(d_g0)", x["err0"], ".4g"), ("err(d_g1)", x["err1"], ".4g"),
                                  ("rho_same", x["same"], ".4f")], store=False)
                    VAL[lab] = x
    emit("")

    # ---------------------------------------------------------------- R8(c)
    emit("=== R8(c) Q baseline in d, FSH2 merged ===")
    j2 = merge_groups(BZm["jac"], 2)
    Uq = np.stack([j2[:, 2, 4], j2[:, 2, 10]], axis=1)
    q = BZm["stats"][:, 2]
    v = BZm["cov"][:, 2, 2]
    wbz = BZm["wb"]
    with np.errstate(invalid="ignore"):
        ok = np.isfinite(Uq).all(axis=1) & np.isfinite(q) & np.isfinite(v) & np.isfinite(wbz) & (v > 0) & (wbz > 0)
    W = wbz[ok] / v[ok]
    UW = Uq[ok] * W[:, None]
    A = UW.T @ Uq[ok]
    x = np.linalg.solve(A, UW.T @ q[ok])
    ex = np.sqrt(np.diag(np.linalg.inv(A)))
    emit_kv("R8c", [("x(d_g0)", x[0], ".4g"), ("x(d_g1)", x[1], ".4g"), ("err(d_g0)", ex[0], ".4g"), ("err(d_g1)", ex[1], ".4g"),
                    ("nbins", int(ok.sum()), "d")])
    emit("")

    # ---------------------------------------------------------------- R8(d)
    emit("=== R8(d) FSH2 old-style: merged, N_c=weight_cell_range, M=F-2N, no non-neg ===")
    oldstyle(BZm, "R8d")
    emit("")

    # ---------------------------------------------------------------- R8(e)
    emit("=== R8(e) FSH2 both withQ sigQ=0 ===")
    R8e = {}
    for zb in ["merged", "split"]:
        zblk = BZm if zb == "merged" else BZs
        for k in [0, 1, 2]:
            r, e, S = rho_err(ftot2("both", zblk, True, k), s2)
            R8e[(zb, k)] = (r, e)
            emit_kv("R8e Z={} k={} rho:".format(zb, k), [(n2[i], r[i], ".4f") for i in range(12)])
        emit_kv("R8e Z={} k=2 err:".format(zb), [(n2[i], e[i], ".4g") for i in range(12)])
    for zb in ["merged", "split"]:
        zblk = BZm if zb == "merged" else BZs
        for k in [2, 1]:
            r, e, S = rho_err(ftot2("Z", zblk, True, k), s2)
            emit_kv("R8e-Zonly Z={} k={} rho:".format(zb, k), [(n2[i], r[i], ".4f") for i in range(12)])
            if k == 2:
                emit_kv("R8e-Zonly Z={} k=2 err:".format(zb), [(n2[i], e[i], ".4g") for i in range(12)])
    emit("")

    # ---------------------------------------------------------------- R8(f)
    emit("=== R8(f) four-class check, FSH2 split ===")
    js = merge_groups(BZs["jac"], 2)
    cls = np.arange(len(BZs["wb"])) % 4
    with np.errstate(invalid="ignore"):
        okf = np.isfinite(BZs["jac"]).all(axis=(1, 2)) & np.isfinite(BZs["stats"]).all(axis=1) & (BZs["wb"] > 0)
    for c in range(4):
        m = okf & (cls == c)
        m0 = js[m, 2, 4] * 45.0
        m1 = js[m, 2, 10] * 45.0
        med0 = float(np.median(m0)) if m.any() else float("nan")
        med1 = float(np.median(m1)) if m.any() else float("nan")
        sw_all = float(np.nansum(BZs["wb"][cls == c]))
        sw_used = float(BZs["wb"][m].sum())
        emit_kv("R8f class {}".format(c), [("nbins", int(m.sum()), "d"), ("median(dQ/dd_g0*45)", med0, ".4g"),
                                           ("median(dQ/dd_g1*45)", med1, ".4g"), ("sum(weight_bin)", sw_all, ".4g")])
        VAL["R8f class {}".format(c)]["sum_used_bins"] = sw_used
        VAL["R8f class {}".format(c)]["n_class_bins"] = int((cls == c).sum())
    emit("")

    # ---------------------------------------------------------------- R8(g)
    emit("=== R8(g) FSH1 vs FSH2 (2 groups, withQ, base, k=2) ===")
    st = {}
    for case in ["Z", "both"]:
        r1 = R7a[(case, True, 2)][0]
        r2 = rho_err(ftot2(case, BZm, True, 2), s2)[0]
        for i in range(12):
            emit("    {} FSH1={} FSH2={} FSH1-FSH2={} band {}/{}".format(n2[i], format(r1[i], ".4f"), format(r2[i], ".4f"),
                                                                        format(r1[i] - r2[i], ".4f"), band(r1[i]), band(r2[i])))
        d = np.abs(r1 - r2)
        diffb = [n2[i] for i in range(12) if band(r1[i]) != band(r2[i])]
        emit("R8g {} max|FSH1-FSH2|={} at {} ; band differs: {}".format(case, format(d.max(), ".4f"), n2[int(d.argmax())],
                                                                       ",".join(diffb) if diffb else "none"))
        st[case] = {"FSH1": {n2[i]: float(r1[i]) for i in range(12)}, "FSH2": {n2[i]: float(r2[i]) for i in range(12)},
                    "max": float(d.max()), "argmax": n2[int(d.argmax())], "band_differs": diffb}
    VAL["R8g"] = st
    emit("")

    # ---------------------------------------------------------------- diagnostics
    emit("=== diagnostics: cells and bins used per Fisher evaluation (block, groups, withQ, counts, floors, nuisance) ===")
    for key in sorted(DIAG, key=lambda t: tuple(str(x) for x in t)):
        emit("# used {} : cells={} bins={} dropped_for_stats={}".format(key, *DIAG[key]))

    with open(out_table, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(LINES) + "\n")
    if out_json:
        with open(out_json, "w", encoding="utf-8", newline="\n") as fh:
            json.dump(VAL, fh, indent=1, ensure_ascii=False)
    print("wrote", out_table, "lines", len(LINES))


if __name__ == "__main__":
    main()
