# -*- coding: utf-8 -*-
"""REV3: independent recomputation of the FSH1 and FSH2 readings (second reader).

Everything follows rules R1-R8 of the task book, implemented from the text.
Nothing from fsh1.py / fsh2.py or from any S3 / closing block is used.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
OUT = os.path.join(ROOT, "studies", "REV3")
P4 = ["a", "kappa", "c", "s", "d", "eps"]
NAMES12 = [p + "_g" + str(g) for g in (0, 1) for p in P4]
NAMES24 = [p + "_g" + str(i) for i in (0, 1, 2, 3) for p in P4]
K6 = ["a_g0", "eps_g0", "kappa_g0", "a_g1", "eps_g1", "kappa_g1"]
I6 = [0, 5, 1, 6, 11, 7]
LINES = []


def emit(s=""):
    LINES.append(s)
    print(s)


def load(p):
    with open(p, encoding="utf-8") as fh:
        return json.load(fh)


# ---------------------------------------------------------------- priors (R2)
def prior24():
    csd = [2e-3, 2e-3, 8e-3, 8e-3]
    s = np.zeros(24)
    for i in range(4):
        s[i * 6 + 0] = 2e-3
        s[i * 6 + 1] = 0.15
        s[i * 6 + 2] = csd[i]
        s[i * 6 + 3] = csd[i]
        s[i * 6 + 4] = csd[i]
        s[i * 6 + 5] = 3e-3
    return s


def prior12(scale=1.0):
    csd = [2e-3, 8e-3]
    v = []
    for g in range(2):
        v += [2e-3, 0.15, csd[g], csd[g], csd[g], 3e-3]
    return np.array(v) * scale


# ---------------------------------------------------------------- R1
def merge(col):
    """(..., 24) parameter axis -> (..., 12)."""
    c = np.asarray(col, dtype=float)
    return np.concatenate([c[..., 0:6] + c[..., 6:12], c[..., 12:18] + c[..., 18:24]], axis=-1)


def merge_jm(J):
    """(C, 24) derivative matrix rows -> (C, 12)."""
    return merge(J)


# ---------------------------------------------------------------- blocks
class Block:
    def __init__(self, path, which):
        d = load(path)
        self.res = d["res"]
        self.cells = [int(c) for c in d["cells"]]
        self.wcr = np.array(d["weight_cell_range"], float)
        if which is None:
            src = d
        else:
            src = d["bins"][which]
        self.wb = np.array(src["weight_bin"], float)
        self.st = np.array(src["stats"], float)
        self.cp = np.array(src["cov_pair"], float)
        self.jc = np.array(src["jac"], float)
        self.jd = np.array(src["jac_dev"], float)
        self.ncell = len(self.cells)
        self.per = self.wb.shape[0] // self.ncell

    def region(self, c):
        lo, hi = c * self.per, (c + 1) * self.per
        return lo, hi


def counts_Z(blk):
    return np.array([N_Z[c] for c in blk.cells], float), None


def counts_J(which):
    if which == "N2":
        return (np.array([N_J2[c] for c in blk_j.cells], float),
                np.array([BS_J2[c] for c in blk_j.cells], float))
    return (np.array([N_Jall[c] for c in blk_j.cells], float),
            np.array([BS_Jall[c] for c in blk_j.cells], float))


# ---------------------------------------------------------------- R3, R4
def fisher_block(blk, Nc, bs, floor_p, floor_w, use_charge,
                 param_of=("z", "j"), sigma_point=None, charge_sys=None):
    """Return (F, N) of the derivative-vector size (12, or 14 when charge_sys).

    param_of[0] = 'z' when the 1/sigma_Q shrinkage is applied to this block.
    """
    nstat = 3 if use_charge else 2
    extra_on = charge_sys is not None and charge_sys > 0
    npar = 14 if extra_on else 12
    F = np.zeros((npar, npar))
    Nn = np.zeros((npar, npar))

    def build(raw):
        # raw (nb, 3, 24) -> (nb*nstat, npar)
        r = raw[:, 0:nstat, :]
        r = merge(r)
        if extra_on:
            add = np.zeros(r.shape[:-1] + (2,))
            if use_charge:
                add[:, 2, :] = r[:, 2, 4:6]
            r = np.concatenate([r, add], axis=-1)
        return r.reshape(r.shape[0] * nstat, -1)

    for c in range(blk.ncell):
        if not (np.isfinite(blk.wcr[c]) and blk.wcr[c] > 0):
            continue
        lo, hi = blk.region(c)
        wb, st, cp, jc, jdv = blk.wb[lo:hi], blk.st[lo:hi], blk.cp[lo:hi], blk.jc[lo:hi], blk.jd[:, lo:hi]
        nb_ = Nc[c] * wb / blk.wcr[c]
        ok = (np.isfinite(nb_) & (nb_ >= 100)
              & np.all(np.isfinite(cp), axis=(1, 2))
              & np.all(np.isfinite(jc), axis=(1, 2))
              & np.all(np.isfinite(jdv), axis=(2, 3)).all(axis=0))
        sel = np.where(ok)[0]
        if sel.size == 0:
            continue
        nbs = sel.size
        V = np.zeros((nbs * nstat, nbs * nstat))
        for i, b in enumerate(sel):
            infl = 1.0
            if blk.res == "J":
                infl = 1.0 + 2.0 * bs[c]
            V[i * nstat:(i + 1) * nstat, i * nstat:(i + 1) * nstat] = (
                infl * cp[b][0:nstat, 0:nstat] / nb_[b])
        if floor_p > 0.0:
            ip = np.arange(nbs) * nstat
            V[np.ix_(ip, ip)] += (floor_p * 3.0969) ** 2
        if floor_w > 0.0:
            iw = np.arange(nbs) * nstat + 1
            sd = st[sel, 1]
            V[np.ix_(iw, iw)] += floor_w ** 2 * np.outer(sd, sd)
        Vinv = np.linalg.inv(V)
        J = build(jc[sel])
        F += J.T @ Vinv @ J
        acc = np.zeros_like(F)
        for i in range(16):
            D = build(jdv[i][sel])
            acc += D.T @ Vinv @ D
        Nn += (15.0 / 16.0) * acc
    return F, Nn


def nonneg(M, sigma):
    M = 0.5 * (M + M.T)
    ds = 1.0 / sigma
    W = (M * ds[:, None]) * ds[None, :]
    W = 0.5 * (W + W.T)
    lam, U = np.linalg.eigh(W)
    lam = np.where(lam > 0.0, lam, 0.0)
    Wp = (U * lam) @ U.T
    return (Wp * sigma[:, None]) * sigma[None, :]


def posterior(Ft, sigma):
    Sig = np.linalg.inv(Ft + np.diag(1.0 / sigma ** 2))
    rho = np.sqrt(np.clip(np.diag(Sig), 0.0, None)) / sigma
    return Sig, rho


def bucket(r):
    return "data" if r < 0.5 else ("prior" if r > 0.9 else "partial")


def shrink(F14, N14, sigma14, sigq):
    Ft = nonneg(F14 - 2.0 * N14, sigma14)
    C = Ft[12:, 12:].copy()
    C[np.diag_indices(2)] += 1.0 / sigq ** 2
    B = Ft[:12, 12:]
    return Ft[:12, :12] - B @ np.linalg.solve(C, B.T)


# ---------------------------------------------------------------- scenario
ZSIG = prior12(1.0)


def zmat(blocks, use_charge, floor_p, floor_w, k, sigq=None):
    """Non-negative Z contribution, resolved for one k."""
    tot = np.zeros((12, 12))
    for key in blocks:
        blk = BLK[key]
        Nc, _ = np.array([N_Z[c] for c in blk.cells], float), None
        if sigq:
            F14, N14 = fisher_block(blk, Nc, None, floor_p, floor_w, use_charge,
                                    charge_sys=sigq)
            s14 = np.concatenate([ZSIG, [s for s in (ZSIG[4], ZSIG[10])]])
            if k == 2:
                m = shrink(F14, N14, s14, sigq)
            else:
                Ft = nonneg(F14 - k * N14, s14)
                C = Ft[12:, 12:].copy()
                C[np.diag_indices(2)] += 1.0 / sigq ** 2
                B = Ft[:12, 12:]
                m = Ft[:12, :12] - B @ np.linalg.solve(C, B.T)
            tot += m
        else:
            F, Nn = fisher_block(blk, Nc, None, floor_p, floor_w, use_charge)
            tot += nonneg(F - k * Nn, ZSIG)
    return tot


def jmat(which, use_charge, floor_p, floor_w, k, all_events=False):
    blk = BLK["B-J merged"] if which is None else BLK[which]
    if all_events:
        Nc = np.array([N_Jall[c] for c in blk.cells], float)
        bs = np.array([BS_Jall[c] for c in blk.cells], float)
    else:
        Nc = np.array([N_J2[c] for c in blk.cells], float)
        bs = np.array([BS_J2[c] for c in blk.cells], float)
    F, Nn = fisher_block(blk, Nc, bs, floor_p, floor_w, use_charge)
    return nonneg(F - k * Nn, ZSIG)


def scenario(z_blocks=("A-Z",), with_j=True, jwhich=None, all_events=False,
             use_charge=True, floor_p=3e-4, floor_w=0.03, prior_scale=1.0,
             sigq=None):
    """Return dict k -> (Sigma, rho) for z_blocks ('A-Z' / 'B-Z merged' / ...)."""
    sig = prior12(prior_scale)
    out = {}
    for k in (2, 1, 0):
        Ft = np.zeros((12, 12))
        if z_blocks is not None:
            Fz = zmat(list(z_blocks), use_charge, floor_p, floor_w, k, sigq)
            Ft += Fz
        if with_j:
            Fj = jmat(jwhich, use_charge, floor_p, floor_w, k, all_events)
            Ft += Fj
        out[k] = posterior(Ft, sig)
    return out


# ---------------------------------------------------------------- inputs
def main():
    global N_Z, N_J2, BS_J2, N_Jall, BS_Jall, BLK
    p = lambda *a: os.path.join(ROOT, *a)
    zf = load(p("_audit", "FND5p", "S2_z.json"))
    jf = load(p("_audit", "FND5p", "S3_jpsi.json"))
    N_Z = {int(k): float(v["N2"]) for k, v in zf["data"]["cell_class_counts"].items()}
    cen = {int(k): v for k, v in jf["central"].items() if k.isdigit()}
    N_J2 = {k: float(v["N2"]["sig"]) for k, v in cen.items()}
    BS_J2 = {k: float(v["N2"]["bs"]) for k, v in cen.items()}
    N_Jall = {k: float(v["all"]["sig"]) for k, v in cen.items()}
    BS_Jall = {k: float(v["all"]["bs"]) for k, v in cen.items()}
    BLK = {
        "A-Z": Block(p("studies", "FSH1", "S2_Z.json"), None),
        "A-J": Block(p("studies", "FSH1", "S2_J.json"), None),
        "A-Y": Block(p("studies", "FSH1", "S2_Y.json"), None),
        "B-Z merged": Block(p("studies", "FSH2", "S2_Z.json"), "merged"),
        "B-Z split": Block(p("studies", "FSH2", "S2_Z.json"), "split"),
        "B-J merged": Block(p("studies", "FSH2", "S2_J.json"), "merged"),
    }
    emit("REV3 table -- independent recomputation by a second reader")
    emit("bucket: rho<0.5 data, >0.9 prior, else partial; reading uses k=2")
    emit()

    # ---------------------------------------------------------- R7(a)
    sc = {
        "Zonly charge": dict(z_blocks=("A-Z",), with_j=False),
        "Zonly nocharge": dict(z_blocks=("A-Z",), with_j=False, use_charge=False),
        "Jonly charge": dict(z_blocks=None, with_j=True, jwhich="A-J"),
        "Jonly nocharge": dict(z_blocks=None, with_j=True, jwhich="A-J", use_charge=False),
        "ZplusJ charge": dict(z_blocks=("A-Z",), with_j=True, jwhich="A-J"),
        "ZplusJ nocharge": dict(z_blocks=("A-Z",), with_j=True, jwhich="A-J", use_charge=False),
    }
    R7A = {}
    for tag, kw in sc.items():
        r = scenario(**kw)
        R7A[tag] = r
        for k in (2, 1, 0):
            emit("R7(a) k={} {} rho: ".format(k, tag)
                 + " ".join("{}={:.4f}".format(n, r[k][1][i]) for i, n in enumerate(NAMES12)))
        emit("R7(a) k=2 {} post_err: ".format(tag)
             + " ".join("{}={:.4e}".format(n, np.sqrt(r[2][0][i, i])) for i, n in enumerate(NAMES12)))
    emit()

    # ---------------------------------------------------------- R7(b) four groups
    for k in (2, 0):
        s24 = prior24()
        Ft = np.zeros((24, 24))
        for key in ("A-Z", "A-J"):
            blk = BLK[key]
            Nc = np.array([N_Z[c] for c in blk.cells], float) if blk.res == "Z" \
                else np.array([N_J2[c] for c in blk.cells], float)
            bs = None if blk.res == "Z" else np.array([BS_J2[c] for c in blk.cells], float)
            fp, fw = (3e-4, 0.03) if blk.res == "J" else (0.0, 0.0)
            F, Nn = fisher_block4(blk, Nc, bs, fp, fw)
            Ft += nonneg(F - k * Nn, s24)
        Sig, rho = posterior(Ft, s24)
        emit("R7(b) k={} ZplusJ charge four-groups rho: ".format(k)
             + " ".join("{}={:.4f}".format(n, rho[i]) for i, n in enumerate(NAMES24)))
        if k == 2:
            emit("R7(b) k=2 post_err: " + " ".join("{}={:.4e}".format(n, np.sqrt(Sig[i, i]))
                                                   for i, n in enumerate(NAMES24)))
    emit()

    # ---------------------------------------------------------- R7(c) floor scan
    for fp in (0.0, 1e-4, 3e-4, 1e-3):
        for fw in (0.0, 0.01, 0.03, 0.05, 0.10):
            r = scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J", floor_p=fp, floor_w=fw)
            rho = r[2][1]
            emit("R7(c) floor_p={:.0e} floor_w={:.2f} ".format(fp, fw)
                 + " ".join("{}={:.4f}".format(nm, rho[i]) for nm, i in zip(K6, I6)))
    emit()

    # ---------------------------------------------------------- R7(d) prior scale
    for ps in (0.5, 1.0, 2.0):
        r = scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J", prior_scale=ps)
        sig = prior12(ps)
        Ft = np.linalg.inv(r[2][0]) - np.diag(1.0 / sig ** 2)
        W = np.diag(sig) @ Ft @ np.diag(sig)
        lam = np.linalg.eigvalsh(0.5 * (W + W.T))
        rhoi = 1.0 / np.sqrt(1.0 + np.clip(lam, 0.0, None))
        emit("R7(d) prior x{} eigendirs n_data(<0.5)={} n_prior(>0.9)={} sorted_eigen_rho: ".format(
            ps, int((rhoi < 0.5).sum()), int((rhoi > 0.9).sum()))
            + " ".join("{:.3f}".format(x) for x in np.sort(rhoi)))
        emit("R7(d) prior x{} eigen-mode labels of the 12 eigenvalues: ".format(ps)
             + " ".join("{}={:.3f}".format(n, r) for n, r in
                        sorted(zip(NAMES12, r[2][1]), key=lambda t: t[1])))
    emit()

    # ---------------------------------------------------------- R7(e) J/psi all
    base = R7A["ZplusJ charge"]
    allo = scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J", all_events=True)
    for k in (2, 1, 0):
        emit("R7(e) k={} Jpsi-all-events ZplusJ rho: ".format(k)
             + " ".join("{}={:.4f}".format(n, allo[k][1][i]) for i, n in enumerate(NAMES12)))
        d = np.abs(allo[k][1] - base[k][1])
        i = int(np.nanargmax(d))
        emit("R7(e) k={} max|d rho| vs (a) = {:.4f} at {} ({:.3f} -> {:.3f})".format(
            k, d[i], NAMES12[i], base[k][1][i], allo[k][1][i]))
    emit("R7(e) k=2 post_err all-events: " + " ".join(
        "{}={:.4e}".format(n, np.sqrt(allo[2][0][i, i])) for i, n in enumerate(NAMES12)))
    emit()

    # ---------------------------------------------------------- R7(f) extrapolation
    Sz = R7A["Zonly charge"][2][0]
    Sb = base[2][0]
    for g in (0, 1):
        ia, ie, ic, isd, idd = 6 * g, 6 * g + 5, 6 * g + 2, 6 * g + 3, 6 * g + 4
        for pt in (100, 200, 500, 1000):
            vals = {}
            for tag, S in (("both", Sb), ("Zonly", Sz)):
                sc_e = np.sqrt(S[ia, ia] + S[ie, ie] / pt ** 2 - 2 * S[ia, ie] / pt)
                cu_e = (pt / 45.0) * np.sqrt(0.5 * S[ic, ic] + 0.5 * S[isd, isd] + S[idd, idd])
                vals[tag] = (sc_e, cu_e)
            emit("R7(f) g{} pT={} scale_err both={:.4e} Zonly={:.4e} | curvature_err both={:.4e} Zonly={:.4e}".format(
                g, pt, vals["both"][0], vals["Zonly"][0], vals["both"][1], vals["Zonly"][1]))
    emit()

    # ---------------------------------------------------------- R7(g) old-style
    def oldstyle(zkey, use_charge, with_j=False):
        blk = BLK[zkey]
        Nc = blk.wcr.copy()
        F, Nn = fisher_block(blk, Nc, None, 0.0, 0.0, use_charge)
        M = F - 2.0 * Nn
        if not with_j:
            return M
        jb = BLK["B-J merged"] if zkey.startswith("B") else BLK["A-J"]
        Ncj = np.array([N_J2[c] for c in jb.cells], float)
        bsj = np.array([BS_J2[c] for c in jb.cells], float)
        Fj, Nj = fisher_block(jb, Ncj, bsj, 3e-4, 0.03, use_charge)
        return M + (Fj - 2.0 * Nj)
    dirs = (("a_g0=a_g1=1", {"a_g0": 1.0, "a_g1": 1.0}, 7.25e-5),
            ("kappa_g0=kappa_g1=1", {"kappa_g0": 1.0, "kappa_g1": 1.0}, 1.13e-2),
            ("c_g0=c_g1=1", {"c_g0": 1.0, "c_g1": 1.0}, 1.00e-4),
            ("c_g0=1", {"c_g0": 1.0}, 1.45e-4))
    for nm, d, ref in dirs:
        v = np.zeros(12)
        for n2, val in d.items():
            v[NAMES12.index(n2)] = val
        for tag, Mv in (("Zonly nocharge", oldstyle("A-Z", False)),
                        ("Zonly charge(extra)", oldstyle("A-Z", True)),
                        ("ZplusJ nocharge(extra)", oldstyle("A-Z", False, True))):
            val = 1.0 / np.sqrt(v @ Mv @ v)
            emit("R7(g) {} dir[{}] M=F-2N, no non-negativity: 1/sqrt(v^T M v)={:.4e} /ref {:.3e} = {:.4f}".format(
                tag, nm, val, ref, val / ref))
    emit()

    # ---------------------------------------------------------- R7(h)
    # P2
    for g in (0, 1):
        ic, isd, idd = 6 * g + 2, 6 * g + 3, 6 * g + 4
        def cu(S):
            return (200.0 / 45.0) * np.sqrt(0.5 * S[ic, ic] + 0.5 * S[isd, isd] + S[idd, idd])
        emit("R7(h) P2 g{} pT=200 curvature_err both={:.4e} Zonly={:.4e} ratio={:.4f} |ratio-1|={:.4f}".format(
            g, cu(Sb), cu(Sz), cu(Sb) / cu(Sz), abs(cu(Sb) / cu(Sz) - 1.0)))
    # P3
    sig = prior12()
    for k in (2, 1):
        r = scenario(z_blocks=("A-Z",), with_j=False, use_charge=True)
        Sig = r[k][0]
        Ft = np.linalg.inv(Sig) - np.diag(1.0 / sig ** 2)
        Wz = np.diag(sig) @ Ft @ np.diag(sig)
        lam, U = np.linalg.eigh(0.5 * (Wz + Wz.T))
        rhoi = 1.0 / np.sqrt(1.0 + np.clip(lam, 0.0, None))
        ae = [0, 5, 6, 11]
        hit = [j for j in range(12) if rhoi[j] > 0.9 and np.sum(U[ae, j] ** 2) >= 0.5]
        emit("R7(h) P3 k={} #dirs(rho_i>0.9 & ae>=0.5)={}".format(k, len(hit)))
        for j in hit:
            v = U[:, j].copy()
            if v[np.argmax(np.abs(v))] < 0:
                v = -v
            out = []
            for kb in (2, 1):
                r2 = scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J")
                Sb2 = r2[kb][0]
                Fb2 = np.linalg.inv(Sb2) - np.diag(1.0 / sig ** 2)
                Wb2 = np.diag(sig) @ Fb2 @ np.diag(sig)
                out.append("k{}={:.4f}".format(kb, np.sqrt(v @ np.linalg.inv(np.eye(12) + Wb2) @ v)))
            emit("R7(h) P3 k={} dir rho_i={:.4f} ae_frac={:.4f} v=[{}] both_reading {}".format(
                k, rhoi[j], np.sum(U[ae, j] ** 2),
                " ".join("{:.3f}".format(x) for x in v), " ".join(out)))
    # P4
    for k in (2, 1):
        rb = scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J", floor_w=0.05)
        rz = scenario(z_blocks=("A-Z",), with_j=False)
        for g in (0, 1):
            i = 6 * g + 1
            eb, ez = np.sqrt(rb[k][0][i, i]), np.sqrt(rz[k][0][i, i])
            emit("R7(h) P4 k={} kappa_g{} both_err={:.4e} Zonly_err={:.4e} ratio={:.4f} |ratio-1|={:.4f}".format(
                g, k, eb, ez, eb / ez, abs(eb / ez - 1.0)))
    # P5
    for k in (2, 1):
        for tag in ("Zonly charge", "Zonly nocharge", "ZplusJ charge", "ZplusJ nocharge"):
            rho = R7A[tag][k][1]
            emit("R7(h) P5 k={} {} d_g0={:.4f} d_g1={:.4f}".format(k, tag, rho[4], rho[10]))
    # P1
    by = BLK["A-Y"]
    sz_sp = prior12()
    for k in (2, 1):
        rb = scenario(z_blocks=("A-Z",), with_j=True, jwhich="A-J")[k][0]
        rz = scenario(z_blocks=("A-Z",), with_j=False)[k][0]
        ratios = []
        for c in range(by.ncell):
            lo, hi = by.region(c)
            wb = by.wb[lo:hi]
            j = by.jc[lo:hi, 0, :]
            ok = np.isfinite(j).all(axis=1) & (wb > 0) & np.isfinite(wb)
            g = (j[ok] * wb[ok, None]).sum(axis=0) / wb[ok].sum()
            g2 = merge(g)
            ez = np.sqrt(g2 @ rz @ g2)
            eb = np.sqrt(g2 @ rb @ g2)
            ratios.append(ez / eb)
            emit("R7(h) P1 k={} region {} Y_peak_err Zonly={:.4e} both={:.4e} ratio={:.4f}".format(
                k, by.cells[c], ez, eb, ez / eb))
        emit("R7(h) P1 k={} median ratio Zonly/both = {:.4f}".format(k, float(np.median(ratios))))
        emit("R7(h) P1 k={} ratios: {}".format(k, " ".join("{:.3f}".format(x) for x in ratios)))
    emit()

    # ---------------------------------------------------------- R8
    ZH = ("B-Z merged",)
    ZS = ("B-Z split",)
    S2 = {}
    for kind, zb in (("merged", ZH), ("split", ZS)):
        for tag, kw in (("Zonly", dict(z_blocks=zb, with_j=False)),
                        ("Jonly", dict(z_blocks=None, with_j=True, jwhich="B-J merged")),
                        ("ZplusJ", dict(z_blocks=zb, with_j=True, jwhich="B-J merged"))):
            for uc in ("charge", "nocharge"):
                r = scenario(use_charge=(uc == "charge"), **kw)
                S2[(kind, tag, uc)] = r
                for k in (2, 1):
                    Sig, rho = r[k]
                    emit("R8(a) {} {} {} k={} d_g0 rho={:.4f} err={:.4e} | d_g1 rho={:.4f} err={:.4e}".format(
                        kind, tag, uc, k, rho[4], np.sqrt(Sig[4, 4]), rho[10], np.sqrt(Sig[10, 10])))
                Sig2 = r[2][0]
                e_dif = np.zeros(12); e_dif[4] = 1; e_dif[10] = -1
                e_sum = np.zeros(12); e_sum[4] = 1; e_sum[10] = 1
                emit("R8(a) {} {} {} s(d0-d1)={:.4e} s(d0+d1)={:.4e}".format(
                    kind, tag, uc, np.sqrt(e_dif @ Sig2 @ e_dif), np.sqrt(e_sum @ Sig2 @ e_sum)))
                for kk in (2, 1, 0):
                    rs, ro = dir_rho(r[kk][0])
                    emit("R8(a) {} {} {} dir_rho k={} same={:.4f} opp={:.4f}".format(kind, tag, uc, kk, rs, ro))
    emit()

    # (b)
    for sigq in (0.0, 1e-4, 3e-4, 1e-3, 3e-3):
        for kind, zb in (("merged", ZH), ("split", ZS)):
            for tag, kw in (("Zonly", dict(z_blocks=zb, with_j=False)),
                            ("ZplusJ", dict(z_blocks=zb, with_j=True, jwhich="B-J merged"))):
                r = scenario(use_charge=True, sigq=(sigq if sigq > 0 else None), **kw)
                for k in (2, 1):
                    Sig, rho = r[k]
                    emit("R8(b) sigma_Q={:.0e} {} {} k={} d_g0 rho={:.4f} err={:.4e} | d_g1 rho={:.4f} err={:.4e}".format(
                        sigq, kind, tag, k, rho[4], np.sqrt(Sig[4, 4]), rho[10], np.sqrt(Sig[10, 10])))
                for kk in (2, 1, 0):
                    rs, ro = dir_rho(r[kk][0])
                    emit("R8(b) sigma_Q={:.0e} {} {} dir_rho k={} same={:.4f} opp={:.4f}".format(
                        sigq, kind, tag, kk, rs, ro))
    emit()

    # (c)
    bz = BLK["B-Z merged"]
    U, q, w = [], [], []
    skip = 0
    for b in range(bz.wb.shape[0]):
        wb, jb, vb, qb = bz.wb[b], bz.jc[b], bz.cp[b][2][2], bz.st[b][2]
        if not (np.isfinite(wb) and wb > 0 and np.isfinite(vb) and vb > 0
                and np.isfinite(qb) and np.isfinite(jb).all()
                and np.isfinite(bz.cp[b]).all() and np.isfinite(bz.st[b]).all()):
            skip += 1
            continue
        jm = merge(jb)
        U.append([jm[2, 4], jm[2, 10]])
        q.append(qb)
        w.append(wb / vb)
    U = np.array(U); q = np.array(q); w = np.array(w)
    A = (U * w[:, None]).T @ U
    x = np.linalg.solve(A, (U * w[:, None]).T @ q)
    sx = np.sqrt(np.diag(np.linalg.inv(A)))
    emit("R8(c) sim Z charge baseline in d units: g0 {:+.4e} +/- {:.2e} ; g1 {:+.4e} +/- {:.2e} (bins used {}, skipped {})".format(
        x[0], sx[0], x[1], sx[1], len(q), skip))
    emit()

    # (d)
    for kind in ("merged", "split"):
        M = oldstyle("B-Z " + kind, False)
        for nm, d, ref in (("a_g0=a_g1=1", {"a_g0": 1.0, "a_g1": 1.0}, 7.25e-5),
                           ("kappa_g0=kappa_g1=1", {"kappa_g0": 1.0, "kappa_g1": 1.0}, 1.13e-2),
                           ("c_g0=c_g1=1", {"c_g0": 1.0, "c_g1": 1.0}, 1.00e-4),
                           ("c_g0=1", {"c_g0": 1.0}, 1.45e-4)):
            v = np.zeros(12)
            for n2, val in d.items():
                v[NAMES12.index(n2)] = val
            val = 1.0 / np.sqrt(v @ M @ v)
            emit("R8(d) {} dir[{}] 1/sqrt(v^T M v)={:.4e} /ref {:.3e} = {:.4f}".format(
                kind, nm, val, ref, val / ref))
    emit()

    # (e)
    for kind, zb in (("merged", ZH), ("split", ZS)):
        r = scenario(z_blocks=zb, with_j=True, jwhich="B-J merged")
        S2[(kind, "ZplusJ", "charge")] = r
        for k in (0, 1, 2):
            Sig, rho = r[k]
            emit("R8(e) {} k={} rho: ".format(kind, k)
                 + " ".join("{}={:.4f}".format(n, rho[i]) for i, n in enumerate(NAMES12)))
            if k == 2:
                emit("R8(e) {} k=2 post_err: ".format(kind)
                     + " ".join("{}={:.4e}".format(n, np.sqrt(Sig[i, i])) for i, n in enumerate(NAMES12)))
    emit()

    # (f)
    bz = BLK["B-Z split"]
    for cls in range(4):
        d0, d1, wtot = [], [], 0.0
        for b in range(bz.wb.shape[0]):
            if b % 4 != cls:
                continue
            jb, wb = bz.jc[b], bz.wb[b]
            if not (np.isfinite(wb) and wb > 0 and np.isfinite(jb).all() and np.isfinite(bz.st[b]).all()):
                continue
            jm = merge(jb)
            d0.append(jm[2, 4] * 45.0)
            d1.append(jm[2, 10] * 45.0)
            wtot += wb
        emit("R8(f) class {}: median(dq/dd_g0*45)={:+.4f} median(dq/dd_g1*45)={:+.4f} sum_weight_bin={:.1f} n_bins={}".format(
            cls, float(np.median(d0)), float(np.median(d1)), wtot, len(d0)))
    emit()

    # (g)
    f1z = R7A["Zonly charge"][2][1]
    f1b = R7A["ZplusJ charge"][2][1]
    f2z = S2[("merged", "Zonly", "charge")][2][1]
    f2b = S2[("merged", "ZplusJ", "charge")][2][1]
    pairs = [("k=2 Zonly", f1z, f2z), ("k=2 ZplusJ", f1b, f2b)]
    # the same comparison on the k=1 reading (extra, not asked)
    r1z = scenario(z_blocks=("B-Z merged",), with_j=False)[1][1]
    r1b = scenario(z_blocks=("B-Z merged",), with_j=True, jwhich="B-J merged")[1][1]
    pairs.append(("k=1 Zonly(extra)", R7A["Zonly charge"][1][1], r1z))
    pairs.append(("k=1 ZplusJ(extra)", R7A["ZplusJ charge"][1][1], r1b))
    for tag, a, b in pairs:
        d = b - a
        i = int(np.argmax(np.abs(d)))
        emit("R8(g) {} max|delta rho|={:.4f} at {} (FSH1 {:.4f} -> FSH2 {:.4f})".format(
            tag, abs(d[i]), NAMES12[i], a[i], b[i]))
        emit("R8(g) {} bucket differs: {}".format(
            tag, ", ".join(NAMES12[j] for j in range(12) if bucket(a[j]) != bucket(b[j])) or "none"))
    for tag, a, b in pairs[:2]:
        for j, n in enumerate(NAMES12):
            emit("R8(g) {} {} FSH1={:.4f}({}) FSH2={:.4f}({})".format(
                tag, n, a[j], bucket(a[j]), b[j], bucket(b[j])))
    # extra: direction (d_g0 +- d_g1) rho of FSH1 (R8(a) definition applied to FSH1)
    for tag, r in (("FSH1 Zonly charge", R7A["Zonly charge"]), ("FSH1 Jonly charge", R7A["Jonly charge"]),
                   ("FSH1 ZplusJ charge", R7A["ZplusJ charge"]),
                   ("FSH1 Zonly nocharge", R7A["Zonly nocharge"]),
                   ("FSH1 ZplusJ nocharge", R7A["ZplusJ nocharge"])):
        for kk in (2, 1, 0):
            rs, ro = dir_rho(r[kk][0])
            e_s = np.zeros(12); e_s[4] = 1; e_s[10] = 1
            e_o = np.zeros(12); e_o[4] = 1; e_o[10] = -1
            emit("R8(g) (extra) {} dir_rho k={} same={:.4f} opp={:.4f} ; s(d0+d1)={:.4e} s(d0-d1)={:.4e}".format(
                tag, kk, rs, ro, np.sqrt(e_s @ r[2][0] @ e_s), np.sqrt(e_o @ r[2][0] @ e_o)))
    return None


def dir_rho(Sig):
    """rho of the d_g0 +- d_g1 directions from the 12x12 posterior Sigma."""
    sig = prior12()
    Ft = np.linalg.inv(Sig) - np.diag(1.0 / sig ** 2)
    D = [4, 10]
    O = [i for i in range(12) if i not in D]
    S = Ft[np.ix_(D, D)] - Ft[np.ix_(D, O)] @ np.linalg.solve(
        Ft[np.ix_(O, O)] + np.diag(1.0 / sig[O] ** 2), Ft[np.ix_(O, D)])
    out = []
    for e in (np.array([1.0, 1.0]) / np.sqrt(2), np.array([1.0, -1.0]) / np.sqrt(2)):
        I = max(float(e @ S @ e), 0.0)
        P = e[0] ** 2 / sig[4] ** 2 + e[1] ** 2 / sig[10] ** 2
        out.append(np.sqrt(P / (P + I)))
    return out[0], out[1]


def fisher_block4(blk, Nc, bs, floor_p, floor_w):
    nstat = 3
    F = np.zeros((24, 24))
    Nn = np.zeros((24, 24))
    for c in range(blk.ncell):
        if not (np.isfinite(blk.wcr[c]) and blk.wcr[c] > 0):
            continue
        lo, hi = blk.region(c)
        wb, st, cp, jc, jdv = blk.wb[lo:hi], blk.st[lo:hi], blk.cp[lo:hi], blk.jc[lo:hi], blk.jd[:, lo:hi]
        nb_ = Nc[c] * wb / blk.wcr[c]
        ok = (np.isfinite(nb_) & (nb_ >= 100) & np.all(np.isfinite(cp), axis=(1, 2))
              & np.all(np.isfinite(jc), axis=(1, 2))
              & np.all(np.isfinite(jdv), axis=(2, 3)).all(axis=0))
        sel = np.where(ok)[0]
        if sel.size == 0:
            continue
        nbs = sel.size
        V = np.zeros((nbs * nstat, nbs * nstat))
        for i, b in enumerate(sel):
            infl = 1.0 + 2.0 * bs[c] if blk.res == "J" else 1.0
            V[i * nstat:(i + 1) * nstat, i * nstat:(i + 1) * nstat] = infl * cp[b] / nb_[b]
        if floor_p > 0.0:
            ip = np.arange(nbs) * nstat
            V[np.ix_(ip, ip)] += (floor_p * 3.0969) ** 2
        if floor_w > 0.0:
            iw = np.arange(nbs) * nstat + 1
            sd = st[sel, 1]
            V[np.ix_(iw, iw)] += floor_w ** 2 * np.outer(sd, sd)
        Vinv = np.linalg.inv(V)
        J = jc[sel].reshape(nbs * nstat, 24)
        F += J.T @ Vinv @ J
        acc = np.zeros_like(F)
        for i in range(16):
            D = jdv[i][sel].reshape(nbs * nstat, 24)
            acc += D.T @ Vinv @ D
        Nn += (15.0 / 16.0) * acc
    return F, Nn


if __name__ == "__main__":
    try:
        main()
    finally:
        with open(os.path.join(OUT, "REV3_table.txt"), "w", encoding="utf-8") as fh:
            fh.write("\n".join(LINES) + "\n")
        print("written REV3_table.txt with", len(LINES), "lines")

