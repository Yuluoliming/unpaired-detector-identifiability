# REV3-r: independent recomputation of the FSH1 and FSH2 readings.
# Second reader. Implements R1-R8 of the task book from scratch.
import json
import sys
import math

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"

MASS_Z = 3.0969
FLOOR_P_BASE = 3.0e-4
FLOOR_W_BASE = 0.03
NOISE_FACTOR = 15.0 / 16.0

KINDS6 = ["a", "kappa", "c", "s", "d", "eps"]
IDX = {k: i for i, k in enumerate(KINDS6)}


# ---------------------------------------------------------------- R1, R2
def sigma_vec(groups, prior_scale=1.0):
    if groups == 4:
        cvals = [2e-3, 2e-3, 8e-3, 8e-3]
    elif groups == 2:
        cvals = [2e-3, 8e-3]
    else:
        raise ValueError("groups")
    s = []
    for g in range(groups):
        for k in KINDS6:
            if k == "a":
                s.append(2e-3)
            elif k == "kappa":
                s.append(0.15)
            elif k in ("c", "s", "d"):
                s.append(cvals[g])
            elif k == "eps":
                s.append(3e-3)
    return np.array(s) * prior_scale


def param_names(groups):
    return [k + "_g" + str(g) for g in range(groups) for k in KINDS6]


def pindex(kind, g):
    return g * 6 + IDX[kind]


def reg(jac, groups):
    """R1: merge 4 groups into 2 along last axis (24 -> 12)."""
    if groups == 4:
        return jac
    return np.concatenate([jac[..., 0:6] + jac[..., 6:12],
                           jac[..., 12:18] + jac[..., 18:24]], axis=-1)


# ---------------------------------------------------------------- loading
def load_block(path):
    with open(path, encoding="utf-8") as f:
        d = json.load(f)
    out = {}
    if "bins" in d:
        for mode in ("merged", "split"):
            b = d["bins"][mode]
            out[mode] = dict(weight_bin=np.array(b["weight_bin"], dtype=float),
                             stats=np.array(b["stats"], dtype=float),
                             cov_pair=np.array(b["cov_pair"], dtype=float),
                             jac=np.array(b["jac"], dtype=float),
                             jac_dev=np.array(b["jac_dev"], dtype=float))
    else:
        m = dict(weight_bin=np.array(d["weight_bin"], dtype=float),
                 stats=np.array(d["stats"], dtype=float),
                 cov_pair=np.array(d["cov_pair"], dtype=float),
                 jac=np.array(d["jac"], dtype=float),
                 jac_dev=np.array(d["jac_dev"], dtype=float))
        out["merged"] = m
        out["split"] = m
    out["cells"] = [int(c) for c in d["cells"]]
    out["weight_cell_range"] = np.array(d["weight_cell_range"], dtype=float)
    out["res"] = d["res"]
    return out


def load_files():
    R = {}
    R["az"] = load_block(ROOT + r"\studies\FSH1\S2_Z.json")
    R["aj"] = load_block(ROOT + r"\studies\FSH1\S2_J.json")
    R["ay"] = load_block(ROOT + r"\studies\FSH1\S2_Y.json")
    R["bz"] = load_block(ROOT + r"\studies\FSH2\S2_Z.json")
    R["bj"] = load_block(ROOT + r"\studies\FSH2\S2_J.json")
    with open(ROOT + r"\_audit\FND5p\S2_z.json", encoding="utf-8") as f:
        nz = json.load(f)
    R["N_Z"] = {int(c): float(nz["data"]["cell_class_counts"][str(c)]["N2"])
                for c in nz["data"]["cell_class_counts"]}
    with open(ROOT + r"\_audit\FND5p\S3_jpsi.json", encoding="utf-8") as f:
        nj = json.load(f)
    R["N_J_sig"] = {int(c): float(nj["central"][str(c)]["N2"]["sig"])
                    for c in nj["central"] if c != "merged12"}
    R["N_J_all"] = {int(c): float(nj["central"][str(c)]["all"]["sig"])
                    for c in nj["central"] if c != "merged12"}
    R["bs_J"] = {int(c): float(nj["central"][str(c)]["N2"]["bs"])
                 for c in nj["central"] if c != "merged12"}
    R["bs_J_all"] = {int(c): float(nj["central"][str(c)]["all"]["bs"])
                     for c in nj["central"] if c != "merged12"}
    return R


# ---------------------------------------------------------------- R3
STATS_Q = (0, 1, 2)
STATS_NOQ = (0, 1)


def usable_mask(block, mode):
    """Bins that can enter the Fisher sum in ANY jac_dev replica: weight>0, cov, stats, jac,
    and all 16 jac_dev finite. Bins failing any of these are empty bins (NaN) and carry no
    information; they are dropped from the sum in every replica so the regions stay additive."""
    m = block[mode]
    ok = (m["weight_bin"] > 0)
    ok = ok & np.all(np.isfinite(m["cov_pair"]), axis=(1, 2))
    ok = ok & np.all(np.isfinite(m["stats"]), axis=1)
    ok = ok & np.all(np.isfinite(m["jac"]), axis=(1, 2))
    # a bin is unusable if any replica of its derivative is not finite
    dev_ok = np.all(np.isfinite(m["jac_dev"]), axis=(0, 2, 3))
    dev_ok = np.atleast_1d(dev_ok)
    if dev_ok.shape[0] == 1 and m["weight_bin"].shape[0] != 1:
        dev_ok = np.ones(m["weight_bin"].shape[0], dtype=bool)
    ok = ok & dev_ok
    return ok


def region_contribution(block, mode, groups, include_q, data_n, infl, floor_p, floor_w,
                        dev=None, extra_q=False, base_ok=None):
    wbr = block["weight_cell_range"]
    m = block[mode]
    wb = m["weight_bin"]
    stats = m["stats"]
    cov = m["cov_pair"]
    jac = m["jac"] if dev is None else m["jac_dev"][dev]
    if base_ok is None:
        base_ok = usable_mask(block, mode)
    ncell = wb.shape[0]
    cells = block["cells"]
    per = ncell // len(cells)
    sel = STATS_Q if include_q else STATS_NOQ
    s = len(sel)
    P = groups * 6
    Pfull = P + (2 if extra_q else 0)
    F = np.zeros((Pfull, Pfull))
    for c_i, c in enumerate(cells):
        if not (wbr[c_i] > 0):
            continue
        if c not in data_n:
            continue
        sl = slice(c_i * per, (c_i + 1) * per)
        nb = data_n[c] * wb[sl] / wbr[c_i]
        ok = (nb >= 100) & base_ok[sl]
        idx = np.nonzero(ok)[0]
        if idx.size == 0:
            continue
        nk = idx.size
        nbk = nb[idx]
        covr = cov[sl]
        statsr = stats[sl]
        jacr = jac[sl]
        V = np.zeros((nk * s, nk * s))
        f = infl[c]
        for q in range(nk):
            ab = np.arange(q * s, (q + 1) * s)
            V[np.ix_(ab, ab)] = f * covr[idx[q]][np.ix_(sel, sel)] / nbk[q]
        if floor_p != 0.0 or floor_w != 0.0:
            sd = statsr[:, 1]
            for q in range(nk):
                for r in range(nk):
                    V[q * s + 0, r * s + 0] += (floor_p * MASS_Z) ** 2
                    V[q * s + 1, r * s + 1] += floor_w ** 2 * sd[idx[q]] * sd[idx[r]]
        Vinv = np.linalg.inv(V)
        Jm = reg(jacr[idx][:, list(sel), :], groups)[:, :, :P]      # (nk, s, P)
        J = np.zeros((nk * s, Pfull))
        for q in range(nk):
            for si, s_i in enumerate(sel):
                J[q * s + si, :P] = Jm[q, s_i, :]
        if extra_q:
            # R8(b): nuisance param G has the d_gG derivative on the Q row, 0 on mass rows
            for g in range(groups):
                for q in range(nk):
                    J[q * s + 2, P + g] = Jm[q, 2, pindex("d", g)]
        F += J.T @ Vinv @ J
    return F


def resonance_matrix(block, mode, groups, include_q, k, data_n, infl, floor_p, floor_w,
                     sigma=None, extra_q=False):
    F = region_contribution(block, mode, groups, include_q, data_n, infl, floor_p, floor_w, extra_q=extra_q)
    N = np.zeros_like(F)
    for i in range(16):
        N += region_contribution(block, mode, groups, include_q, data_n, infl, floor_p, floor_w, dev=i,
                                 extra_q=extra_q)
    N *= NOISE_FACTOR
    M = F - k * N
    if sigma is not None:
        M = nonnegativeize(M, sigma)
    return M


def nonnegativeize(M, sigma):
    """R4: D M D, clip negative eigenvalues, D^-1 ... D^-1."""
    D = np.diag(sigma)
    Mt = D @ M @ D
    Mt = 0.5 * (Mt + Mt.T)
    w, U = np.linalg.eigh(Mt)
    Mt2 = (U * np.clip(w, 0.0, None)) @ U.T
    return np.diag(1.0 / sigma) @ Mt2 @ np.diag(1.0 / sigma)


# ---------------------------------------------------------------- R5
def posterior(Ftot, sigma):
    A = Ftot + np.diag(1.0 / sigma ** 2)
    return np.linalg.inv(0.5 * (A + A.T))


def rho_from_sigma(Sigma, sigma):
    return np.sqrt(np.diag(Sigma)) / sigma


def band(r):
    return "data" if r < 0.5 else ("prior" if r > 0.9 else "partial")


# ---------------------------------------------------------------- scenario
def scenario(R, which, groups=2, include_q=True, k=2, prior_scale=1.0,
             floor_p=FLOOR_P_BASE, floor_w=FLOOR_W_BASE, use_all_events=False,
             n_z_override=None, nonneg=True, blocks="FSH1", mode_z="merged", mode_j="merged"):
    if blocks == "FSH1":
        bz, bj = R["az"], R["aj"]
    else:
        bz, bj = R["bz"], R["bj"]
    sigma = sigma_vec(groups, prior_scale)
    Ftot = np.zeros((groups * 6, groups * 6))
    if which in ("Z", "both"):
        dn = dict(R["N_Z"]) if n_z_override is None else dict(n_z_override)
        infl = {c: 1.0 for c in dn}
        Ftot = Ftot + resonance_matrix(bz, mode_z, groups, include_q, k, dn, infl, 0.0, 0.0,
                                       sigma=sigma if nonneg else None)
    if which in ("J", "both"):
        dn = dict(R["N_J_all"] if use_all_events else R["N_J_sig"])
        infl = {c: 1.0 + 2.0 * (R["bs_J_all"] if use_all_events else R["bs_J"])[c] for c in dn}
        Ftot = Ftot + resonance_matrix(bj, mode_j, groups, include_q, k, dn, infl, floor_p, floor_w,
                                       sigma=sigma if nonneg else None)
    return Ftot


def z_with_qsys(R, k, sigma_q, mode_z, nonneg=True):
    """R8(b)."""
    sigma = sigma_vec(2)
    dn = dict(R["N_Z"])
    infl = {c: 1.0 for c in dn}
    if sigma_q == 0.0:
        return resonance_matrix(R["bz"], mode_z, 2, True, k, dn, infl, 0.0, 0.0, sigma=sigma)
    sigma14 = np.concatenate([sigma, [sigma[pindex("d", 0)], sigma[pindex("d", 1)]]])
    M14 = resonance_matrix(R["bz"], mode_z, 2, True, k, dn, infl, 0.0, 0.0, sigma=sigma14, extra_q=True)
    A = M14[:12, :12]
    B = M14[:12, 12:14]
    C = M14[12:14, 12:14].copy()
    C[0, 0] += 1.0 / sigma_q ** 2
    C[1, 1] += 1.0 / sigma_q ** 2
    return A - B @ np.linalg.solve(C, M14[12:14, :12])


def current_red(F, sigma, e):
    D = [pindex("d", 0), pindex("d", 1)]
    O = [i for i in range(12) if i not in D]
    inv = np.linalg.inv(F[np.ix_(O, O)] + np.diag(1.0 / sigma[O] ** 2))
    S = F[np.ix_(D, D)] - F[np.ix_(D, O)] @ inv @ F[np.ix_(O, D)]
    info = max(float(e @ S @ e), 0.0)
    Prior = e[0] ** 2 / sigma[D[0]] ** 2 + e[1] ** 2 / sigma[D[1]] ** 2
    return math.sqrt(Prior / (Prior + info))


def fmt(x, nd=4):
    return ("{0:." + str(nd) + "f}").format(x)


def fmtg(x):
    if x == 0:
        return "0"
    return "{0:.4g}".format(x)


def curve_err(S, g, pT):
    ic, is_, id_ = [pindex(x, g) for x in ("c", "s", "d")]
    return (pT / 45.0) * math.sqrt(max(0.5 * S[ic, ic] + 0.5 * S[is_, is_] + S[id_, id_], 0.0))


def scale_err(S, g, pT):
    ia, ie = pindex("a", g), pindex("eps", g)
    return math.sqrt(max(S[ia, ia] + S[ie, ie] / pT ** 2 - 2.0 * S[ia, ie] / pT, 0.0))


def main():
    R = load_files()
    lines = []
    P = lines.append
    sig = sigma_vec(2)
    names2 = param_names(2)
    sig4 = sigma_vec(4)
    names4 = param_names(4)

    P("REV3-r table: independent recomputation of FSH1 and FSH2 readings")
    P("prior sigma, 2 groups: " + ", ".join(names2[i] + "=" + fmtg(sig[i]) for i in range(12)))
    P("prior sigma, 4 groups: " + ", ".join(names4[i] + "=" + fmtg(sig4[i]) for i in range(24)))

    # ---------------- self check (A-Y sha too)
    import hashlib
    h = hashlib.sha256()
    with open(ROOT + r"\studies\FSH1\S2_Y.json", "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    P("A-Y sha256 = " + h.hexdigest())
    P("")
    P("bins per block: total / weight>0 / usable (all arrays + all jac_dev finite)")
    for lab, key in (("A-Z", "az"), ("A-J", "aj"), ("B-Z", "bz"), ("B-J", "bj")):
        for mode in ("merged", "split"):
            m = R[key][mode]
            u = usable_mask(R[key], mode)
            P("  " + lab + " " + mode + ": " + str(m["weight_bin"].shape[0]) + " / " + str(int((m["weight_bin"] > 0).sum())) +
              " / " + str(int(u.sum())) + " ; n(NaN jac)=" + str(int((~np.all(np.isfinite(m["jac"]), axis=(1, 2))).sum())) +
              " n(NaN dev)=" + str(int(np.size(m["jac_dev"]) - np.sum(np.isfinite(m["jac_dev"])))) )


    Fz = scenario(R, "Z", groups=2, include_q=True, k=0)
    r = rho_from_sigma(posterior(Fz, sig), sig)
    P("[SELF-CHECK] FSH1 only Z, withQ, k=0, 2 groups: rho(kappa_g0)=" + fmt(r[pindex("kappa", 0)], 5) +
      "  [four-group] " +
      fmt(rho_from_sigma(posterior(scenario(R, "Z", groups=4, include_q=True, k=0), sig4), sig4)[pindex("kappa", 0)], 5))

    # ---------------- R7(a)
    P("")
    P("=== R7(a) baseline, 2 groups, prior x1, base floors ===")
    base_a = {}
    for which in ("Z", "J", "both"):
        for iq in (True, False):
            tag = "R7a " + which + (" withQ" if iq else " noQ")
            for k in (2, 1, 0):
                F = scenario(R, which, groups=2, include_q=iq, k=k)
                S = posterior(F, sig)
                rr = rho_from_sigma(S, sig)
                base_a[(which, iq, k)] = rr
                P(tag + " k=" + str(k) + " rho: " + " ".join(names2[i] + "=" + fmt(rr[i]) for i in range(12)))
            F = scenario(R, which, groups=2, include_q=iq, k=2)
            S = posterior(F, sig)
            err = np.sqrt(np.diag(S))
            P(tag + " k=2 post err: " + " ".join(names2[i] + "=" + fmtg(err[i]) for i in range(12)))

    # ---------------- R7(b)
    P("")
    P("=== R7(b) four groups, withQ, base floors, prior x1, both ===")
    for k in (2, 0):
        F = scenario(R, "both", groups=4, include_q=True, k=k)
        S = posterior(F, sig4)
        rr = rho_from_sigma(S, sig4)
        P("R7b both 4grp withQ k=" + str(k) + " rho: " + " ".join(names4[i] + "=" + fmt(rr[i]) for i in range(24)))

    # ---------------- R7(c)
    P("")
    P("=== R7(c) floor scan, both withQ, prior x1 ===")
    show = [pindex("a", 0), pindex("eps", 0), pindex("kappa", 0),
            pindex("a", 1), pindex("eps", 1), pindex("kappa", 1)]
    P("floor_p floor_w | " + " ".join(names2[i] for i in show))
    F0, F1 = {}, {}
    for fp in (0.0, 1e-4, 3e-4, 1e-3):
        for fw in (0.0, 0.01, 0.03, 0.05, 0.10):
            F = scenario(R, "both", groups=2, include_q=True, k=2, floor_p=fp, floor_w=fw)
            rr = rho_from_sigma(posterior(F, sig), sig)
            P(fmtg(fp) + " " + fmtg(fw) + " | " + " ".join(fmt(rr[i]) for i in show))

    # ---------------- R7(d)
    P("")
    P("=== R7(d) eigen-direction bands of diag(sigma) F_tot diag(sigma), both withQ ===")
    for f in (0.5, 1.0, 2.0):
        s = sigma_vec(2, f)
        F = scenario(R, "both", groups=2, include_q=True, k=2, prior_scale=f)
        T = np.diag(s) @ F @ np.diag(s)
        lam = np.linalg.eigvalsh(0.5 * (T + T.T))
        rhoi = 1.0 / np.sqrt(1.0 + np.clip(lam, 0.0, None))
        P("R7d f=" + fmtg(f) + " n(data)=" + str(int((rhoi < 0.5).sum())) +
          " n(prior)=" + str(int((rhoi > 0.9).sum())) +
          " n(partial)=" + str(int(((rhoi >= 0.5) & (rhoi <= 0.9)).sum())))
        P("    rho_i sorted: " + " ".join(fmt(x, 3) for x in np.sort(rhoi)))

    # ---------------- R7(e)
    P("")
    P("=== R7(e) J/psi all events, both withQ, base floors ===")
    for k in (2, 1, 0):
        ra = rho_from_sigma(posterior(scenario(R, "both", groups=2, include_q=True, k=k, use_all_events=True), sig), sig)
        P("R7e all k=" + str(k) + " rho: " + " ".join(names2[i] + "=" + fmt(ra[i]) for i in range(12)))
        P("R7e all k=" + str(k) + " max|rho - rho_N2| = " + fmt(np.max(np.abs(ra - base_a[("both", True, k)])), 4))

    # ---------------- R7(f)
    P("")
    P("=== R7(f) extrapolation, both withQ base ===")
    for k in (2, 1):
        S = posterior(scenario(R, "both", groups=2, include_q=True, k=k), sig)
        for g in (0, 1):
            for pT in (100.0, 200.0, 500.0, 1000.0):
                P("R7f k=" + str(k) + " G=" + str(g) + " pT=" + fmtg(pT) +
                  " scale=" + fmtg(scale_err(S, g, pT)) + " curvature=" + fmtg(curve_err(S, g, pT)))

    # ---------------- R7(g)
    P("")
    P("=== R7(g) FSH1 old-style: only Z, noQ, N_c=weight_cell_range, M=F-2N, no non-neg ===")
    P("R7g " + oldstyle(R, R["az"], "merged"))

    # ---------------- R7(h)
    P("")
    P("=== R7(h) predictions ===")
    for k in (2, 1):
        Sb = posterior(scenario(R, "both", groups=2, include_q=True, k=k), sig)
        Sz = posterior(scenario(R, "Z", groups=2, include_q=True, k=k), sig)
        bits = []
        for g in (0, 1):
            cb, cz = curve_err(Sb, g, 200.0), curve_err(Sz, g, 200.0)
            bits.append("G" + str(g) + " both=" + fmtg(cb) + " Z=" + fmtg(cz) + " ratio-1=" + fmtg(cb / cz - 1.0) +
                        " abs=" + fmt(cb / cz - 1.0, 3))
        P("R7h P2 k=" + str(k) + " | " + " | ".join(bits))
    for k in (2, 1):
        Fz = scenario(R, "Z", groups=2, include_q=True, k=k)
        Fb = scenario(R, "both", groups=2, include_q=True, k=k)
        T = np.diag(sig) @ Fz @ np.diag(sig)
        lam, U = np.linalg.eigh(0.5 * (T + T.T))
        rhoi = 1.0 / np.sqrt(1.0 + np.clip(lam, 0.0, None))
        aeps = [pindex(x, g) for g in (0, 1) for x in ("a", "eps")]
        Sinv = np.linalg.inv(np.eye(12) + np.diag(sig) @ Fb @ np.diag(sig))
        cnt = 0
        for i in range(len(lam)):
            v = U[:, i]
            wae = float(np.sum(v[aeps] ** 2))
            if rhoi[i] > 0.9 and wae >= 0.5:
                cnt += 1
                val = math.sqrt(max(float(v @ Sinv @ v), 0.0))
                P("R7h P3 k=" + str(k) + " dir eig#" + str(i) + " rho_i(Z)=" + fmt(ri := rhoi[i], 3) +
                  " w(aeps)=" + fmt(wae, 3) + " |v|=" + fmtg(float(np.linalg.norm(v))) +
                  " sqrt(v^T I+... v)=" + fmtg(val))
                P("     v = " + " ".join(names2[j] + ":" + (fmtg(v[j]) if abs(v[j]) > 1e-7 else "0") for j in range(12)))
        if cnt == 0:
            P("R7h P3 k=" + str(k) + " : none")
        P("R7h P3 k=" + str(k) + " rho_i(Z) sorted: " + " ".join(fmt(x, 3) for x in np.sort(rhoi)))
    for k in (2, 1):
        Sb = posterior(scenario(R, "both", groups=2, include_q=True, k=k, floor_w=0.05), sig)
        Sz = posterior(scenario(R, "Z", groups=2, include_q=True, k=k, floor_w=0.05), sig)
        bits = []
        for g in (0, 1):
            ik = pindex("kappa", g)
            eb, ez = math.sqrt(Sb[ik, ik]), math.sqrt(Sz[ik, ik])
            bits.append("kappa_g" + str(g) + " both=" + fmtg(eb) + " Z=" + fmtg(ez) + " ratio-1=" + fmtg(eb / ez - 1.0) +
                        " abs=" + fmt(eb / ez - 1.0, 3))
        P("R7h P4 k=" + str(k) + " | " + " | ".join(bits))
    for k in (2, 1):
        rn_ = rho_from_sigma(posterior(scenario(R, "both", groups=2, include_q=False, k=k), sig), sig)
        rq_ = rho_from_sigma(posterior(scenario(R, "both", groups=2, include_q=True, k=k), sig), sig)
        P("R7h P5 k=" + str(k) + " d_g0 noQ=" + fmt(rn_[pindex("d", 0)]) + " withQ=" + fmt(rq_[pindex("d", 0)]) +
          " ; d_g1 noQ=" + fmt(rn_[pindex("d", 1)]) + " withQ=" + fmt(rq_[pindex("d", 1)]))
    for k in (2, 1):
        Sb = posterior(scenario(R, "both", groups=2, include_q=True, k=k), sig)
        Sz = posterior(scenario(R, "Z", groups=2, include_q=True, k=k), sig)
        ay = R["ay"]
        m = ay["merged"]
        ratios = []
        P("R7h P1 k=" + str(k) + ":")
        for c_i, c in enumerate(ay["cells"]):
            sl = slice(c_i * 12, (c_i + 1) * 12)
            wb = m["weight_bin"][sl]
            jac = m["jac"][sl][:, 0, :]
            ok = np.all(np.isfinite(jac), axis=1) & (wb > 0)
            if not np.any(ok):
                P("    cell " + str(c) + ": no usable bins")
                continue
            w = wb[ok]
            g = np.sum(w[:, None] * reg(jac[ok], 2), axis=0) / np.sum(w)
            eb = math.sqrt(max(float(g @ Sb @ g), 0.0))
            ez = math.sqrt(max(float(g @ Sz @ g), 0.0))
            ratios.append(ez / eb)
            P("    cell " + str(c) + " nbins=" + str(int(ok.sum())) + " errY_both=" + fmtg(eb) +
              " errY_Z=" + fmtg(ez) + " Z/both=" + fmt(ez / eb))
        P("R7h P1 k=" + str(k) + " median=" + fmt(float(np.median(ratios))) + " min=" + fmt(float(np.min(ratios))) +
          " max=" + fmt(float(np.max(ratios))))

    # ---------------- R8(a)
    P("")
    P("=== R8(a) FSH2, d_g0/d_g1, 2 groups, prior x1, base floors, J/psi merged ===")
    combo = []
    for dat in ("Z", "J", "both"):
        for zm in (("merged", "split") if dat != "J" else ("merged",)):
            for iq in (True, False):
                combo.append((dat, zm, iq))
    for dat, zm, iq in combo:
        tag = "R8a " + dat + " Z=" + zm + (" withQ" if iq else " noQ")
        for k in (2, 1, 0):
            F = scenario(R, dat, groups=2, include_q=iq, k=k, blocks="FSH2", mode_z=zm)
            S = posterior(F, sig)
            rr = rho_from_sigma(S, sig)
            id0, id1 = pindex("d", 0), pindex("d", 1)
            P(tag + " k=" + str(k) + " rho(d_g0)=" + fmt(rr[id0]) + " rho(d_g1)=" + fmt(rr[id1]) +
              " rho_same=" + fmt(current_red(F, sig, np.array([1.0, 1.0]) / math.sqrt(2))) +
              " rho_opp=" + fmt(current_red(F, sig, np.array([1.0, -1.0]) / math.sqrt(2))))
            if k in (2, 1):
                P(tag + " k=" + str(k) + " err(d_g0)=" + fmtg(math.sqrt(S[id0, id0])) +
                  " err(d_g1)=" + fmtg(math.sqrt(S[id1, id1])) +
                  " sd(d0-d1)=" + fmtg(math.sqrt(max(S[id0, id0] + S[id1, id1] - 2 * S[id0, id1], 0))) +
                  " sd(d0+d1)=" + fmtg(math.sqrt(max(S[id0, id0] + S[id1, id1] + 2 * S[id0, id1], 0))))

    # ---------------- R8(b)
    P("")
    P("=== R8(b) Q systematic sigma_Q, FSH2 withQ ===")
    for sq in (0.0, 1e-4, 3e-4, 1e-3, 3e-3):
        for dat in ("Z", "both"):
            for zm in (("merged", "split") if dat != "J" else ("merged",)):
                for k in (2, 1):
                    Fz = z_with_qsys(R, k, sq, zm)
                    if dat == "Z":
                        F = Fz
                    else:
                        F = Fz + scenario(R, "J", groups=2, include_q=True, k=k, blocks="FSH2")
                    S = posterior(F, sig)
                    rr = rho_from_sigma(S, sig)
                    id0, id1 = pindex("d", 0), pindex("d", 1)
                    P("R8b sigQ=" + fmtg(sq) + " " + dat + " Z=" + zm + " k=" + str(k) +
                      " rho(d_g0)=" + fmt(rr[id0]) + " rho(d_g1)=" + fmt(rr[id1]) +
                      " err(d_g0)=" + fmtg(math.sqrt(S[id0, id0])) + " err(d_g1)=" + fmtg(math.sqrt(S[id1, id1])) +
                      " rho_same=" + fmt(current_red(F, sig, np.array([1.0, 1.0]) / math.sqrt(2))))

    # ---------------- R8(c)
    P("")
    P("=== R8(c) Q baseline in d, FSH2 merged ===")
    P("R8c " + q_baseline(R))

    # ---------------- R8(d)
    P("")
    P("=== R8(d) FSH2 old-style: merged, N_c=weight_cell_range, M=F-2N, no non-neg ===")
    P("R8d " + oldstyle(R, R["bz"], "merged"))

    # ---------------- R8(e)
    P("")
    P("=== R8(e) FSH2 both withQ sigQ=0 ===")
    for zm in ("merged", "split"):
        for k in (0, 1, 2):
            F = scenario(R, "both", groups=2, include_q=True, k=k, blocks="FSH2", mode_z=zm)
            S = posterior(F, sig)
            rr = rho_from_sigma(S, sig)
            P("R8e Z=" + zm + " k=" + str(k) + " rho: " + " ".join(names2[i] + "=" + fmt(rr[i]) for i in range(12)))
            if k == 2:
                err = np.sqrt(np.diag(S))
                P("R8e Z=" + zm + " k=2 err: " + " ".join(names2[i] + "=" + fmtg(err[i]) for i in range(12)))

    # ---------------- R8(f)
    P("")
    P("=== R8(f) four-class check, FSH2 split ===")
    m = R["bz"]["split"]
    jac, st, wb = m["jac"], m["stats"], m["weight_bin"]
    fin = np.all(np.isfinite(jac), axis=(1, 2)) & np.all(np.isfinite(st), axis=1) & (wb > 0)
    for cls in range(4):
        mask = fin & (np.arange(wb.shape[0]) % 4 == cls)
        j = reg(jac[mask], 2)
        d0 = j[:, 2, pindex("d", 0)] * 45.0
        d1 = j[:, 2, pindex("d", 1)] * 45.0
        P("R8f class " + str(cls) + " nbins=" + str(int(mask.sum())) +
          " median(dQ/dd_g0*45)=" + fmtg(float(np.median(d0))) + " median(dQ/dd_g1*45)=" + fmtg(float(np.median(d1))) +
          " sum(weight_bin)=" + fmtg(float(wb[mask].sum())))

    # ---------------- R8(g)
    P("")
    P("=== R8(g) FSH1 vs FSH2 (2 groups, withQ, base, k=2) ===")
    for which in ("Z", "both"):
        r1 = rho_from_sigma(posterior(scenario(R, which, groups=2, include_q=True, k=2), sig), sig)
        r2 = rho_from_sigma(posterior(scenario(R, which, groups=2, include_q=True, k=2, blocks="FSH2", mode_z="merged"), sig), sig)
        d = r1 - r2
        P("R8g " + which + " max|drho|=" + fmt(np.max(np.abs(d)), 4))
        for i in range(12):
            P("    " + names2[i] + " FSH1=" + fmt(r1[i]) + " FSH2=" + fmt(r2[i]) + " FSH1-FSH2=" + fmt(d[i]) +
              " band " + band(r1[i]) + "/" + band(r2[i]))

    print("\n".join(lines))


def oldstyle(R, block, mode):
    wbr = block["weight_cell_range"]
    nz = {c: float(wbr[i]) for i, c in enumerate(block["cells"]) if wbr[i] > 0}
    F = region_contribution(block, mode, 2, False, nz, {c: 1.0 for c in nz}, 0.0, 0.0)
    N = np.zeros_like(F)
    for i in range(16):
        N += region_contribution(block, mode, 2, False, nz, {c: 1.0 for c in nz}, 0.0, 0.0, dev=i)
    N *= NOISE_FACTOR
    M = F - 2.0 * N
    ia = [pindex("a", 0), pindex("a", 1)]
    ik = [pindex("kappa", 0), pindex("kappa", 1)]
    ic = [pindex("c", 0), pindex("c", 1)]

    def st(ids, others_zero=True):
        v = np.zeros(12)
        v[ids] = 1.0
        return 1.0 / math.sqrt(float(v @ M @ v))
    out = []
    out.append("a(a_g0=a_g1=1)=" + fmtg(st(ia)) + " ratio/7.25e-5=" + fmtg(st(ia) / 7.25e-5))
    out.append("kappa=" + fmtg(st(ik)) + " ratio/1.13e-2=" + fmtg(st(ik) / 1.13e-2))
    out.append("c(c_g0=c_g1=1)=" + fmtg(st(ic)) + " ratio/1.00e-4=" + fmtg(st(ic) / 1.00e-4))
    out.append("c(c_g0 only)=" + fmtg(st([ic[0]])) + " ratio/1.45e-4=" + fmtg(st([ic[0]]) / 1.45e-4))
    return " | ".join(out)


def q_baseline(R):
    m = R["bz"]["merged"]
    jac, st, cov, wb = m["jac"], m["stats"], m["cov_pair"], m["weight_bin"]
    q = st[:, 2]
    v = cov[:, 2, 2]
    ok = np.all(np.isfinite(jac), axis=(1, 2)) & np.all(np.isfinite(st), axis=1) & np.all(np.isfinite(cov), axis=(1, 2))
    ok = ok & (v > 0) & (wb > 0)
    j = reg(jac[ok], 2)
    U = np.stack([j[:, 2, pindex("d", 0)], j[:, 2, pindex("d", 1)]], axis=1)
    w = wb[ok] / v[ok]
    M = U.T @ (w[:, None] * U)
    x = np.linalg.solve(M, U.T @ (w * q[ok]))
    cx = np.linalg.inv(M)
    return ("x(d_g0)=" + fmtg(float(x[0])) + " x(d_g1)=" + fmtg(float(x[1])) +
            " err(d_g0)=" + fmtg(math.sqrt(cx[0, 0])) + " err(d_g1)=" + fmtg(math.sqrt(cx[1, 1])) +
            " nbins=" + str(int(ok.sum())))


if __name__ == "__main__":
    main()
