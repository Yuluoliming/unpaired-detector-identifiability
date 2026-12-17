# -*- coding: utf-8 -*-
"""REV3-f, written AFTER the real table was saved and AFTER the two documents were opened.

It does not change rev3.py.  It imports the frozen functions of rev3.py and computes a few
extra readings that the two documents quote but that rules R7 / R8 do not list
(direction counts, totals, full-precision values of borderline roundings).
These are my own readings of what the documents mean; each one says which formula was used.

Usage: python -B derive_for_docs.py <input root> <REV3_values.json> <output txt>
"""
import sys
import os
import json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rev3  # noqa: E402

OUT = []


def p(s=""):
    OUT.append(s)


def main():
    root, valpath, outpath = sys.argv[1], sys.argv[2], sys.argv[3]
    with open(valpath, encoding="utf-8") as fh:
        VAL = json.load(fh)
    P = lambda *a: os.path.join(root, *a)
    AZ = rev3.load_block(P("studies", "FSH1", "S2_Z.json"))
    AJ = rev3.load_block(P("studies", "FSH1", "S2_J.json"))
    BZm = rev3.load_block(P("studies", "FSH2", "S2_Z.json"), "merged")
    BZs = rev3.load_block(P("studies", "FSH2", "S2_Z.json"), "split")
    BJ = rev3.load_block(P("studies", "FSH2", "S2_J.json"), "merged")
    NZ = json.load(open(P("_audit", "FND5p", "S2_z.json"), encoding="utf-8"))
    NJ = json.load(open(P("_audit", "FND5p", "S3_jpsi.json"), encoding="utf-8"))

    def zc(blk):
        return np.array([float(NZ["data"]["cell_class_counts"][str(c)]["N2"]) for c in blk["cells"]]), np.ones(len(blk["cells"]))

    def jc(blk, which="N2"):
        c = np.array([float(NJ["central"][str(c)][which]["sig"]) for c in blk["cells"]])
        bs = np.array([float(NJ["central"][str(c)][which]["bs"]) for c in blk["cells"]])
        return c, 1 + 2 * bs

    def FN(blk, ng, wq, nuis=False):
        if blk["res"] == "Z":
            c, i = zc(blk)
            return rev3.fisher(blk, ng, wq, c, i, (0.0, 0.0), nuis=nuis)
        c, i = jc(blk)
        return rev3.fisher(blk, ng, wq, c, i, rev3.BASE_FLOOR, nuis=nuis)

    def red(blk, ng, wq, k):
        F, N = FN(blk, ng, wq)
        return rev3.nonneg(F - k * N, rev3.prior_sigma(ng))

    s2 = rev3.prior_sigma(2)
    s4 = rev3.prior_sigma(4)
    n2 = rev3.pnames(2)
    n4 = rev3.pnames(4)

    # ---- self-check of this wrapper against the frozen table
    Fb = red(AZ, 2, True, 2) + red(AJ, 2, True, 2)
    r, e, S = rev3.rho_err(Fb, s2)
    ref = VAL["R7a both withQ k=2 rho:"]
    dev = max(abs(r[i] - ref[n2[i]]) for i in range(12))
    p("self-check: max |rho(this script) - rho(REV3_values.json)| for R7a both withQ k=2 = {:.2e}".format(dev))
    assert dev < 1e-12

    # ---- 1 totals
    p("")
    p("[1] totals of data counts")
    p("  Z, sum of N2 over the {} cells of A-Z: {:.0f}".format(len(AZ["cells"]), zc(AZ)[0].sum()))
    p("  J/psi, sum of N2.sig over the {} cells of A-J: {:.1f}".format(len(AJ["cells"]), jc(AJ)[0].sum()))
    p("  J/psi, sum of all.sig over the {} cells of A-J: {:.1f}".format(len(AJ["cells"]), jc(AJ, "all")[0].sum()))
    for nm, rel in [("A-Z", ("studies", "FSH1", "S2_Z.json")), ("A-J", ("studies", "FSH1", "S2_J.json")),
                    ("B-Z", ("studies", "FSH2", "S2_Z.json")), ("B-J", ("studies", "FSH2", "S2_J.json"))]:
        d = json.load(open(P(*rel), encoding="utf-8"))
        p("  {}: n_pairs={} n_eff_pairs={} seed={} trial={} sum(weight_cell_range)={:.1f}".format(
            nm, d.get("n_pairs"), d.get("n_eff_pairs"), d.get("seed"), d.get("trial"), float(np.nansum(d["weight_cell_range"]))))
    p("  sqrt(5138589 / 385185) = {:.4f}".format(np.sqrt(5138589 / 385185)))

    # ---- 2 full precision of borderline roundings
    p("")
    p("[2] full-precision values (from REV3_values.json)")
    for lab, keys in [("R7a Z withQ k=2 rho:", ["s_g1", "kappa_g0", "d_g0", "kappa_g1"]),
                      ("R7a J withQ k=2 rho:", ["kappa_g1", "d_g1", "eps_g1"]),
                      ("R7a both withQ k=2 rho:", ["a_g0", "s_g1", "kappa_g0", "d_g0", "kappa_g1"]),
                      ("R7a both withQ k=2 post err:", ["a_g0"]),
                      ("R7a Z withQ k=2 post err:", ["a_g0"])]:
        p("  {} ".format(lab) + " ".join("{}={:.6g}".format(k, VAL[lab][k]) for k in keys))
    for key in ["k=2 p=0 w=0.03", "k=2 p=0.0001 w=0.03", "k=2 p=0.0003 w=0.03", "k=2 p=0.001 w=0.03"]:
        v = VAL["R7c"][key]
        p("  R7c {} : eps_g0={:.6f} eps_g1={:.6f} a_g0 rho={:.6f} -> a_g0 post err={:.4g}".format(key, v["eps_g0"], v["eps_g1"], v["a_g0"], v["a_g0"] * 2e-3))
    for lab in ["R8b sigQ=0.0001 both Z=merged k=2", "R8b sigQ=0.001 both Z=split k=2", "R8b sigQ=0.003 both Z=split k=1",
                "R8b sigQ=0.003 both Z=split k=2", "R8a Z Z=split withQ k=2", "R8a Z Z=split noQ k=2", "R8a Z Z=merged withQ k=2"]:
        v = VAL[lab]
        p("  {} : rho(d_g0)={:.6f} rho(d_g1)={:.6f} err0={:.5g} err1={:.5g} sd(d0-d1)={:.5g} sd(d0+d1)={:.5g}".format(
            lab, v["rho0"], v["rho1"], v["err0"], v["err1"], v["sdm"], v["sdp"]))
    p("  R8d : " + " ".join("{}={:.5g}".format(k, v) for k, v in VAL["R8d"].items()))
    p("  R7g : " + " ".join("{}={:.5g}".format(k, v) for k, v in VAL["R7g"].items()))
    dk = {k: abs(VAL["R7a Z withQ k=2 rho:"][k] - VAL["R7a both withQ k=2 rho:"][k]) for k in n2}
    p("  |rho(Z) - rho(both)|, FSH1 withQ k=2: " + " ".join("{}={:.5f}".format(k, dk[k]) for k in n2))
    p("  prior of d_g0 +- d_g1 = sqrt(2e-3^2 + 8e-3^2) = {:.5g}; / sd(d0-d1) split noQ Z k=2 = {:.2f}".format(
        np.hypot(2e-3, 8e-3), np.hypot(2e-3, 8e-3) / VAL["R8a Z Z=split noQ k=2"]["sdm"]))
    a, b = VAL["R8a Z Z=merged withQ k=2"], VAL["R8a Z Z=split withQ k=2"]
    p("  merged / split (Z, withQ, k=2): err(d_g0) {:.3f}  err(d_g1) {:.3f}  sd(d0-d1) {:.3f}".format(a["err0"] / b["err0"], a["err1"] / b["err1"], a["sdm"] / b["sdm"]))
    c = VAL["R8c"]
    e1b = VAL["R7a both withQ k=2 post err:"]
    e1z = VAL["R7a Z withQ k=2 post err:"]
    p("  R8c: x/err = {:.3f}, {:.3f}; err / FSH1 d err (both) = {:.3f}, {:.3f}; err / FSH1 d err (Z only) = {:.3f}, {:.3f}; err / FSH2 d err (Z merged) = {:.3f}, {:.3f}".format(
        c["x(d_g0)"] / c["err(d_g0)"], c["x(d_g1)"] / c["err(d_g1)"],
        c["err(d_g0)"] / e1b["d_g0"], c["err(d_g1)"] / e1b["d_g1"], c["err(d_g0)"] / e1z["d_g0"], c["err(d_g1)"] / e1z["d_g1"],
        c["err(d_g0)"] / a["err0"], c["err(d_g1)"] / a["err1"]))
    p("  1e-3 / err(d_g0): FSH2 both merged {:.2f}; FSH2 both split {:.2f}; FSH1 both {:.2f}".format(
        1e-3 / VAL["R8a both Z=merged withQ k=2"]["err0"], 1e-3 / VAL["R8a both Z=split withQ k=2"]["err0"], 1e-3 / e1b["d_g0"]))

    # ---- 3 eigen-direction band counts
    def bands(Ft, sig):
        ri, U = rev3.eig_rho(Ft, sig)
        return ri, U, int((ri < 0.5).sum()), int(((ri >= 0.5) & (ri <= 0.9)).sum()), int((ri > 0.9).sum())

    p("")
    p("[3] eigen-direction counts (rho_i = 1/sqrt(1+lambda_i) of diag(s) F_tot diag(s)); data / partial / prior")
    for k in [2, 1]:
        for nm, Ft in [("Z withQ", red(AZ, 2, True, k)), ("J withQ", red(AJ, 2, True, k)),
                       ("both withQ", red(AZ, 2, True, k) + red(AJ, 2, True, k)),
                       ("both noQ", red(AZ, 2, False, k) + red(AJ, 2, False, k)),
                       ("Z noQ", red(AZ, 2, False, k))]:
            ri, U, nd, npa, npr = bands(Ft, s2)
            p("  FSH1 2grp {} k={}: {} / {} / {} ; rho_i sorted: {}".format(nm, k, nd, npa, npr, " ".join("{:.4f}".format(x) for x in np.sort(ri))))
            if nm == "both noQ":
                for i in np.argsort(-ri)[:2]:
                    v = U[:, i]
                    top = sorted(range(12), key=lambda j: -v[j] ** 2)[:3]
                    p("      direction rho_i={:.6f}: ".format(ri[i]) + ", ".join("{} {:.4f}".format(n2[j], v[j] ** 2) for j in top) + " (squared components)")
        Ft4 = red(AZ, 4, True, k) + red(AJ, 4, True, k)
        ri, U, nd, npa, npr = bands(Ft4, s4)
        p("  FSH1 4grp both withQ k={}: {} / {} / {} ; rho_i sorted: {}".format(k, nd, npa, npr, " ".join("{:.3f}".format(x) for x in np.sort(ri))))

    # ---- 4 clipped negative eigenvalues, four groups
    p("")
    p("[4] negative eigenvalues set to zero in R4 (four groups, withQ, k=2)")
    tot = 0
    for nm, blk in [("Z", AZ), ("J", AJ)]:
        F, N = FN(blk, 4, True)
        M = (F - 2 * N) * np.outer(s4, s4)
        w = np.linalg.eigvalsh(0.5 * (M + M.T))
        nneg = int((w < 0).sum())
        nneg_tol = int((w < -1e-9 * np.abs(w).max()).sum())
        tot += nneg
        p("  {}: {} of 24 strictly negative ({} below -1e-9 of the largest)".format(nm, nneg, nneg_tol))
    p("  total Z + J: {}".format(tot))
    for ng, sg in [(2, s2)]:
        for nm, blk in [("Z", AZ), ("J", AJ)]:
            F, N = FN(blk, ng, True)
            M = (F - 2 * N) * np.outer(sg, sg)
            w = np.linalg.eigvalsh(0.5 * (M + M.T))
            p("  (two groups, {}: {} of 12 strictly negative)".format(nm, int((w < 0).sum())))

    # ---- 5 sum / difference of d in prior units (FSH1 P7 reading)
    p("")
    p("[5] FSH1, only Z, noQ: rho of the directions (d_g0/s +- d_g1/s)/sqrt2 in prior units = sqrt(v' (I + sFs)^-1 v)")
    for k in [2, 1, 0]:
        Ft = red(AZ, 2, False, k)
        A = Ft * np.outer(s2, s2)
        C = np.linalg.inv(0.5 * (A + A.T) + np.eye(12))
        vs = np.zeros(12)
        vs[[4, 10]] = 1 / np.sqrt(2)
        vd = np.zeros(12)
        vd[4], vd[10] = 1 / np.sqrt(2), -1 / np.sqrt(2)
        e_s = np.array([1, 1]) / np.sqrt(2)
        e_o = np.array([1, -1]) / np.sqrt(2)
        p("  k={}: sum {:.6f}  difference {:.6f}   (R8-style physical-unit same {:.6f} opposite {:.6f})".format(
            k, np.sqrt(vs @ C @ vs), np.sqrt(vd @ C @ vd), rev3.rho_dir(Ft, s2, e_s), rev3.rho_dir(Ft, s2, e_o)))

    # ---- 6 data-only error of eps
    p("")
    p("[6] FSH1 both withQ k=2, 'data only' error of eps")
    r, e, S = rev3.rho_err(Fb, s2)
    for i in [5, 11]:
        one_d = 1 / np.sqrt(1 / e[i] ** 2 - 1 / s2[i] ** 2)
        p("  {}: 1/sqrt(1/post^2 - 1/prior^2) = {:.4g}".format(n2[i], one_d))
    try:
        A = Fb * np.outer(s2, s2)
        w = np.linalg.eigvalsh(0.5 * (A + A.T))
        Ci = np.linalg.inv(0.5 * (A + A.T))
        p("  sqrt(diag(F_tot^-1)): eps_g0 {:.4g}  eps_g1 {:.4g}   (smallest eigenvalue of sFs: {:.3g})".format(
            np.sqrt(Ci[5, 5]) * s2[5], np.sqrt(Ci[11, 11]) * s2[11], w.min()))
    except np.linalg.LinAlgError:
        p("  F_tot is singular; no prior-free inverse")

    # ---- 7 sigma_Q = 8e-4 (the document interpolates to it)
    p("")
    p("[7] FSH2 both withQ, sigma_Q = 8e-4 (document: 'about 0.4 unsplit, 0.3 split'), same recipe as R8(b)")
    s14 = np.concatenate([s2, [s2[4], s2[10]]])
    for nm, blk in [("merged", BZm), ("split", BZs)]:
        for k in [2, 1]:
            F, N = FN(blk, 2, True, nuis=True)
            M = rev3.nonneg(F - k * N, s14)
            Cc = M[12:, 12:] + np.eye(2) / (8e-4) ** 2
            Zeff = M[:12, :12] - M[:12, 12:] @ np.linalg.solve(Cc, M[:12, 12:].T)
            r, e, S = rev3.rho_err(Zeff + red(BJ, 2, True, k), s2)
            p("  Z={} k={}: rho(d_g0)={:.4f} rho(d_g1)={:.4f} err(d_g0)={:.4g}".format(nm, k, r[4], r[10], e[4]))

    # ---- 8 number of scenarios implied by R8(a) + R8(b)
    p("")
    p("[8] FSH2 scenario count implied by R8(a)+(b): sigma_Q=0: Z x 2 binnings x 2 + J x 2 + both x 2 x 2 = 10; sigma_Q>0: 4 x 2 x 2 = 16; total 26")

    with open(outpath, "w", encoding="utf-8", newline="\n") as fh:
        fh.write("\n".join(OUT) + "\n")
    print("\n".join(OUT))


if __name__ == "__main__":
    main()
