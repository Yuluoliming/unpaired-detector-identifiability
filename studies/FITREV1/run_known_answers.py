"""FITREV1 known-answer tests (SPEC section 9), on made-up numbers.

T1  the four window numbers of section 4 against an explicit list of entries
T2  a badly scaled linear problem: one Gauss-Newton step, and scaled_inverse
T3  the finite-difference Jacobian against analytic derivatives, every row kind
T4  structure on the real input, without fitting
T5  the yield rows are invariant under a common rescaling of one resonance's N_m
"""

import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitrev  # noqa: E402

PASS = []


def report(name, ok, detail):
    PASS.append((name, ok))
    print("%s: %s   %s" % (name, "PASS" if ok else "FAIL", detail))


# ------------------------------------------------------------------ a made-up problem


def make_synthetic_payload(path, m_res=3.0969):
    """A two-cell, one-resonance problem with round numbers, written to `path`."""
    rng = np.random.RandomState(20261202)
    nc, nw = 5, 4
    arrays = {}
    for i, (cell, S, Nm, Nc, k0, k1) in enumerate(
            [(101, 1.0, 500.0, 520.0, 1.02, 0.001),
             (102, 3.0, 900.0, 880.0, 0.97, -0.002)]):
        pre = "Z_%d_" % cell
        xc = np.linspace(-2.0, 2.0, nc)
        arrays[pre + "xc"] = xc
        arrays[pre + "dc"] = np.array([40.0, 55.0, 70.0, 51.0, 33.0]) + 3.0 * i
        arrays[pre + "fc"] = np.array([0.31, 0.22, 0.19, 0.16, 0.12]) * (1.0 + 0.1 * i)
        arrays[pre + "sc"] = np.array([35.0, 48.0, 61.0, 44.0, 29.0]) + 2.0 * i
        arrays[pre + "xw"] = np.linspace(-0.3, 0.3, nw)
        # even integer template counts so that T1 can build an explicit entry list
        arrays[pre + "sw"] = np.array([12.0, 18.0, 22.0, 14.0]) if i == 0 else \
            np.array([20.0, 26.0, 30.0, 16.0])
        arrays[pre + "mu_b"] = np.array([-0.21, -0.07, 0.06, 0.19]) * (1.0 + 0.2 * i)
        arrays[pre + "v_b"] = np.array([0.010, 0.012, 0.009, 0.013]) * (1.0 + 0.3 * i)
        arrays[pre + "q_b"] = np.array([-0.30, -0.10, 0.10, 0.28])
        arrays[pre + "data4"] = np.array([120.0 + 10 * i, m_res + 0.01 * i,
                                          0.020 + 0.002 * i, -0.11 + 0.03 * i])
        arrays[pre + "der"] = 1e-3 * rng.randn(12, 4) * np.array([1.0, 1.0, 1.0, 1.0])
        if i == 0:
            # fw = 1 exactly at theta = 0 and no theta dependence of fw: T1 uses it
            base4 = np.array([1.0, 3.0, 0.25, -0.2])
            der = arrays[pre + "der"].copy()
            der[:, 0] = 0.0
            arrays[pre + "der"] = der
        else:
            base4 = np.array([0.42, m_res - 0.02, 0.031, 0.07])
        arrays[pre + "base4"] = base4
        arrays[pre + "S"] = np.array(S)
        arrays[pre + "N_m0"] = np.array(1200.0)
        Lh = np.tril(rng.randn(4, 4) * 0.1)
        Lh[np.diag_indices(4)] = np.array([1.0, 0.9, 0.8, 0.7])
        arrays[pre + "Lh"] = Lh

    arrays["prior"] = np.array([1e-2, 0.1, 1.0, 0.5, 1.0, 3e-3,
                                1e-2, 0.1, 1.0, 0.5, 1.0, 3e-3])
    x0 = np.zeros(20)
    x0[:12] = np.array([1e-3, 0.05, 0.02, 0.01, 1e-3, 5e-4,
                        2e-3, -0.03, 0.01, -0.02, 2e-3, -8e-4])
    x0[12:16] = np.array([500.0, 520.0, 1.02, 0.001])
    x0[16:20] = np.array([900.0, 880.0, 0.97, -0.002])
    arrays["x0"] = x0
    arrays["x_test"] = x0 + 0.1
    np.savez(os.path.join(path, "fit_inputs.npz"), **arrays)
    with open(os.path.join(path, "start.json"), "w") as fh:
        json.dump(dict(resonances=["Z"], cells={"Z": [101, 102]},
                       m_res={"Z": m_res}, sig_delta={"Z": 0.2},
                       tail_sigma=0.2,
                       names=["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0",
                              "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"],
                       n_ctrl={"Z": [nc, nc]}), fh)
    return path


# ------------------------------------------------------------------ T1


def t1(p):
    """Section 4 against an explicit list of window entries."""
    d = p.cell["Z"][0]
    theta = np.zeros(12)
    N_m = 200.0            # fw = 1, so N_w = 200 integers
    k0, k1 = 1.0, 0.0      # ws_i = sw_i, integers
    N_c = 500.0
    pred = p.window_pred(d, "Z", theta, N_m, N_c, k0, k1)

    masses = []
    charges = []
    # signal: 200 entries, mean 3.0, sum of squares about the mean = 200 * 0.25
    m_sig = d["base4"][1]
    v_sig = d["base4"][2]
    q_sig = d["base4"][3]
    for k in range(200):
        masses.append(m_sig + (0.5 if k % 2 else -0.5))
        charges.append(q_sig + (0.1 if k % 2 else -0.1))
    # background: bin i holds sw_i entries, mean mu_b_i + m_res, within-bin
    # sum of squares = sw_i * v_b_i (half at the two edges of a symmetric pair)
    for i in range(d["xw"].size):
        n_i = int(round(d["sw"][i]))
        mb = d["mu_b"][i] + p.m_res["Z"]
        vv = d["v_b"][i]
        qb = d["q_b"][i]
        for k in range(n_i):
            masses.append(mb + (np.sqrt(vv) if k % 2 else -np.sqrt(vv)))
            charges.append(qb + (0.05 if k % 2 else -0.05))
    masses = np.array(masses)
    charges = np.array(charges)
    n_direct = float(masses.size)
    mean_direct = masses.mean()
    var_direct = float(np.sum((masses - mean_direct) ** 2) / (masses.size - 1))
    charge_direct = charges.mean()

    ref = np.array([n_direct, mean_direct, var_direct, charge_direct])
    scale = np.array([n_direct, abs(mean_direct), var_direct, 1.0])
    err = np.max(np.abs(pred - ref) / scale)
    report("T1 window four numbers vs brute force", err < 1e-12,
           "max rel diff %.3e  (n %.1f mean %.9f var %.9f charge %.9f)"
           % (err, pred[0], pred[1], pred[2], pred[3]))


# ------------------------------------------------------------------ T2


def rel_err(si, inv):
    """max |a - b| / max |b|; entries whose true value is ~0 are not compared
    entry by entry, they carry cancellation noise only."""
    return float(np.max(np.abs(si - inv)) / np.max(np.abs(inv)))


def t2():
    """A linear problem with columns of very different scale (ratio 1e9)."""
    rng = np.random.RandomState(7)
    m, n = 9, 5
    Q, _ = np.linalg.qr(rng.randn(m, n))          # orthonormal columns
    scales = 10.0 ** np.array([0.0, 2.25, 4.5, 6.75, 9.0])
    A = Q * scales                                # column ratio exactly 1e9
    b = rng.randn(m)

    x_start = np.zeros(n)
    r = A.dot(x_start) - b
    d, *_ = np.linalg.lstsq(A, -r, rcond=None)
    x1 = x_start + d
    # closed form when the columns are orthogonal: x_i = (q_i . b) / scale_i
    x_ref = Q.T.dot(b) / scales
    err_step = np.max(np.abs(x1 - x_ref) / np.abs(x_ref))
    ok_step = err_step < 1e-8

    # scaled_inverse against the plain inverse, where that is computable.
    # (a) orthogonal columns, ratio 1e3
    scal_a = 10.0 ** np.array([0.0, 0.75, 1.5, 2.25, 3.0])
    Aa = Q * scal_a
    AtAa = Aa.T.dot(Aa)
    rel_a = rel_err(fitrev.scaled_inverse(AtAa), np.linalg.inv(AtAa))
    # (b) a full Gram matrix whose plain inverse is computable (column ratio 1e2)
    M = rng.randn(n, n) + 3.0 * np.eye(n)
    A2 = Q.dot(np.diag(10.0 ** np.array([0.0, 0.5, 1.0, 1.5, 2.0]))).dot(M)
    AtA2 = A2.T.dot(A2)
    rel_b = rel_err(fitrev.scaled_inverse(AtA2), np.linalg.inv(AtA2))
    # informational: the same two families at ratio 1e9, where the plain inverse
    # is no longer computable to 1e-8 -- not a pass/fail criterion
    AtAbig = A.T.dot(A)
    info_o = rel_err(fitrev.scaled_inverse(AtAbig), np.linalg.inv(AtAbig))
    A3 = Q.dot(np.diag(scales)).dot(M)
    AtA3 = A3.T.dot(A3)
    info_f = rel_err(fitrev.scaled_inverse(AtA3), np.linalg.inv(AtA3))

    ok = ok_step and rel_a < 1e-8 and rel_b < 1e-8
    report("T2 badly scaled linear problem", bool(ok),
           "one GN step vs closed form %.2e (ratio 1e9) ; scaled_inverse vs plain "
           "inverse: orthogonal Gram 1e3 %.2e, full Gram 1e2 %.2e ; "
           "[informational, plain inverse not computable: orthogonal 1e9 %.1e, "
           "full 1e9 %.1e]" % (err_step, rel_a, rel_b, info_o, info_f))


# ------------------------------------------------------------------ T3


def window_derivs(p, d, res, theta, Nm, Nc, k0, k1, idx, j):
    """Analytic d(n, mean, var, charge)/d x_idx, SPEC section 4."""
    der = d["der"]
    if idx < 12:
        dfw, dm, dv, dq = der[idx, 0], der[idx, 1], der[idx, 2], der[idx, 3]
    else:
        dfw = dm = dv = dq = 0.0
    dNm = 1.0 if idx == j else 0.0
    dk0 = 1.0 if idx == j + 2 else 0.0
    dk1 = 1.0 if idx == j + 3 else 0.0

    fw, m_m, v_m, q_m = d["base4"] + der.T.dot(theta)
    sw = d["sw"]
    xw = d["xw"]
    mb = d["mu_b"] + p.m_res[res]
    ws = (k0 + k1 * xw) * sw
    B = ws.sum()
    M1 = float(np.dot(ws, mb))
    M2 = float(np.dot(ws, d["v_b"] + mb * mb))
    Q = float(np.dot(ws, d["q_b"]))

    dB = dk0 * sw.sum() + dk1 * np.dot(xw, sw)
    dM1 = dk0 * np.dot(sw, mb) + dk1 * np.dot(xw * sw, mb)
    dM2 = dk0 * np.dot(sw, d["v_b"] + mb * mb) + dk1 * np.dot(xw * sw, d["v_b"] + mb * mb)
    dQ = dk0 * np.dot(sw, d["q_b"]) + dk1 * np.dot(xw * sw, d["q_b"])

    N_w = fw * Nm
    dNw = dfw * Nm + fw * dNm
    n = N_w + B
    dn = dNw + dB
    bm = M1 / B
    dbm = (dM1 * B - M1 * dB) / B ** 2
    vsum = M2 - M1 * M1 / B
    dvsum = dM2 - (2.0 * M1 * dM1 * B - M1 ** 2 * dB) / B ** 2
    mean = (N_w * m_m + M1) / n
    dmean = (dNw * m_m + N_w * dm + dM1 - mean * dn) / n
    F = N_w * (v_m + (m_m - mean) ** 2) + vsum + B * (bm - mean) ** 2
    dF = (dNw * (v_m + (m_m - mean) ** 2)
          + N_w * (dv + 2.0 * (m_m - mean) * (dm - dmean))
          + dvsum
          + dB * (bm - mean) ** 2
          + 2.0 * B * (bm - mean) * (dbm - dmean))
    var = F / (n - 1.0)
    dvar = dF / (n - 1.0) - F * dn / (n - 1.0) ** 2
    charge = (N_w * q_m + Q) / n
    dcharge = (dNw * q_m + N_w * dq + dQ - charge * dn) / n
    return np.array([dn, dmean, dvar, dcharge])


def analytic_jacobian(p, x, metric="N", sds=None, cfg="P2"):
    theta = x[:12]
    lay = p.row_layout[cfg]
    J = np.zeros((p.nrow(cfg), p.n_par))
    for res in p.resonances:
        d_list = p.cell[res]
        n_m = np.array([x[p.cell_index[(res, i)]] for i in range(len(d_list))])
        n_m = np.array([n_m[i] for i in range(len(d_list))])
        L = float(n_m.sum())
        for i, d in enumerate(d_list):
            j = p.cell_index[(res, i)]
            Nm, Nc, k0, k1 = x[j], x[j + 1], x[j + 2], x[j + 3]
            nc = d["xc"].size
            rows = lay[res]["cells"][i]
            kv = k0 + k1 * d["xc"]
            pred = d["fc"] * Nc + kv * d["sc"]
            if metric == "N":
                sd = np.sqrt(np.maximum(d["dc"], 1.0) + np.maximum(kv, 0.0) ** 2 * d["sc"])
            else:
                sd = sds[res][i]
            dsd_dkv = np.maximum(kv, 0.0) * d["sc"] / sd
            for idx, dpred, dkv in (
                    (j + 1, d["fc"], np.zeros_like(kv)),
                    (j + 2, d["sc"], np.ones_like(kv)),
                    (j + 3, d["xc"] * d["sc"], d["xc"])):
                if metric == "N":
                    dsd = dsd_dkv * dkv
                    J[rows["ctrl"][0]:rows["ctrl"][1], idx] = \
                        (-dpred * sd - (d["dc"] - pred) * dsd) / sd ** 2
                else:
                    J[rows["ctrl"][0]:rows["ctrl"][1], idx] = -dpred / sd
            w0, w1 = rows["win"]
            for idx in list(range(12)) + [j, j + 1, j + 2, j + 3]:
                dp4 = window_derivs(p, d, res, theta, Nm, Nc, k0, k1, idx, j)
                J[w0:w1, idx] = fitrev.solve_lower(d["Lh"], -dp4)
            den = max(p.tail_sigma * d["N_m0"], 1.0)
            J[rows["tail"], j] = -1.0 / den
            J[rows["tail"], j + 1] = 1.0 / den
        pri = lay[res]["prior"]
        if pri is not None:
            for k in range(12):
                J[pri[0] + k, k] = 1.0 / p.prior[k]
        y0, y1 = lay[res]["yields"]
        for i in range(len(d_list)):
            for m in range(len(d_list)):
                J[y0 + i, p.cell_index[(res, m)]] = \
                    ((1.0 if m == i else 0.0) / (L * d_list[i]["M_c"])
                     - n_m[i] / (L ** 2 * d_list[i]["M_c"])) / p.sig_delta[res]
    return J


def t3(p_syn):
    """The section-6 Jacobian against analytic derivatives, every row kind."""
    x = p_syn.x0.copy()
    lay = p_syn.row_layout["P2"]
    print("  [T3] synthetic row layout: %s" % {k: v for k, v in lay.items() if k != "nrow"})

    Ja = analytic_jacobian(p_syn, x, "N", None, "P2")
    Jn = p_syn.jacobian(x, "N", None, "P2")
    errN = np.max(np.abs(Jn - Ja) / np.maximum(np.abs(Ja), 1e-12))

    sds = p_syn.metric_sd_all(x)
    JaF = analytic_jacobian(p_syn, x, "F", sds, "P2")
    JnF = p_syn.jacobian(x, "F", sds, "P2")
    errF = np.max(np.abs(JnF - JaF) / np.maximum(np.abs(JaF), 1e-12))

    # per-row-kind maxima, for the record
    kinds = {}
    for res in p_syn.resonances:
        for i, d in enumerate(p_syn.cell[res]):
            rows = lay[res]["cells"][i]
            kinds["%s c%d ctrl N" % (res, d["cell"])] = (rows["ctrl"][0], rows["ctrl"][1])
            kinds["%s c%d ctrl F" % (res, d["cell"])] = (rows["ctrl"][0], rows["ctrl"][1])
            kinds["%s c%d win" % (res, d["cell"])] = (rows["win"][0], rows["win"][1])
            kinds["%s c%d tail" % (res, d["cell"])] = (rows["tail"], rows["tail"] + 1)
        kinds["%s prior" % res] = lay[res]["prior"]
        kinds["%s yield" % res] = lay[res]["yields"]
    detail = []
    for name, (a, b) in kinds.items():
        Jx = JnF if name.endswith("ctrl F") else Jn
        Ja_ = JaF if name.endswith("ctrl F") else Ja
        e = np.max(np.abs(Jx[a:b] - Ja_[a:b]) / np.maximum(np.abs(Ja_[a:b]), 1e-12))
        detail.append("%s %.1e" % (name, e))
    ok = errN < 1e-5 and errF < 1e-5
    report("T3 Jacobian vs analytic, all row kinds", bool(ok),
           "max rel diff metric N %.2e, metric F %.2e | %s"
           % (errN, errF, "; ".join(detail)))


# ------------------------------------------------------------------ T4


def t4(p, sd_len_spec=350):
    theta = p.x0[:12]
    rows_ok = (p.nrow("P2") == 572) and (p.nrow("P1") == 560)
    jstart = p.row_layout["P2"]["J"]["cells"][0]["ctrl"][0]
    j_ok = (jstart == 192)
    lt_ok = all(np.allclose(d["Lh"], np.tril(d["Lh"])) for res in p.resonances
                for d in p.cell[res])
    r2 = p.residual(p.x0, "N", None, "P2")
    r1 = p.residual(p.x0, "N", None, "P1")
    diff = float(np.dot(r2, r2) - np.dot(r1, r1))
    want = float(np.sum((theta / p.prior) ** 2))
    chi_ok = abs(diff - want) <= 1e-9 * max(1.0, abs(want))
    sd_len = sum(len(a) for a in p.metric_sd_all(p.x0)["Z"]) + \
        sum(len(a) for a in p.metric_sd_all(p.x0)["J"])
    ok = rows_ok and j_ok and lt_ok and chi_ok
    note = "" if sd_len == sd_len_spec else \
        " [NOTE: the metric-F constants concatenate to %d entries, SPEC section 8 " \
        "writes (350,)]" % sd_len
    report("T4 structure on the real input", bool(ok),
           "rows P2 %d P1 %d ; J block starts at %d ; Lh lower triangular %s ; "
           "chi2(P2)-chi2(P1) %.12e vs %.12e ; metric-F length %d%s"
           % (p.nrow("P2"), p.nrow("P1"), jstart, lt_ok, diff, want, sd_len, note))
    return sd_len


# ------------------------------------------------------------------ T5


def t5(p):
    """Yield rows are invariant under scaling one resonance's N_m by one factor."""
    worst = 0.0
    for res in p.resonances:
        x0 = p.x0.copy()
        lay = p.row_layout["P2"]
        y0, y1 = lay[res]["yields"]
        r_a = p.residual(x0, "N", None, "P2")[y0:y1]
        x1 = x0.copy()
        for i in range(p.ncell[res]):
            x1[p.cell_index[(res, i)]] *= 3.7
        r_b = p.residual(x1, "N", None, "P2")[y0:y1]
        worst = max(worst, float(np.max(np.abs(r_a - r_b) / np.maximum(np.abs(r_a), 1e-12))))
    report("T5 yield rows invariant under a common N_m scaling", worst < 1e-10,
           "max rel diff %.2e" % worst)


# ------------------------------------------------------------------ main

def main():
    real = os.path.join(HERE, "payload")
    p = fitrev.Problem(real)
    syn = os.path.join(HERE, "ka_payload")
    if not os.path.isdir(syn):
        os.makedirs(syn)
    make_synthetic_payload(syn)
    p_syn = fitrev.Problem(syn)

    print("FITREV1 known-answer tests (SPEC section 9)")
    print("synthetic problem: %s" % syn)
    t1(p_syn)
    t2()
    t3(p_syn)
    t4(p)
    t5(p)
    npass = sum(1 for _, ok in PASS if ok)
    print("KNOWN_ANSWERS: %d/%d" % (npass, len(PASS)))
    return npass, len(PASS)


if __name__ == "__main__":
    main()
