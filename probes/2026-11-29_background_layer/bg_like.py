# -*- coding: utf-8 -*-
"""The background layer inside the data-stage likelihood: the window's four predicted numbers and their
systematic covariance, plus the check of that covariance against toys of the layer's own inputs.

Mode B (the recommended one: k0, k1 and the model's tail N_c are parameters of the global fit) calls

    p = predict(rec, N_m, m_m, v_m, q_m, k0, k1)     the four numbers the data will be compared with
    W = poisson_cov(p, m4e, q2)                       the data's own counting covariance
    r = rows(rec, N_m0)                               the layer's own likelihood rows (see below)
    q = row_prediction(rec, N_m, N_c, k0, k1, N_m0)    their predictions, y = (dc, dw, 0)

and adds sum_rows (y - q)^2 / var to the global chi2, with the y of rows()' remainder: the control bins' counts,
the window's total, and zero for the prior row. Mode A (k frozen at this layer's estimate, its
covariance folded into the four numbers' systematic) calls predict + syst_cov + poisson_cov, with cov_k
the **conditional** (k0, k1) covariance from the layer, not the marginal one: the marginal covariance over
(N_m, N_c) inflates the count's error by a factor of seven for Z cell 4 (K6), which is the window's total
used twice. That is why mode A is only a cross-check and mode B the way the data fit should run.

The rows of mode B are per cell: one per control bin, y = dc_i, prediction f_c,i N_c + (k0 + k1 xc_i) sc_i,
variance the count plus the template's (already in bg_fitlayer.design); one for the window's total,
y = dw, prediction fw N_m + k0 sum(sw) + k1 sum(xw sw); one for the prior, y = 0 against
(-N_m + N_c) / sig, which is row_prediction's third return. The prior's weight is 1 in the layer's own fit
(A's prior row already carries 1/sig), so a consumer uses unit weight there too. They are the same rows the layer's own fit used (bg_fitlayer.design), so a fit that
adds them reproduces the layer's numbers exactly and loses nothing by not calling this module's fit. The control
rows carry N_c, not N_m: N_c is the model's yield where the control bins are, N_m the window's. Writing f_c N_m
there leaves N_c in the prior row alone, and N_c is then unidentified (K7: it sits at the starting value while
k0 and k1 move by 9% and 0.11).

rec is the arrays of bg_fitlayer_arrays.npz for that cell; cov_k is cov_k_cond (2 x 2); m4e the mixture's
fourth central moment and q2 the charge's second moment if known.

**N_m here is the window's signal count** (the fit's N_m times sum(fw)); the rows' window total uses the
full-range yield, and mixing the two frames moves the four numbers by the window's model share, which is
0.85 to 0.98. K8's first run did exactly that.

Mode B's four numbers are whitened *together with the window's total* (`window_cov`): the template's count
noise moves the total and the moments in the same direction, and whitening them separately discards that
correlation -- in Z it made the resolution scale's quoted error 1.9 times the toys' scatter (K8). Only mode A,
which has no count row of its own in the same block, adds `cov_moments` to the three moments.
Why the systematic covariance is assembled this way (corrected 2026-11-29, K8): the background's four
aggregates are

    B = sum_i w_i sw_i,          w_i = k0 + k1 xw_i
    M1 = sum_i w_i m_i           the background's mass sum
    M2 = sum_i w_i (v_i + m_i^2) its second raw moment
    Q  = sum_i w_i q_i

so the background's mean is M1/B and its **total** variance is (M2 - M1^2/B)/B, which includes the spread of
the per-bin means across the window, not only the within-bin variances. The first version averaged the
within-bin variances and dropped the between-bin term: for J/psi that term is about half of the window's
variance, and the residual of the variance row at the truth was 100 to 150 sigma for every J/psi cell (K8).
K6 could not see it, because its toys drew (B, M, V, Q) from the same covariance and read the same formula.
The (B, M1, M2, Q) covariance has four sources, all written down per bin:
  * k0, k1 with the 2 x 2 conditional covariance,
  * m_i with var_mu_i, v_i with var_v_i, their correlation cov_muv_i (the same-sign entries of that bin),
  * the template's count: bin i has sw_i entries, so its rate is known to +-sqrt(sw_i), and that scales by k_i,
  * q_i with the charge line's Vq (a dense nb x nb block, the line's two parameters).
The count noise is the one K8's truth-level pulls caught (2026-11-29): without it the window's mean and
variance pulled 2.2 to 2.7 times too wide in the cells with large k, because the same-sign template's
Poisson noise moves the background's centroid by more than the data's own counting does.
"""
import numpy as np


TAIL_SIGMA = 0.20


def rows(rec, N_m0):
    """The layer's likelihood rows for mode B: control bins, the window's total, the tail's prior."""
    return {"xc": rec["xc"], "dc": rec["dc"], "fc": rec["fc"], "sc": rec["sc"],
            "dw": float(rec["dw"].sum()), "fw": float(rec["fw"].sum()),
            "s0": float(rec["sw"].sum()), "s1": float((rec["xw"] * rec["sw"]).sum()),
            "N_m0": float(N_m0), "sigma_tail": TAIL_SIGMA}


def row_prediction(rec, N_m, N_c, k0, k1, N_m0, k2=0.0):
    """(control bins, window total, prior) predictions, the third divided by the prior's width."""
    ctrl = rec["fc"] * N_c + (k0 + k1 * rec["xc"] + k2 * rec["xc"] ** 2) * rec["sc"]
    win = (float(rec["fw"].sum()) * N_m + k0 * float(rec["sw"].sum())
           + k1 * float((rec["xw"] * rec["sw"]).sum()) + k2 * float((rec["xw"] ** 2 * rec["sw"]).sum()))
    sig = max(TAIL_SIGMA * float(N_m0), 1.0)
    return ctrl, win, (N_c - N_m) / sig


def _check_frame(rec, m_m, m_res):
    """The template's mu_b is in X = m - m_res. A caller that passes an absolute mean must say m_res.

    Without this check the mixture is computed between an absolute model mean and a relative background
    mean: the mean row then differs by m_res * B / n and the variance row by the square of that against
    Var(B), which inflated the variance row by six orders of magnitude in the BGREV1 comparison before
    this guard existed.
    """
    if m_res is not None:
        return float(m_res)
    mu = np.asarray(rec["mu_b"], dtype=float)
    if abs(float(m_m)) > 10.0 and np.nanmax(np.abs(mu)) < 10.0:
        raise ValueError("m_m = %.6g looks absolute but the template's mu_b is in X = m - m_res; "
                         "pass m_res (the resonance mass) or use the X frame for every mass" % float(m_m))
    return 0.0


def _background_aggregates(rec, k0, k1, m_res=0.0, k2=0.0):
    """(B, M1, M2, Q, ws): the background's weight sum, mass sum, second raw moment sum, charge sum.

    k2 is the coefficient of x^2 in the background's mass shape, B(m) = (k0 + k1 x + k2 x^2) * template with
    x = m - m_res; it is zero in every number this layer has quoted so far and exists so that a quadratic
    mass shape can be fitted as a systematic on top of the linear one.
    """
    sw, xw = rec["sw"], rec["xw"]
    w = k0 + k1 * xw + k2 * xw * xw
    ws = w * sw
    mb = rec["mu_b"] + float(m_res)
    return (float(ws.sum()), float(ws @ mb), float(ws @ (rec["v_b"] + mb * mb)),
            float(ws @ rec["q_b"]), ws)


def _four_of_agg(N_m, m_m, v_m, q_m, B, M1, M2, Q):
    """The window's (count, mean, unbiased variance, mean charge) from the background's four aggregates."""
    n = N_m + B
    if n <= 0 or B <= 0:
        return np.array([n, np.nan, np.nan, np.nan])
    bm = M1 / B
    vsum = M2 - M1 * M1 / B                     # the background's total variance sum, across bins included
    mean = (N_m * m_m + M1) / n
    var = (N_m * (v_m + (m_m - mean) ** 2) + vsum + B * (bm - mean) ** 2) / (n - 1.0)
    charge = (N_m * q_m + Q) / n
    return np.array([n, mean, var, charge])


def predict(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=None, k2=0.0):
    """The four numbers of the window: count, mean, unbiased variance, mean charge.

    m_m, v_m, q_m are the model's; m_res is the resonance mass when the masses are absolute (see
    _check_frame). N_m is the **window's** signal count. Everything this function returns is in the same
    frame as m_m.
    """
    m_res = _check_frame(rec, m_m, m_res)
    B, M1, M2, Q, _ = _background_aggregates(rec, k0, k1, m_res, k2)
    four = _four_of_agg(N_m, m_m, v_m, q_m, B, M1, M2, Q)
    return {"n": float(four[0]), "mean": float(four[1]), "var": float(four[2]),
            "charge": float(four[3]), "B": B}


def _jac_agg(N_m, m_m, v_m, q_m, B, M1, M2, Q, h=1e-6):
    """d(count, mean, var, charge) / d(B, M1, M2, Q), central differences."""
    out = np.zeros((4, 4))
    base = (B, M1, M2, Q)
    for c in range(4):
        step = h * max(abs(base[c]), 1.0)
        for sign in (1.0, -1.0):
            arg = list(base)
            arg[c] += sign * step
            out[:, c] += sign * _four_of_agg(N_m, m_m, v_m, q_m, *arg) / (2.0 * step)
    return out


def cov_bmqv(rec, k0, k1, cov_k, m_res=0.0, k2=0.0):
    """The 4 x 4 covariance of (B, M1, M2, Q) from the layer's three sources."""
    sw, xw = rec["sw"], rec["xw"]
    mb = rec["mu_b"] + float(m_res)
    v = rec["v_b"]
    qb = rec["q_b"]
    w = k0 + k1 * xw + k2 * xw * xw
    ws = w * sw
    cols = [sw, xw * sw]
    if np.asarray(cov_k).shape[0] >= 3 or k2 != 0.0:
        cols.append(xw * xw * sw)
    Jk = np.array([[c.sum() for c in cols],
                   [c @ mb for c in cols],
                   [c @ (v + mb * mb) for c in cols],
                   [c @ qb for c in cols]])
    C = Jk @ np.asarray(cov_k) @ Jk.T
    nb = xw.size
    Amu = np.zeros((4, nb))
    Amu[1] = w
    Amu[2] = 2.0 * w * mb
    Av = np.zeros((4, nb))
    Av[2] = w
    C = C + Amu @ np.diag(np.clip(rec["var_mu"], 0.0, None)) @ Amu.T
    C = C + Av @ np.diag(np.clip(rec["var_v"], 0.0, None)) @ Av.T
    cvm = np.clip(rec["cov_muv"], None, None)
    C = C + Amu @ np.diag(cvm) @ Av.T + Av @ np.diag(cvm) @ Amu.T
    C[3, 3] += float(ws @ np.asarray(rec["Vq"]) @ ws)
    # The template's **count** noise: the same-sign sample in bin i has sw_i entries, so the true rate is
    # known to +-sqrt(sw_i) and the background prediction in that bin carries k_i^2 sw_i. The window total
    # row of mode B already has this term for its own residual; the three moments need it here (K8's
    # truth-level pulls were 2.2 to 2.7 times too wide without it, in exactly the cells with large k).
    kn = w
    An = np.array([kn, kn * mb, kn * (v + mb * mb), kn * qb])
    C = C + An @ np.diag(np.clip(sw, 0.0, None)) @ An.T
    return C


def cov_moments(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=None, k2=0.0):
    """The 3 x 3 (mean, variance, charge) covariance the layer contributes when (k0, k1) are fit.

    Mode B takes the layer's k as global parameters, so the k part of cov_bmqv is *not* part of this block:
    the layer's rows put it into the likelihood (the control bins). What is left is the template's shape
    noise and its count noise, both of which no row of the layer carries. Add this block to poisson_cov's
    three moments. In mode A use syst_cov instead, which carries the k part too.
    """
    m_res = _check_frame(rec, m_m, m_res)
    B, M1, M2, Q, _ = _background_aggregates(rec, k0, k1, m_res, k2)
    G = _jac_agg(N_m, m_m, v_m, q_m, B, M1, M2, Q)
    C = cov_bmqv(rec, k0, k1, np.zeros((3, 3) if k2 != 0.0 else (2, 2)), m_res, k2)
    return (G @ C @ G.T)[1:, 1:]


def window_cov(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=None, q2_m=None, k2=0.0):
    """The 4 x 4 covariance of (count, mean, variance, charge) with the template noise kept **joint**.

    poisson_cov gives the data's counting part. The template's own count noise enters as a rank-nb block
    whose count row is sum(k^2 sw) -- the same variance the window-total row of the layer carries -- and
    whose off-diagonal rows are the same bin's mass and charge, so a template excess that raises the
    window's total also moves its mean and variance in the right proportion. Whitening the four numbers
    together with this block is the correct Gaussian treatment; adding only the three moments' block
    (cov_moments) and leaving the count row separate drops that correlation, and in Z the resolution
    scale's error came out 1.9 times the toys' scatter because of it (K8, 2026-11-29).
    """
    m_res = _check_frame(rec, m_m, m_res)
    p = predict(rec, N_m, m_m, v_m, q_m, k0, k1, m_res, k2)
    m4e, q2 = mixture_moments(rec, N_m, m_m, v_m, q_m, k0, k1, m_res, q2_m, k2)
    C = poisson_cov(p, m4e, q2)
    B, M1, M2, Q, _ = _background_aggregates(rec, k0, k1, m_res, k2)
    if B <= 0.0:
        return C
    mb = rec['mu_b'] + m_res
    v, qb = rec['v_b'], rec['q_b']
    kn = k0 + k1 * rec['xw'] + k2 * rec['xw'] ** 2
    An = np.array([kn, kn * mb, kn * (v + mb * mb), kn * qb])
    G = _jac_agg(N_m, m_m, v_m, q_m, B, M1, M2, Q)
    C = C + G @ (An @ np.diag(np.clip(rec['sw'], 0.0, None)) @ An.T) @ G.T
    return C

def syst_cov(rec, N_m, m_m, v_m, q_m, k0, k1, cov_k, m_res=None, k2=0.0):
    """The layer's systematic covariance of the four numbers, with (k0, k1) taken at N_m fixed.

    Pass cov_k = cov_k_cond (the conditional one from the layer). The marginal covariance over (N_m, N_c)
    would be the right object only if the fit then also forgot that N_m is being measured; it inflates the
    count's error by a factor of seven for Z cell 4 (measured with K6), which is the double use of the
    window's total that the NOTE's mode B avoids.
    """
    m_res = _check_frame(rec, m_m, m_res)
    B, M1, M2, Q, _ = _background_aggregates(rec, k0, k1, m_res, k2)
    G = _jac_agg(N_m, m_m, v_m, q_m, B, M1, M2, Q)
    return G @ cov_bmqv(rec, k0, k1, cov_k, m_res, k2) @ G.T


def mixture_moments(rec, N_m, m_m, v_m, q_m, k0, k1, m_res=None, q2_m=None, k2=0.0):
    """(m4, q2) of the window's mixture: the fourth central moment and the charge's second moment.

    The fit needs them for poisson_cov: without the mixture's own m4 the variance row's error is the
    Gaussian one (3 var^2) and the background's boxiness (m4 below that) is attributed to the model.
    q2_m is the model's charge second moment; without it the Gaussian value 2 q_m^2 is used.
    """
    m_res = _check_frame(rec, m_m, m_res)
    B, M1, M2, Q, ws = _background_aggregates(rec, k0, k1, m_res, k2)
    if B <= 0:
        return 3.0 * v_m ** 2, (2.0 * q_m ** 2 if q2_m is None else q2_m)
    mb = rec["mu_b"] + m_res
    v, m3i = rec["v_b"], rec["cov_muv"] * rec["s0"]
    m4i = rec["var_v"] * rec["s0"] + v * v
    bm = M1 / B
    vb = (M2 - M1 * M1 / B) / B
    dm = mb - bm
    m3b = float(ws @ (m3i + 3.0 * dm * v + dm ** 3)) / B
    m4b = float(ws @ (m4i + 4.0 * dm * m3i + 6.0 * dm ** 2 * v + dm ** 4)) / B
    n = N_m + B
    mean = (N_m * m_m + M1) / n
    ds, db = m_m - mean, bm - mean
    m4 = (N_m * (3.0 * v_m ** 2 + 6.0 * v_m * ds ** 2 + ds ** 4)
          + B * (m4b + 4.0 * db * m3b + 6.0 * db ** 2 * vb + db ** 4)) / n
    qb2 = float(ws @ (rec["sd2"] + rec["q_b"] ** 2)) / B
    q2s = 2.0 * q_m ** 2 if q2_m is None else float(q2_m)
    q2 = (N_m * (q2s + q_m ** 2) + B * qb2) / n
    return float(m4), float(q2)


def poisson_cov(p, m4e=None, q2=None):
    """The data's own counting covariance of the four numbers around the prediction.

    count: n; mean: var / n; variance: (m4 - var^2) / n with m4 the mixture's fourth central moment (2 var^2
    if unknown, i.e. the Gaussian value); charge: (q2 - charge^2) / n with q2 the second moment of the charge
    (not known from the layer, pass it in). Cross terms: mean with variance 0 for a symmetric distribution,
    mean with charge 0 unless the mean mass and the charge correlate within the cell (the layer stores the
    background's cov_muv but not its mass-charge covariance; the fit must add that term if it uses it).
    """
    n, mean, var, chg = p["n"], p["mean"], p["var"], p["charge"]
    C = np.zeros((4, 4))
    C[0, 0] = n
    C[1, 1] = var / n
    m4 = 2.0 * var ** 2 if m4e is None else m4e
    C[2, 2] = max(m4 - var ** 2, 1e-30) / n
    C[3, 3] = max((2.0 * chg ** 2 if q2 is None else q2) - chg ** 2, 1e-30) / n
    return C


def K6_syst_toy(rec, N_m, m_m, v_m, q_m, k0, k1, cov_k, T=4000, seed=20261129, m_res=None):
    """Draw the layer's inputs from their covariance and compare the four numbers' scatter with syst_cov.

    m_res follows the same rule as syst_cov: pass it when m_m is an absolute mass. K6's toys and its
    analytic side must sit in the same frame, or the ratio of the two is one in a mixture that means
    nothing: the record's 0.960 to 1.013 was produced that way before this argument existed.
    """
    m_res = _check_frame(rec, m_m, m_res)
    rng = np.random.default_rng(seed)
    C = np.asarray(cov_k)
    ev, evec = np.linalg.eigh(C)
    root = evec @ np.diag(np.sqrt(np.clip(ev, 0, None)))
    dk = rng.normal(size=(T, 2)) @ root.T
    nb = rec["xw"].size
    sw = rec["sw"]
    w = k0 + k1 * rec["xw"]
    ws = w * sw
    mb = rec["mu_b"] + m_res
    dmu = rng.normal(size=(T, nb)) * np.sqrt(np.clip(rec["var_mu"], 0, None))
    cv = np.asarray(rec["cov_muv"])
    dv = rng.normal(size=(T, nb)) * np.sqrt(np.clip(rec["var_v"], 0, None))
    dv += dmu * (cv / np.maximum(rec["var_mu"], 1e-300))          # the correlated part
    L = np.linalg.cholesky(np.asarray(rec["Vq"]) + 1e-12 * np.eye(nb))
    dq = rng.normal(size=(T, nb)) @ L.T
    kk = np.array([k0, k1])[None, :] + dk
    ww = kk[:, :1] + kk[:, 1:] * rec["xw"][None, :]
    # the template's own counts fluctuate too: that is the cov_bmqv term An diag(sw) An^T
    Sh = rng.poisson(np.clip(sw, 0, None), size=(T, nb)).astype(float)
    wws = ww * Sh
    m_t = mb[None, :] + dmu
    Bt = wws.sum(axis=1)
    M1t = (wws * m_t).sum(axis=1)
    M2t = (wws * (m_t * m_t + rec["v_b"][None, :] + dv)).sum(axis=1)
    Qt = (wws * (rec["q_b"][None, :] + dq)).sum(axis=1)
    four = np.array([_four_of_agg(N_m, m_m, v_m, q_m, Bt[t], M1t[t], M2t[t], Qt[t]) for t in range(T)])
    emp = np.cov(four.T)
    ana = syst_cov(rec, N_m, m_m, v_m, q_m, k0, k1, cov_k, m_res=m_res)
    # K6 judges the four variances. The off-diagonal entries of the empirical covariance are not a test of
    # this module: mean with variance carries the estimator's third central moment term (m3 / n), which is a
    # sampling term of the data (it belongs to poisson_cov, and the fit has it from the window's per-bin sums),
    # not a systematic of the layer's inputs. The analytic off-diagonals are reported as correlations only.
    ratio = np.where(np.abs(ana) > 1e-30, emp / ana, np.nan)
    de, da = np.sqrt(np.diag(emp)), np.sqrt(np.diag(ana))
    corr_e = emp / np.outer(de, de)
    corr_a = ana / np.outer(da, da)
    return {"n_draws": T, "ratio_diag": np.diag(ratio).tolist(), "ratio": ratio.tolist(),
            "corr_emp": corr_e.tolist(), "corr_ana": corr_a.tolist(),
            "sd_emp": de.tolist(), "sd_ana": da.tolist()}
