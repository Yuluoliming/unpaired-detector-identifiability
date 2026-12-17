# -*- coding: utf-8 -*-
"""Second, independent implementation of the G3 fit.

Written from the frozen text PREREG_v1_SECTIONS_2_TO_6_FROZEN_2026-11-26.md
(sections 3, 4, 6.0 to 6.4) and the kit's README only.  numpy only.
"""
import os

for _k in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_k] = "4"

import numpy as np

# ----------------------------------------------------------------------------
# constants from the frozen text
# ----------------------------------------------------------------------------
MU_MASS = 0.1056583745          # GeV, section 3, statistic 1
PT_REF = 45.0                   # GeV, section 3
ETA_SPLIT = 1.2                 # g0: |eta| < 1.2 ; g1: 1.2 <= |eta| < 2.4
ETA_MAX = 2.4
R_MIN_KERNEL = -1.5             # kernel residual <= -1.5: invalid muon
R_MIN_LAYER = -1.0              # residual after the layer <= -1: invalid muon

# anchor grid (section 3, statistic 5)
GRID_ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
GRID_PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
GRID_N_PT = 5
MUON_PT_MIN = 3.5

N_PHI = 12
PHI_EDGES = -np.pi + np.arange(N_PHI + 1) * (np.pi / 6.0)

PARAMETER_ORDER = ("a", "kappa", "c", "s", "d", "eps")   # g0 then g1

# section 4: prior widths, order a, kappa, c, s, d, eps of g0, then of g1
PRIOR_WIDTH = np.array([2e-3, 0.15, 2e-3, 2e-3, 2e-3, 3e-3,
                        2e-3, 0.15, 8e-3, 8e-3, 2e-2, 3e-3])

# section 6.1 item 4: steps of the central differences
STEP_Z = np.array([1e-4, 2e-2, 2e-4, 2e-4, 2e-4, 1e-3] * 2)
STEP_J = np.array([1e-4, 2e-2, 2e-3, 2e-3, 2e-3, 1e-3] * 2)   # c, s, d times 10 on the J/psi

RESONANCE = {
    "Z": dict(cells=(4, 8, 9, 13, 14, 19), window=(81.0, 101.0), n_class=4, steps=STEP_Z),
    "J": dict(cells=(1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18), window=(2.95, 3.25), n_class=1,
              steps=STEP_J),
}


def n_bins(res):
    spec = RESONANCE[res]
    return len(spec["cells"]) * N_PHI * spec["n_class"]


# ----------------------------------------------------------------------------
# elementary pieces
# ----------------------------------------------------------------------------
def layer_residual(theta, r, center, q, pt, eta, cosphi, sinphi):
    """Section 3: r' = center + (1 + kappa_g)(r - center)
    + q (pT / 45)(c_g cos phi + s_g sin phi + d_g) + A_g - eps_g / pT.
    All of q, pT, eta, phi are generator quantities.  |eta| >= 2.4: not corrected."""
    theta = np.asarray(theta, dtype=np.float64).reshape(2, 6)
    abseta = np.abs(eta)
    g = np.where(abseta < ETA_SPLIT, 0, 1)
    a = theta[g, 0]
    kappa = theta[g, 1]
    c = theta[g, 2]
    s = theta[g, 3]
    d = theta[g, 4]
    eps = theta[g, 5]
    rp = center + (1.0 + kappa) * (r - center) + q * (pt / PT_REF) * (c * cosphi + s * sinphi + d) \
        + a - eps / pt
    return np.where(abseta < ETA_MAX, rp, r)


def pair_mass(pt1, eta1, phi1, pt2, eta2, phi2):
    """Invariant mass of two muons from (pT, eta, phi) and the muon mass."""
    px1, py1, pz1 = pt1 * np.cos(phi1), pt1 * np.sin(phi1), pt1 * np.sinh(eta1)
    px2, py2, pz2 = pt2 * np.cos(phi2), pt2 * np.sin(phi2), pt2 * np.sinh(eta2)
    e1 = np.sqrt(px1 * px1 + py1 * py1 + pz1 * pz1 + MU_MASS * MU_MASS)
    e2 = np.sqrt(px2 * px2 + py2 * py2 + pz2 * pz2 + MU_MASS * MU_MASS)
    m2 = (e1 + e2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    return np.sqrt(np.maximum(m2, 0.0))


def half_open_bin(values, edges):
    """Index of the half-open bin [lo, hi); -1 outside [edges[0], edges[-1])."""
    idx = np.searchsorted(edges, values, side="right") - 1
    return np.where((values >= edges[0]) & (values < edges[-1]), idx, -1)


def grid_cell(pt1, eta1, pt2, eta2):
    """Anchor grid of the text: each muon pT > 3.5 and |eta| < 2.4; the cell from the mean |eta|
    and the mean pT; flat index ieta * 5 + ipt; -1 when the pair is outside."""
    ok = (pt1 > MUON_PT_MIN) & (pt2 > MUON_PT_MIN) & (np.abs(eta1) < ETA_MAX) & (np.abs(eta2) < ETA_MAX)
    ieta = half_open_bin(0.5 * (np.abs(eta1) + np.abs(eta2)), GRID_ETA_EDGES)
    ipt = half_open_bin(0.5 * (pt1 + pt2), GRID_PT_EDGES)
    ok = ok & (ieta >= 0) & (ipt >= 0)
    return np.where(ok, ieta * GRID_N_PT + ipt, -1)


def phi_bin(phi):
    """12 bins [-pi + k pi/6, -pi + (k+1) pi/6); beyond the two ends: first and last bin."""
    k = np.searchsorted(PHI_EDGES, phi, side="right") - 1
    return np.clip(k, 0, N_PHI - 1)


# ----------------------------------------------------------------------------
# a sample of pair-draws
# ----------------------------------------------------------------------------
class Sample:
    """One input file.  Muon i and muon n + i form pair i."""

    def __init__(self, arrays, res):
        self.res = res
        spec = RESONANCE[res]
        n = int(arrays["n_pair_draws"])
        self.n = n
        q = np.asarray(arrays["q"]).astype(np.float64)
        if q.shape[0] != 2 * n:
            raise ValueError("q does not have 2 n entries")
        if not np.all(q[:n] * q[n:] == -1.0):
            raise ValueError("a pair without one positive and one negative muon")
        idx = np.arange(n)
        first_positive = q[:n] > 0
        ip = np.where(first_positive, idx, idx + n)      # the positive muon (generator charge)
        im = np.where(first_positive, idx + n, idx)      # the negative muon
        self._order = np.concatenate([ip, im])           # positives then negatives

        def two(key):
            return np.asarray(arrays[key], dtype=np.float64)[self._order]

        self.q = q[self._order]
        self.pt = two("pt_gen")
        self.eta = two("eta_gen")
        phi_gen = two("phi_gen")
        self.cosphi = np.cos(phi_gen)
        self.sinphi = np.sin(phi_gen)
        self.r = two("r")
        self.center = two("center")
        self.eta_reco = two("eta_reco")
        self.phi_reco = two("phi_reco")
        self.weight = np.asarray(arrays["weight"], dtype=np.float64)
        self.n_generator_pairs = int(arrays["n_generator_pairs"])
        self.draws_per_pair = int(arrays["draws_per_pair"])
        self.sum_of_pair_weights = float(arrays["sum_of_pair_weights"])

        # things that do not depend on theta
        self._kernel_invalid = (self.r[:n] <= R_MIN_KERNEL) | (self.r[n:] <= R_MIN_KERNEL)
        self._phibin = phi_bin(self.phi_reco[:n])        # reconstructed phi of the positive muon
        if spec["n_class"] == 4:
            gp = (np.abs(self.eta_reco[:n]) >= ETA_SPLIT).astype(np.int64)
            gm = (np.abs(self.eta_reco[n:]) >= ETA_SPLIT).astype(np.int64)
            self._cls = 2 * gp + gm                       # groups by reconstructed |eta|
        else:
            self._cls = np.zeros(n, dtype=np.int64)
        self._reco_out = (np.abs(self.eta_reco[:n]) >= ETA_MAX) | (np.abs(self.eta_reco[n:]) >= ETA_MAX)
        lut = -np.ones(20, dtype=np.int64)
        for pos, cell in enumerate(spec["cells"]):
            lut[cell] = pos
        self._lut = lut
        self._n_class = spec["n_class"]
        self._window = spec["window"]
        self.n_bins = n_bins(res)

    def entries(self, theta):
        """Entries (pairs inside the mass window that land in a bin of this resonance) at theta.
        Returns bin index, mass, 1/pT(+) - 1/pT(-), weight."""
        n = self.n
        rp = layer_residual(theta, self.r, self.center, self.q, self.pt, self.eta, self.cosphi, self.sinphi)
        layer_invalid = (rp[:n] <= R_MIN_LAYER) | (rp[n:] <= R_MIN_LAYER)
        good = ~(self._kernel_invalid | layer_invalid | self._reco_out)
        with np.errstate(divide="ignore", invalid="ignore"):
            ptc = self.pt / (1.0 + rp)                   # reconstructed pT = generator pT / (1 + residual)
        ptp, ptm = ptc[:n], ptc[n:]
        cell = grid_cell(np.where(good, ptp, 0.0), self.eta_reco[:n], np.where(good, ptm, 0.0), self.eta_reco[n:])
        pos = np.where(cell >= 0, self._lut[np.maximum(cell, 0)], -1)
        good &= pos >= 0
        sel = np.nonzero(good)[0]
        ptp, ptm = ptp[sel], ptm[sel]
        mass = pair_mass(ptp, self.eta_reco[:n][sel], self.phi_reco[:n][sel],
                         ptm, self.eta_reco[n:][sel], self.phi_reco[n:][sel])
        lo, hi = self._window
        inw = (mass >= lo) & (mass < hi)                 # lower end included, upper end excluded
        sel = sel[inw]
        b = (pos[sel] * N_PHI + self._phibin[sel]) * self._n_class + self._cls[sel]
        x = 1.0 / ptp[inw] - 1.0 / ptm[inw]
        return b, mass[inw], x, self.weight[sel]


def bin_moments(b, mass, x, w, nb, full=False):
    """Per-bin statistics.  All moments weighted; n in n / (n - 1) is the number of entries."""
    n = np.bincount(b, minlength=nb).astype(np.float64)
    sw = np.bincount(b, weights=w, minlength=nb)
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.bincount(b, weights=w * mass, minlength=nb) / sw
        dm = mass - mean[b]
        mu2 = np.bincount(b, weights=w * dm * dm, minlength=nb) / sw
        bessel = np.where(n >= 2, n / np.where(n >= 2, n - 1.0, 1.0), np.nan)
        var = mu2 * bessel
        qstat = np.bincount(b, weights=w * x, minlength=nb) / sw
        out = dict(n=n, sw=sw, mean=mean, var=var, Q=qstat)
        if full:
            dx = x - qstat[b]
            out["mu2"] = mu2
            out["mu3"] = np.bincount(b, weights=w * dm ** 3, minlength=nb) / sw
            out["mu4"] = np.bincount(b, weights=w * dm ** 4, minlength=nb) / sw
            out["mxx"] = np.bincount(b, weights=w * dx * dx, minlength=nb) / sw
            out["cmx"] = np.bincount(b, weights=w * dm * dx, minlength=nb) / sw
            out["c2x"] = np.bincount(b, weights=w * (dm * dm - mu2[b]) * dx, minlength=nb) / sw
            out["bessel"] = bessel
    return out


def per_entry_covariance(mom, reading="named_variance"):
    """3 x 3 covariance of one entry for (mean, variance, Q), per bin (section 6.1 item 3).

    reading:
      'named_variance' (the one used): whatever the text calls a variance ("质量的方差", "方差的平方",
          "电荷量的方差") carries the divisor n - 1; central moments and covariances are plain.
      'mass_only': n - 1 only in the variance of the mass; the variance of the charge quantity plain.
      'plain': every moment plain (divisor = sum of weights).
    """
    if reading == "named_variance":
        vm = mom["mu2"] * mom["bessel"]
        vx = mom["mxx"] * mom["bessel"]
    elif reading == "mass_only":
        vm = mom["mu2"] * mom["bessel"]
        vx = mom["mxx"]
    elif reading == "plain":
        vm = mom["mu2"]
        vx = mom["mxx"]
    else:
        raise ValueError(reading)
    nb = vm.shape[0]
    cov = np.empty((nb, 3, 3))
    cov[:, 0, 0] = vm
    cov[:, 1, 1] = mom["mu4"] - vm * vm
    cov[:, 2, 2] = vx
    cov[:, 0, 1] = cov[:, 1, 0] = mom["mu3"]
    cov[:, 0, 2] = cov[:, 2, 0] = mom["cmx"]
    cov[:, 1, 2] = cov[:, 2, 1] = mom["c2x"]
    return cov


def stat_vector(mom, used):
    """Used bins in increasing bin index; per bin: mean mass, variance, Q."""
    return np.stack([mom["mean"][used], mom["var"][used], mom["Q"][used]], axis=1).reshape(-1)


def sample_statistics(sample, theta, used):
    b, mass, x, w = sample.entries(theta)
    return stat_vector(bin_moments(b, mass, x, w, sample.n_bins), used)


# ----------------------------------------------------------------------------
# linear algebra of sections 6.1, 6.3, 6.4 (generic: takes callables, so that toys can use it)
# ----------------------------------------------------------------------------
def central_difference(stat_func, steps, theta0=None):
    """J[:, p] = (S(theta0 + h_p e_p) - S(theta0 - h_p e_p)) / (2 h_p), one parameter at a time."""
    npar = len(steps)
    theta0 = np.zeros(npar) if theta0 is None else np.asarray(theta0, dtype=np.float64)
    cols = []
    for p in range(npar):
        e = np.zeros(npar)
        e[p] = steps[p]
        sp = stat_func(theta0 + e)
        sm = stat_func(theta0 - e)
        if not (np.all(np.isfinite(sp)) and np.all(np.isfinite(sm))):
            raise FloatingPointError("a statistic is not finite at a shifted point (parameter %d)" % p)
        cols.append((sp - sm) / (2.0 * steps[p]))
    return np.stack(cols, axis=1)


def block_diagonal(blocks):
    """Dense matrix and its inverse from 3 x 3 blocks."""
    nb = blocks.shape[0]
    c = np.zeros((3 * nb, 3 * nb))
    ci = np.zeros((3 * nb, 3 * nb))
    for i in range(nb):
        sl = slice(3 * i, 3 * i + 3)
        c[sl, sl] = blocks[i]
        ci[sl, sl] = np.linalg.inv(blocks[i])
    return c, ci


def information(J, J2, Cinv, Pinv):
    """F = J' C^-1 J ; A = 1/2 (J' C^-1 J2 + J2' C^-1 J) + P^-1 ; V_stat = A^-1 F A^-1."""
    F = J.T @ Cinv @ J
    F = 0.5 * (F + F.T)
    X = J.T @ Cinv @ J2
    A = 0.5 * (X + X.T) + Pinv
    try:
        np.linalg.cholesky(A)
    except np.linalg.LinAlgError:
        raise RuntimeError("A is not positive definite: stop")
    Ainv = np.linalg.inv(A)
    V_stat = Ainv @ F @ Ainv
    return F, A, Ainv, V_stat


def model_covariance(S_models, J, Cinv, Ainv):
    """V_m: sample covariance (divisor: models - 1) of delta-theta = A^-1 J' C^-1 (S_r(0) - mean)."""
    d = S_models - S_models.mean(axis=0)
    dtheta = d @ (Cinv @ J @ Ainv)          # row r: (A^-1 J' C^-1 d_r)'   (A^-1 symmetric)
    return dtheta.T @ dtheta / (S_models.shape[0] - 1)


def fit(S_obs, stat_func, J, C, Cinv, Pinv, sigma_tot, tol, max_fits, theta0=None):
    """Sections 6.3 items 2, 3, 5.

    theta_1 = G J' C^-1 (S_obs - S(0)),  G = (J' C^-1 J + P^-1)^-1
    theta_{k+1} = theta_k + G [J' C^-1 (S_obs - S(theta_k)) - P^-1 theta_k]
    Stop when every move is smaller than tol x sigma_tot; at most max_fits fits, the first included.
    chi2 with S(theta_hat) = last computed S + J x last move.
    Statistics of S_obs that are not finite are removed (section 6.1 item 5): the rows of J and the
    rows and columns of C go, and the remaining C is inverted."""
    keep = np.isfinite(S_obs)
    n_removed = int((~keep).sum())
    Jk = J[keep]
    if n_removed:
        Cinv = np.linalg.inv(C[np.ix_(keep, keep)])
    JtCi = Jk.T @ Cinv
    G = np.linalg.inv(JtCi @ Jk + Pinv)
    # theta0 is zero in everything the answers use; another start only in the side study of the recomputation
    theta = np.zeros(J.shape[1]) if theta0 is None else np.array(theta0, dtype=np.float64)
    thetas, moves = [], []
    converged = False
    for k in range(1, max_fits + 1):
        S_k = stat_func(theta)[keep]
        if not np.all(np.isfinite(S_k)):
            raise FloatingPointError("a statistic of the model is not finite at fit %d" % k)
        move = G @ (JtCi @ (S_obs[keep] - S_k) - Pinv @ theta)
        theta = theta + move
        thetas.append(theta.copy())
        moves.append(move.copy())
        if np.all(np.abs(move) < tol * sigma_tot):
            converged = True
            break
    resid = S_obs[keep] - (S_k + Jk @ move)
    chi2 = float(resid @ Cinv @ resid)
    return dict(theta=theta, n_fits=k, converged=converged, chi2=chi2, n_removed=n_removed,
                thetas=np.array(thetas), moves=np.array(moves))
