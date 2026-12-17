# -*- coding: utf-8 -*-
"""Charge statistic of the Z in two pT classes (probe; pure numpy; 2026-12-09).

Definitions (fixed by the project lead):
  pair      opposite-sign pair; Z window 81 <= m < 101 GeV; cells of gt_common.cell_of; rule G applied by the caller.
  u         1/pT(mu+) - 1/pT(mu-), reconstructed pT, GeV^-1.   Q of a set of pairs = mean(u).
  class     'high' = softer muon's reconstructed pT >= P, 'low' = below P.
  A = Q(high), B = Q(low), C = mean mass(mu+ harder) - mean mass(mu- harder), in the window.
  fold      d_hat = (S_observed - S_model(d=0)) / (dS/dd); dS/dd by a central difference of the model.
  injection r = pT_gen/pT_reco - 1 ;  r' = r + q * (pT_gen/45)^p * d ;  pT_reco' = pT_gen / (1 + r').
Sums are weighted: (sum w, sum w x, sum w x^2) per (cell, group, block).
"""
import numpy as np
from statistics import NormalDist

PT_REF = 45.0
WINDOW = (81.0, 101.0)


def z_line(confidence=0.997, ncomp=3):
    """Two-sided z for `ncomp` comparisons judged together at `confidence`: p = 1 - confidence**(1/ncomp)."""
    p = 1.0 - confidence ** (1.0 / ncomp)
    return NormalDist().inv_cdf(1.0 - 0.5 * p), p


def inject(gpt, gq, pt_reco, d, p=1.0):
    """pT_reco' for per-muon offset d (array or scalar), pT law (pT_gen/45)^p, generated charge gq."""
    r = gpt / pt_reco - 1.0
    r2 = r + gq * (gpt / PT_REF) ** p * d
    return gpt / (1.0 + r2)


def pair_class(pt_p, pt_n, P):
    """True = 'high' class: the softer muon's pT >= P."""
    return np.minimum(pt_p, pt_n) >= P


def _bin_sums(idx, nidx, nblock, block, w, x):
    """sum w, sum w x, sum w x^2 for idx in [0,nidx) (idx<0 ignored) and block; shape (nidx, nblock, 3)."""
    ok = idx >= 0
    j = idx[ok] * nblock + (block[ok] if block is not None else 0)
    ww, xx = w[ok], x[ok]
    n = nidx * nblock
    out = np.stack([np.bincount(j, weights=ww, minlength=n), np.bincount(j, weights=ww * xx, minlength=n),
                    np.bincount(j, weights=ww * xx * xx, minlength=n)], axis=-1)
    return out.reshape(nidx, nblock, 3)


def charge_sums(u, cellidx, high, w, ncell, nblock=1, block=None):
    """Per (cell, class) sums of u; returns (ncell, 2, nblock, 3); class index 0 = high, 1 = low. cellidx<0: skipped."""
    idx = np.where(cellidx >= 0, cellidx * 2 + np.where(high, 0, 1), -1)
    return _bin_sums(idx, ncell * 2, nblock, block, w, u).reshape(ncell, 2, nblock, 3)


def mass_sums(m, cellidx, plus_harder, w, ncell, nblock=1, block=None):
    """Per (cell, group) sums of the mass; group 0 = mu+ harder, 1 = mu- harder; shape (ncell, 2, nblock, 3)."""
    idx = np.where(cellidx >= 0, cellidx * 2 + np.where(plus_harder, 0, 1), -1)
    return _bin_sums(idx, ncell * 2, nblock, block, w, m).reshape(ncell, 2, nblock, 3)


def mean_var(s):
    """From sums (..., 3): weighted mean and per-pair weighted variance, and sum of weights."""
    n = s[..., 0]
    mu = s[..., 1] / np.maximum(n, 1e-300)
    var = s[..., 2] / np.maximum(n, 1e-300) - mu * mu
    return mu, np.maximum(var, 0.0), n


def readings(cs, ms):
    """A, B, C per cell from block-summed sums cs (ncell,2,3), ms (ncell,2,3).  Returns (ncell,3) [A, B, C]."""
    mu, _, _ = mean_var(cs)
    mm, _, _ = mean_var(ms)
    return np.stack([mu[:, 0], mu[:, 1], mm[:, 0] - mm[:, 1]], axis=1)


def fold(S_obs, S_mod, resp):
    """d_hat = (S_obs - S_mod) / resp, elementwise."""
    return (S_obs - S_mod) / resp


def combine(d, var, mask=None):
    """Inverse-variance combination over cells (last axis = cells); returns (d_comb, var_comb, weights)."""
    d, var = np.asarray(d, float), np.asarray(var, float)
    w = 1.0 / var
    if mask is not None:
        w = np.where(mask, w, 0.0)
    sw = w.sum(axis=-1)
    return (w * d).sum(axis=-1) / sw, 1.0 / sw, w / sw[..., None]


def combine_cov(wA, wB, cov):
    """Covariance of two combined readings: sum_c wA_c wB_c cov_c  (weights normalised to sum 1; cells independent)."""
    return float((np.asarray(wA) * np.asarray(wB) * np.asarray(cov)).sum())


def lines(var_A, var_B, var_C, cov_AC, cov_BC, z, cov_AB=0.0):
    """line(X,Y) = z sqrt(var_X + var_Y - 2 cov_XY) in the units of the readings (d)."""
    f = lambda a, b, c: float(z * np.sqrt(max(a + b - 2 * c, 0.0)))
    return {"AB": f(var_A, var_B, cov_AB), "AC": f(var_A, var_C, cov_AC), "BC": f(var_B, var_C, cov_BC)}


def verdict(A, B, C, cov, z):
    """Row (1-4) of the reading table.  A, B, C: folded readings (in d); cov: 3x3 covariance (A,B,C) at data size.
    consistent = |difference| <= line.  A~B: |A-B| <= z sqrt(vA+vB-2cAB); A~C likewise.
    1 A~B, A~C : report d from A and C combined (inverse covariance weights);
    2 A!~B, A~C: report d from A and C, B-A as a measured effect;
    3 A~B, A!~C and 4 A!~B, A!~C: no d; 'the model is not sufficient'; the numbers listed."""
    cov = np.asarray(cov, float)
    lAB = z * np.sqrt(cov[0, 0] + cov[1, 1] - 2 * cov[0, 1])
    lAC = z * np.sqrt(cov[0, 0] + cov[2, 2] - 2 * cov[0, 2])
    ab, ac = abs(A - B) <= lAB, abs(A - C) <= lAC
    row = 1 if (ab and ac) else 2 if (not ab and ac) else 3 if (ab and not ac) else 4
    out = {"row": row, "A_minus_B": A - B, "line_AB": float(lAB), "A_minus_C": A - C, "line_AC": float(lAC)}
    if row in (1, 2):
        S = cov[np.ix_([0, 2], [0, 2])]
        wv = np.linalg.solve(S, np.ones(2))
        wv /= wv.sum()
        out["d_AC"] = float(wv @ np.array([A, C]))
        out["err_d_AC"] = float(np.sqrt(wv @ S @ wv))
        out["reported"] = "d from A and C combined" + ("; B-A reported as a measured effect" if row == 2 else "")
        if row == 2:
            out["B_minus_A"] = B - A
    else:
        out["d_AC"] = None
        out["reported"] = "the model is not sufficient; numbers: A=%.3e B=%.3e C=%.3e" % (A, B, C)
    return out


if __name__ == "__main__":
    rng = np.random.default_rng(1)
    # injection: u shifts by 2d/45 exactly
    gpt = rng.uniform(10, 60, 1000); r = rng.normal(0, 0.02, 1000)
    ptr = gpt / (1 + r)
    u0 = 1 / inject(gpt, 1, ptr, 0.0) - 1 / inject(gpt, -1, ptr, 0.0)
    u1 = 1 / inject(gpt, 1, ptr, 1e-3) - 1 / inject(gpt, -1, ptr, 1e-3)
    assert np.allclose((u1 - u0) / (2e-3 / 45), 1.0, rtol=1e-9)
    # sums
    x = rng.normal(0.01, 0.002, 5000); cell = rng.integers(0, 3, 5000); hi = rng.random(5000) < 0.5
    cs = charge_sums(x, cell, hi, np.ones(5000), 3)[:, :, 0, :]
    for c in range(3):
        assert abs(cs[c, 0, 0] - ((cell == c) & hi).sum()) < 1e-9
        assert abs(cs[c, 1, 1] - x[(cell == c) & ~hi].sum()) < 1e-9
    # blocks add up
    blk = rng.integers(0, 4, 5000)
    cb = charge_sums(x, cell, hi, np.ones(5000), 3, 4, blk)
    assert np.allclose(cb.sum(axis=2), cs)
    # z
    z, p = z_line(); assert abs(z - 3.2905) < 2e-3 or abs(z - 3.29) < 0.01, z
    # combine
    dc, vc, w = combine(np.array([1., 1., 1.]), np.array([1., 2., 4.])); assert abs(dc - 1) < 1e-12 and abs(vc - 1 / 1.75) < 1e-12
    # verdict
    cov = np.diag([1., 1., 1.]) * 1e-8
    assert verdict(1e-3, 1e-3, 1e-3, cov, z)["row"] == 1
    assert verdict(1e-3, 2e-3, 1e-3, cov, z)["row"] == 2
    assert verdict(1e-3, 1e-3, 2e-3, cov, z)["row"] == 3
    assert verdict(1e-3, 2e-3, 2e-3, cov, z)["row"] == 4
    print("charge_classes self-test passed; z=%.4f (p=%.5f)" % (z, p))
