# -*- coding: utf-8 -*-
"""The data-stage fit library, first working version.

One likelihood for one resonance.  Per cell it holds
  (1) the control-band rows of the background layer, weight 1/d_i (Poisson);
  (2) the window's four numbers (count, mean, n-1 variance, mean charge) as one 4x4 block whitened with
      bg_like.window_cov (the template's count noise is common to them, K8e);
  (3) the tail prior (N_c - N_m)/max(20% N_m0, 1).
The twelve physics parameters enter through a model backend that returns, per cell, the model's window count and
its three moments at theta, given the cell's two template coefficients (k0, k1).

Two parameterizations of the model yields:
  free_yield:  N_mw,c is a free parameter (K8e/K9's layout; the regression case and the controls);
  else:        N_mw,c = L_r * M_c(theta) * (1 + delta_c),  sum_c M_c = 1, delta_c Gaussian with width
               sigma_delta and profiled, L_r the free luminosity (design of 2026-11-29: L is the data/model
               yield ratio, not an absolute luminosity).

Parameter vector:
    [0:n_phys]      the physics parameters, names in spec["pars"]
    [n_phys]        L_r                       (if not free_yield)
    then delta_c, one per cell                (if not free_yield and use_delta)
    then per cell: N_mw, N_c, k0, k1          (free_yield)
              or:  N_c, k0, k1                (otherwise)
The whitening is frozen inside one Gauss-Newton iteration and the errors come from the Hessian at the minimum
with the whitening held fixed (K9); bg_joint.py records why.
"""
import numpy as np

import bg_like as L

TAIL_SIGMA = 0.20
_MRES = {"Z": 91.1876, "J": 3.0969}


def safe_chol(C):
    """Cholesky with a jitter that cannot swamp a small diagonal entry by a large one (K8e)."""
    C = np.array(C, dtype=float)
    d = np.diag(C).copy()
    jitter = np.where(d > 0.0, d, 1.0) * 1e-12
    for _ in range(6):
        try:
            return np.linalg.cholesky(C + np.diag(jitter))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    raise np.linalg.LinAlgError("the covariance is not positive definite")


class MixtureBackend:
    """K8's toy family: a Gaussian signal on the layer's background, so the four numbers are bg_like.predict().

    stats(theta, nw, kk) returns per cell dict(n, mean, var, charge) (the mixture) plus the model's own
    m_m, v_m, q_m, which is what window_cov needs -- the mixture's moments are not the model's.
    """

    def __init__(self, res, recs, m_res, v_res, q_res, q2_m):
        self.res, self.recs = res, recs
        self.m_res, self.v_res, self.q_res, self.q2_m = m_res, v_res, q_res, q2_m

    def window_fraction(self, theta):
        return np.array([float(r["fw"].sum()) for r in self.recs])

    def stats(self, theta, nw, kk):
        a, s = theta["a"], theta["s"]
        m_m, v_m = self.m_res + a, self.v_res * s ** 2
        out = []
        for k, rec in enumerate(self.recs):
            k0, k1 = kk[k]
            p = L.predict(rec, float(nw[k]), m_m, v_m, self.q_res, k0, k1, m_res=self.m_res)
            p.update(m_m=m_m, v_m=v_m, q_m=self.q_res)
            out.append(p)
        return out


class CallableBackend:
    """A backend from fn(theta, nw, kk) -> list of dict(n, mean, var, charge, m_m, v_m, q_m) and fixed fractions."""

    def __init__(self, fn, frac):
        self.fn, self.frac = fn, np.asarray(frac, dtype=float)

    def window_fraction(self, theta):
        return self.frac

    def stats(self, theta, nw, kk):
        return self.fn(theta, nw, kk)


class Fit:
    def __init__(self, res, recs, data, backend, spec):
        self.res, self.recs, self.data, self.backend, self.spec = res, recs, data, backend, spec
        self.m_res = spec.get("m_res", _MRES[res])
        self.q2_m = spec.get("q2_m", 0.01)
        self.q_mean = spec.get("q_mean", 0.0)
        self.free_yield = bool(spec.get("free_yield", False))
        self.free_L = not self.free_yield
        self.use_delta = spec.get("use_delta", True) and self.free_L
        self.sigma_delta = spec.get("sigma_delta")
        self.n_phys = len(spec["pars"])
        self.n_cell = len(recs)
        self.layout = self._layout()

    def _layout(self):
        n, i = {}, 0
        n["phys"] = (i, i + self.n_phys); i += self.n_phys
        if self.free_L:
            n["L"] = (i, i + 1); i += 1
        if self.use_delta:
            n["delta"] = (i, i + self.n_cell); i += self.n_cell
        k = 4 if self.free_yield else 3
        n["cell"] = (i, i + k * self.n_cell); i += k * self.n_cell
        n["size"] = i
        return n

    def theta(self, par):
        lo, hi = self.layout["phys"]
        v = par[lo:hi]
        return {k: float(v[i]) for i, k in enumerate(self.spec["pars"])}

    def cells(self, par):
        """(N_mw, N_c, k0, k1) per cell, with N_mw from the luminosity parameterization when not free."""
        lo = self.layout["cell"][0]
        if self.free_yield:
            return [tuple(float(x) for x in par[lo + 4 * k: lo + 4 * k + 4]) for k in range(self.n_cell)]
        theta = self.theta(par)
        M = np.asarray(self.backend.window_fraction(theta), dtype=float)
        M = M / M.sum()
        Lr = float(par[self.layout["L"][0]])
        dlt = par[self.layout["delta"][0]:self.layout["delta"][1]] if self.use_delta else np.zeros(self.n_cell)
        nw = Lr * M * (1.0 + dlt)
        return [(float(nw[k]),) + tuple(float(x) for x in par[lo + 3 * k: lo + 3 * k + 3])
                for k in range(self.n_cell)]

    def whiteners(self, par):
        theta = self.theta(par)
        cl = self.cells(par)
        nw = np.array([c[0] for c in cl])
        kk = [(c[2], c[3]) for c in cl]
        st = self.backend.stats(theta, nw, kk)
        out = []
        for k, rec in enumerate(self.recs):
            p = st[k]
            out.append(safe_chol(L.window_cov(rec, float(nw[k]), p["m_m"], p["v_m"], p.get("q_m", self.q_mean),
                                              kk[k][0], kk[k][1], m_res=self.m_res, q2_m=self.q2_m)))
        return out

    def residuals(self, par, Cfix=None, drop_count=False):
        theta = self.theta(par)
        cl = self.cells(par)
        nw = np.array([c[0] for c in cl])
        kk = [(c[2], c[3]) for c in cl]
        st = self.backend.stats(theta, nw, kk)
        r = []
        for k, rec in enumerate(self.recs):
            dat = self.data[k]
            N_mw, N_c, k0, k1 = cl[k]
            p = st[k]
            kv_c = k0 + k1 * rec["xc"]
            sd_c = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
            r.extend((dat["dc"] - (rec["fc"] * N_c + kv_c * rec["sc"])) / sd_c)
            pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
            sig = max(TAIL_SIGMA * self.spec["N_m0"][k], 1.0)
            Lh = Cfix[k] if Cfix is not None else safe_chol(
                L.window_cov(rec, float(N_mw), p["m_m"], p["v_m"], p.get("q_m", self.q_mean), k0, k1,
                             m_res=self.m_res, q2_m=self.q2_m))
            if drop_count:
                d = np.array([dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"], dat["mom"][2] - p["charge"]])
                r.extend(np.linalg.solve(Lh[1:, 1:], d))
            else:
                d = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"],
                              dat["mom"][1] - p["var"], dat["mom"][2] - p["charge"]])
                r.extend(np.linalg.solve(Lh, d))
            # the prior compares the tail with the model's yield over the whole range, while the parameter
            # (or the luminosity prediction) counts the window: divide by the window fraction
            tail_split = N_mw / float(rec["fw"].sum())
            r.append((N_c - tail_split) / sig)
        if self.use_delta and self.sigma_delta:
            r.extend(par[self.layout["delta"][0]:self.layout["delta"][1]] / self.sigma_delta)
        eps = self.spec.get("eps_prior")
        if eps:
            i0 = self.layout["phys"][0]
            for i, nm in enumerate(self.spec["pars"]):
                if nm.startswith("eps"):
                    r.append(par[i0 + i] / eps)
        return np.array(r)

    def _jac(self, par, steps, Cfix, drop_count):
        r0 = self.residuals(par, Cfix, drop_count)
        J = np.zeros((r0.size, par.size))
        for j in range(par.size):
            h = steps[j]
            pp, pm = par.copy(), par.copy()
            pp[j] += h
            pm[j] -= h
            J[:, j] = (self.residuals(pp, Cfix, drop_count) - self.residuals(pm, Cfix, drop_count)) / (2.0 * h)
        return J, r0

    def fit(self, par0, steps, iters=40, tol=1e-9, drop_count=False, refreeze="never", freeze_at=None,
            step="qr"):
        """Gauss-Newton on the whitened residuals.

        refreeze="never"   the whitening is computed once, at par0, and held; the fit then minimizes one
                           well-defined chi2 and converges (the data-stage recipe; K9's rule is applied to
                           the errors at the minimum with the same frozen whitening).
        refreeze="always"  the whitening is recomputed every iteration (K8e's original scheme).  That defines
                           no single chi2: the iteration keeps drifting (recorded in diag_outer.py), so the
                           result depends on the iteration cap.  Kept for comparison only.
        """
        par = np.array(par0, dtype=float)
        n = par.size
        Cfix = self.whiteners(np.array(par0 if freeze_at is None else freeze_at, dtype=float))
        hist = []
        d = np.zeros(n)
        for _ in range(iters):
            if refreeze == "always":
                Cfix = self.whiteners(par)
            J, r0 = self._jac(par, steps, Cfix, drop_count)
            if step == "qr":
                # solve J d = -r0 by QR: the normal equations mix N_m ~ 1e6 with s ~ 1 and lose every digit
                # of the soft directions.  Z did not converge at 40 iterations that way (2026-11-29).
                d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
            else:
                A = J.T @ J
                d = np.linalg.solve(A + np.eye(n) * 1e-12 * np.trace(A) / n, -(J.T @ r0))
            par = par + d
            hist.append(float(np.max(np.abs(d))))
            if np.max(np.abs(d)) < tol:
                break
        J, r0 = self._jac(par, steps, Cfix, drop_count)
        cov = np.linalg.pinv(J.T @ J)
        return {"par": par, "chi2": float(r0 @ r0), "ndf": int(r0.size - n),
                "cov": cov, "J": J, "r": r0, "iters": len(hist), "hist": hist,
                "last_over_sigma": float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))}
