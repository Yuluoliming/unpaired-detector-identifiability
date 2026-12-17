"""FITREV1 -- second implementation of the joint twelve-parameter fit.

Written from payload/SPEC.md alone.  Pure numpy, float64, CPU, no random numbers.
"""

import json
import os

import numpy as np

# ---------------------------------------------------------------- linear algebra


def solve_lower(Lh, b):
    """Solution y of the lower-triangular system Lh y = b (forward substitution)."""
    n = b.shape[0]
    y = np.zeros(n, dtype=float)
    for i in range(n):
        acc = b[i]
        for j in range(i):
            acc -= Lh[i, j] * y[j]
        y[i] = acc / Lh[i, i]
    return y


def scaled_inverse(A):
    """SPEC section 7."""
    s = np.sqrt(np.diag(A))
    Bm = A / np.outer(s, s)
    return np.linalg.pinv(Bm, rcond=1e-12) / np.outer(s, s)


# ---------------------------------------------------------------- the problem


class Problem(object):
    """Everything SPEC sections 1-7 need, driven by the payload arrays."""

    def __init__(self, payload_dir):
        z = np.load(os.path.join(payload_dir, "fit_inputs.npz"))
        with open(os.path.join(payload_dir, "start.json")) as fh:
            info = json.load(fh)

        self.info = info
        self.resonances = list(info["resonances"])
        self.cells = {r: list(info["cells"][r]) for r in self.resonances}
        self.m_res = info["m_res"]
        self.sig_delta = info["sig_delta"]
        self.tail_sigma = float(info["tail_sigma"])
        self.names = list(info["names"])

        self.prior = np.asarray(z["prior"], dtype=float)
        self.x0 = np.asarray(z["x0"], dtype=float)
        self.x_test = np.asarray(z["x_test"], dtype=float)

        self.cell = {}
        for res in self.resonances:
            cells = []
            for c in self.cells[res]:
                pre = "%s_%d_" % (res, c)
                d = dict(
                    cell=c,
                    res=res,
                    xc=np.asarray(z[pre + "xc"], dtype=float),
                    dc=np.asarray(z[pre + "dc"], dtype=float),
                    fc=np.asarray(z[pre + "fc"], dtype=float),
                    sc=np.asarray(z[pre + "sc"], dtype=float),
                    xw=np.asarray(z[pre + "xw"], dtype=float),
                    sw=np.asarray(z[pre + "sw"], dtype=float),
                    mu_b=np.asarray(z[pre + "mu_b"], dtype=float),
                    v_b=np.asarray(z[pre + "v_b"], dtype=float),
                    q_b=np.asarray(z[pre + "q_b"], dtype=float),
                    data4=np.asarray(z[pre + "data4"], dtype=float),
                    base4=np.asarray(z[pre + "base4"], dtype=float),
                    der=np.asarray(z[pre + "der"], dtype=float),
                    S=float(z[pre + "S"]),
                    N_m0=float(z[pre + "N_m0"]),
                    Lh=np.asarray(z[pre + "Lh"], dtype=float),
                )
                cells.append(d)
            s_tot = sum(d["S"] for d in cells)
            for d in cells:
                d["M_c"] = d["S"] / s_tot
            self.cell[res] = cells

        # index map of the parameter vector (SPEC section 2)
        self.ncell = {r: len(self.cell[r]) for r in self.resonances}
        self.cell_index = {}
        self.block_start = {}
        off = 12
        for res in self.resonances:
            self.block_start[res] = off
            for i in range(self.ncell[res]):
                self.cell_index[(res, i)] = off + 4 * i
            off += 4 * self.ncell[res]
        self.n_par = off

        self.row_layout = self._row_layout()

    # ------------------------------------------------------------ layout

    def _row_layout(self):
        """Row offsets, for both configurations (P1 drops the J prior rows)."""
        layout = {}
        for cfg in ("P2", "P1"):
            off = 0
            lay = {}
            for res in self.resonances:
                cells = []
                for d in self.cell[res]:
                    nc = d["xc"].shape[0]
                    cells.append(
                        dict(ctrl=(off, off + nc), win=(off + nc, off + nc + 4),
                             tail=off + nc + 4)
                    )
                    off += nc + 4 + 1
                has_prior = not (cfg == "P1" and res == self.resonances[-1])
                prior = None
                if has_prior:
                    prior = (off, off + 12)
                    off += 12
                yields = (off, off + self.ncell[res])
                off += self.ncell[res]
                lay[res] = dict(cells=cells, prior=prior, yields=yields)
            lay["nrow"] = off
            layout[cfg] = lay
        return layout

    def nrow(self, cfg):
        return self.row_layout[cfg]["nrow"]

    # ------------------------------------------------------------ model

    def four(self, theta, d):
        """SPEC section 3: (fw, m_m, v_m, q_m) and its derivative (4, 12)."""
        val = d["base4"] + d["der"].T.dot(theta)
        return val, d["der"].T  # der[k, :] is d/d theta_k

    def window_pred(self, d, res, theta, N_m, N_c, k0, k1):
        """SPEC section 4: the four predicted numbers (n, mean, var, charge)."""
        four, _ = self.four(theta, d)
        fw, m_m, v_m, q_m = four
        ws = (k0 + k1 * d["xw"]) * d["sw"]
        mb = d["mu_b"] + self.m_res[res]
        B = ws.sum()
        M1 = float(np.dot(ws, mb))
        M2 = float(np.dot(ws, d["v_b"] + mb * mb))
        Q = float(np.dot(ws, d["q_b"]))
        N_w = fw * N_m
        n = N_w + B
        bm = M1 / B
        vsum = M2 - M1 * M1 / B
        mean = (N_w * m_m + M1) / n
        var = (N_w * (v_m + (m_m - mean) ** 2) + vsum + B * (bm - mean) ** 2) / (n - 1.0)
        charge = (N_w * q_m + Q) / n
        return np.array([n, mean, var, charge], dtype=float)

    def metric_sd(self, d, N_c, k0, k1):
        """SPEC section 5, metric F: the frozen control denominators at a point."""
        kv = k0 + k1 * d["xc"]
        mu = np.maximum(d["fc"] * N_c + kv * d["sc"], 0.0)
        sd = np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * d["sc"])
        return sd

    def metric_sd_all(self, x):
        """The (350,)-style array: Z cells then J cells, each cell's bins in order."""
        out = {}
        for res in self.resonances:
            lst = []
            for i, d in enumerate(self.cell[res]):
                j = self.cell_index[(res, i)]
                lst.append(self.metric_sd(d, x[j + 1], x[j + 2], x[j + 3]))
            out[res] = lst
        return out

    # ------------------------------------------------------------ residuals

    def residual(self, x, metric="N", sds=None, cfg="P2"):
        """The joint residual vector of SPEC section 5."""
        theta = x[:12]
        lay = self.row_layout[cfg]
        out = []
        for res in self.resonances:
            d_list = self.cell[res]
            start = self.block_start[res]
            n_m = np.array([x[start + 4 * i] for i in range(self.ncell[res])])
            L = float(n_m.sum())
            for i, d in enumerate(d_list):
                j = self.cell_index[(res, i)]
                N_m, N_c, k0, k1 = x[j], x[j + 1], x[j + 2], x[j + 3]
                kv = k0 + k1 * d["xc"]
                pred = d["fc"] * N_c + kv * d["sc"]
                if metric == "N":
                    sd = np.sqrt(np.maximum(d["dc"], 1.0)
                                 + np.maximum(kv, 0.0) ** 2 * d["sc"])
                elif metric == "F":
                    sd = sds[res][i]
                else:
                    raise ValueError(metric)
                out.append((d["dc"] - pred) / sd)
                p4 = self.window_pred(d, res, theta, N_m, N_c, k0, k1)
                dd = d["data4"] - p4
                out.append(solve_lower(d["Lh"], dd))
                out.append(np.array([(N_c - N_m) / max(self.tail_sigma * d["N_m0"], 1.0)]))
            pri = lay[res]["prior"]
            if pri is not None:
                out.append(theta / self.prior)
            assert pri is None or pri[1] - pri[0] == 12
            y0 = lay[res]["yields"][0]
            assert y0 == (out_len(out))
            yrow = np.array([(n_m[i] / (L * d_list[i]["M_c"]) - 1.0)
                             / self.sig_delta[res] for i in range(self.ncell[res])])
            out.append(yrow)
        r = np.concatenate(out)
        assert r.shape[0] == self.nrow(cfg), (r.shape, self.nrow(cfg))
        return r

    def chi2(self, x, metric="N", sds=None, cfg="P2"):
        r = self.residual(x, metric, sds, cfg)
        return float(np.dot(r, r))

    # ------------------------------------------------------------ Jacobian

    def step(self, x, j):
        """SPEC section 6: the step of parameter j at the point x."""
        if j < 12:
            return 1e-3 * self.prior[j]
        kind = (j - 12) % 4
        v = abs(x[j])
        if kind in (0, 1):  # N_m, N_c
            return 1e-4 * max(v, 1.0)
        if kind == 2:  # k0
            return 1e-4 * max(v, 1e-3)
        return 1e-4 * max(v, 1e-4)  # k1

    def jacobian(self, x, metric="N", sds=None, cfg="P2", r0=None):
        """SPEC section 6: central differences, one parameter at a time."""
        if r0 is None:
            r0 = self.residual(x, metric, sds, cfg)
        nrow = r0.shape[0]
        J = np.empty((nrow, self.n_par), dtype=float)
        for j in range(self.n_par):
            h = self.step(x, j)
            xp = x.copy()
            xp[j] += h
            xm = x.copy()
            xm[j] -= h
            rp = self.residual(xp, metric, sds, cfg)
            rm = self.residual(xm, metric, sds, cfg)
            J[:, j] = (rp - rm) / (2.0 * h)
        return J

    # ------------------------------------------------------------ the fit

    def gn(self, x, tol, metric, sds=None, cfg="P2", max_iter=40, trace=None):
        """One Gauss-Newton run of SPEC section 7."""
        x = x.copy()
        moves = []
        iters = 0
        for it in range(max_iter):
            r0 = self.residual(x, metric, sds, cfg)
            J = self.jacobian(x, metric, sds, cfg, r0=r0)
            d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
            A = J.T.dot(J)
            cov = scaled_inverse(A)
            x = x + d
            move = float(np.max(np.abs(d) / np.sqrt(np.diag(cov))))
            moves.append(move)
            iters = it + 1
            if trace is not None:
                trace.append(dict(iteration=iters, move=move,
                                  chi2=float(np.dot(r0, r0))))
            if move < tol:
                break
        return x, iters, moves

    def two_pass(self, x_start, tol, cfg, trace=None):
        """The two-pass fit of SPEC section 7."""
        t = [] if trace is None else trace
        x1, it1, mv1 = self.gn(x_start, tol, "N", None, cfg, trace=t)
        chi2_1 = self.chi2(x1, "N", None, cfg)
        sds = self.metric_sd_all(x1)
        x2, it2, mv2 = self.gn(x1, tol, "F", sds, cfg, trace=t)
        chi2_2 = self.chi2(x2, "F", sds, cfg)
        r2 = self.residual(x2, "F", sds, cfg)
        J2 = self.jacobian(x2, "F", sds, cfg)
        cov2 = scaled_inverse(J2.T.dot(J2))
        sigma = np.sqrt(np.diag(cov2))
        return dict(x1=x1, x2=x2, chi2=np.array([chi2_1, chi2_2]),
                    iters=np.array([it1, it2], dtype=float), sds=sds, r2=r2,
                    sigma=sigma, cov2=cov2, moves=(mv1, mv2))


def out_len(parts):
    n = 0
    for p in parts:
        n += np.asarray(p).size
    return n
