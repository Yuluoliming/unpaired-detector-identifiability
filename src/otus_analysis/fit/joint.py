# -*- coding: utf-8 -*-
"""otus_analysis.fit.joint -- the joint Z + J/psi fit of the twelve parameters, with its state held in one object.

Does: builds the residual vector of the joint likelihood (per cell: control bins, the window's four numbers
whitened by a frozen 4 x 4 covariance, the tail row; the twelve prior rows once or twice; the yield rows),
its central-difference Jacobian, and the procedure the stored baselines used:
    freeze   at the current point: the charge variance measured in the data's window, the model's own errors,
             the whiteners (Cholesky of the window covariance plus the model's errors plus the mean floor);
    pass 1   Gauss-Newton (or the damped solver) with Neyman control denominators;
    pass 2   the same with the control denominators frozen at the pass-one solution, times the template's
             dispersion when the configuration says so;
    cycle    freeze at the new point and repeat, to the fixed point (theta moves < tol_freeze sigma) or k times.
Every switch the probes kept in module globals is a field of the FitConfig (otus_analysis.fit.config), so any
number of fits can live in one process.  The arithmetic is the probes' own, line for line, so that a preset gives
back its stored record (kfit.residuals and whiteners; kbase.r_of, jac_of, sd_of, gn, stats; kbase1.two_pass;
kcharge.measured; modelcov.sd_of and window_cov; fitv2.freeze and fit; tp_lm.gn_lm; chi2_blocks.blocks).
Reads: the layer folder and the tables named by the configuration.  Writes: nothing.
"""
import numpy as np

from ..background import layer as BL
from ..background import like as LK
from . import core
from .model import Model, read_json

RES = ("Z", "J")
SL = {"Z": list(range(12, 32)), "J": list(range(32, 64))}
LM_MAX_IT = 300


class JointFit(object):
    """One configuration's fit.  The frozen pieces (whiteners, control denominators, charge variances, the model's
    own errors) are attributes, set by freeze() and two_pass(); nothing global is read or written."""

    def __init__(self, cfg):
        self.cfg = cfg
        self.solver_log = []              # lm() appends; fit() starts it afresh, two_pass() alone may append to it
        self.model = Model(cfg)
        recs = BL.load(cfg.layer)
        if cfg.z_control_shares:
            BL.control_shares(recs, cfg.z_control_shares, "Z")
        self.blk = {}
        for res in RES:
            rs = recs[res]
            data = BL.data_four(cfg.layer, res)
            for c, r in zip(core.CELLS[res], rs):
                data[c]["dc"] = r["dc"]
            blk = {"recs": rs, "data": data, "N_m0": {c: float(r["fit"]["N_m"]) for c, r in zip(core.CELLS[res], rs)},
                   "rho": None, "win": None, "q2": None, "own": None, "C4": None}
            if cfg.rho:
                blk["rho"] = [max(1.0, float(BL.dispersion(np.asarray(r["sc"], float), np.asarray(r["xc"], float))[0]))
                              for r in rs]
            if cfg.charge == "measured":
                blk["win"] = [BL.window_sums(cfg.layer, res, k, data[c]["n_tot"], len(r["xw"]))
                              for k, (c, r) in enumerate(zip(core.CELLS[res], rs))]
            self.blk[res] = blk
        self.sd = None

    # -- the parameter vector ---------------------------------------------------------------------------------------
    @staticmethod
    def block_par(x, res):
        return np.concatenate([x[:12], x[SL[res]]])

    def start(self):
        """The configured starting vector: a stored "par", or the stored "theta", the Z block of start_z and the
        J/psi block from the layer's own fit (fitv4.start)."""
        blob = read_json(self.cfg.start)
        if self.cfg.start_mode == "par":
            return np.array(blob["par"], float)
        z = np.array(read_json(self.cfg.start_z)["par"], float)[12:32]
        jb = np.concatenate([[r["fit"]["N_m"], r["fit"]["N_c"], r["fit"]["k0"], r["fit"]["k1"]]
                             for r in self.blk["J"]["recs"]])
        return np.concatenate([np.asarray(blob["theta"], float), z, jb])

    # -- frozen pieces ----------------------------------------------------------------------------------------------
    def measure_charge(self, x):
        """Per cell, the model's charge variance that makes the mixture's second moment of the charge statistic equal
        to the one measured in the data's window (kcharge.measured)."""
        for res in RES:
            b = self.blk[res]
            theta, Lr, per = core.unpack(self.block_par(x, res), res)
            fw, mean, var, chg, M = self.model.moments(theta, res)
            q2 = []
            for k, c in enumerate(core.CELLS[res]):
                rec = b["recs"][k]
                n, q1, q2d = b["win"][k]
                N_m, N_c, k0, k1 = per[c]
                args = (rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1, core.MRES[res])
                a = LK.mixture_moments(*args, 0.0)[1]
                s = LK.mixture_moments(*args, 1.0)[1] - a
                q2.append(float((q2d - a) / s))
            b["q2"] = q2

    def whiteners(self, par, res):
        b = self.blk[res]
        theta, Lr, per = core.unpack(par, res)
        fw, mean, var, chg, M = self.model.moments(theta, res)
        floor = dict(self.cfg.mean_floor)[res]
        out = []
        for k, c in enumerate(core.CELLS[res]):
            rec = b["recs"][k]
            N_m, N_c, k0, k1 = per[c]
            q2 = b["q2"][k] if b["q2"] is not None else core.Q2
            C4c = np.array(LK.window_cov(rec, fw[c] * N_m, mean[c], var[c], chg[c], k0, k1,
                                         m_res=core.MRES[res], q2_m=q2, k2=0.0), float)
            if b["own"] is not None:
                C4c = np.array(C4c + b["own"][k], float)
            if floor:
                C4c[1, 1] += floor ** 2
            out.append(BL.safe_chol(C4c))
        return out

    def freeze(self, x):
        """Measure the charge variances and build the model's own errors at x, then freeze the whiteners there."""
        for res in RES:
            if self.blk[res]["win"] is not None:
                self.measure_charge(x)
                break
        for res in RES:
            self.blk[res]["own"] = self.model.own_cov(x[:12], res)
        for res in RES:
            self.blk[res]["C4"] = self.whiteners(self.block_par(x, res), res)

    def denominators(self, x):
        """The control rows' denominators frozen at x: Poisson of the prediction plus the template's count noise,
        that noise times the template's dispersion when configured (kbase.sd_of, then modelcov.sd_of)."""
        out = {}
        for res in RES:
            theta, Lr, per = core.unpack(self.block_par(x, res), res)
            lst = []
            for k, c in enumerate(core.CELLS[res]):
                rec = self.blk[res]["recs"][k]
                N_m, N_c, k0, k1 = per[c]
                kv = k0 + k1 * rec["xc"]
                mu = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
                lst.append(np.sqrt(np.maximum(mu, 1.0) + np.maximum(kv, 0.0) ** 2 * rec["sc"]))
            out[res] = lst
        if self.cfg.rho:
            for res in RES:
                theta, Lr, per = core.unpack(self.block_par(x, res), res)
                for k, c in enumerate(core.CELLS[res]):
                    rec = self.blk[res]["recs"][k]
                    N_m, N_c, k0, k1 = per[c]
                    kv = np.maximum(k0 + k1 * rec["xc"], 0.0)
                    out[res][k] = np.sqrt(out[res][k] ** 2 + (self.blk[res]["rho"][k] - 1.0) * kv ** 2 * rec["sc"])
        return out

    # -- residuals and Jacobian -------------------------------------------------------------------------------------
    def block_residuals(self, par, res):
        b = self.blk[res]
        cells = core.CELLS[res]
        sd = core.SIG_DELTA[res]
        sd_ctrl = self.sd[res] if self.sd else None
        theta, Lr, per = core.unpack(par, res)
        fw, mean, var, chg, M = self.model.moments(theta, res)
        out = []
        for k, c in enumerate(cells):
            rec, dat = b["recs"][k], b["data"][c]
            N_m, N_c, k0, k1 = per[c]
            N_mw = fw[c] * N_m
            kv_c = k0 + k1 * rec["xc"]
            if sd_ctrl is None:
                sdc = np.sqrt(np.maximum(dat["dc"], 1.0) + np.maximum(kv_c, 0.0) ** 2 * rec["sc"])
            else:
                sdc = sd_ctrl[k]
            out.extend(list((dat["dc"] - (rec["fc"] * N_c + kv_c * rec["sc"])) / sdc))
            p = LK.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=core.MRES[res])
            pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
            d4 = np.array([dat["n_tot"] - pred_w, dat["mom"][0] - p["mean"], dat["mom"][1] - p["var"],
                           dat["mom"][2] - p["charge"]])
            out.extend(list(np.linalg.solve(b["C4"][k], d4)))
            sig = max(LK.TAIL_SIGMA * b["N_m0"][c], 1.0)
            out.append((N_c - N_m) / sig)
        if res == RES[0] or self.cfg.prior_copies == 2:
            out.extend(list(theta / core.PRIOR))
        for c in cells:
            out.append((per[c][0] / (Lr * M[c]) - 1.0) / sd)
        return np.array(out)

    def residuals(self, x):
        return np.concatenate([self.block_residuals(self.block_par(x, res), res) for res in RES])

    def steps(self, x):
        st = np.zeros(x.size)
        st[:12] = 1e-3 * np.array(core.PRIOR, float)
        for res in RES:
            st[SL[res]] = core.steps_of(self.block_par(x, res), res)[12:]
        return st

    def jacobian(self, x, nrow=None):
        st = self.steps(x)
        nrow = self.residuals(x).size if nrow is None else nrow
        J = np.zeros((nrow, x.size))
        for j in range(x.size):
            pp, pm = x.copy(), x.copy()
            pp[j] += st[j]
            pm[j] -= st[j]
            J[:, j] = (self.residuals(pp) - self.residuals(pm)) / (2 * st[j])
        return J

    # -- solvers ----------------------------------------------------------------------------------------------------
    def gn(self, x0, tol, iters=40):
        """kbase.gn: the least-squares step on the Jacobian itself (QR), applied, then judged."""
        x = np.array(x0, float)
        hist, last, it = [], None, 0
        for it in range(iters):
            r0 = self.residuals(x)
            J = self.jacobian(x, r0.size)
            d, *_ = np.linalg.lstsq(J, -r0, rcond=None)
            cov = core.scaled_cov(J.T @ J)
            x = x + d
            hist.append(float(r0 @ r0))
            mv = float(np.max(np.abs(d) / np.sqrt(np.maximum(np.diag(cov), 1e-300))))
            last = mv
            if mv < tol:
                break
        rr = self.residuals(x)
        return x, hist, it + 1, last, float(rr @ rr)

    def lm(self, x0, tol):
        """tp_lm.gn_lm: Levenberg-Marquardt on unit-norm columns, a step taken only if chi2 falls; converged when
        the undamped step is below tol errors (then it is not applied)."""
        x = np.array(x0, float)
        r = self.residuals(x)
        f = float(r @ r)
        n = x.size
        lam, hist, mv0, it, why = 0.0, [], None, 0, "cap"
        for it in range(LM_MAX_IT):
            J = self.jacobian(x, r.size)
            sig = np.sqrt(np.maximum(np.diag(core.scaled_cov(J.T @ J)), 1e-300))
            sc = np.linalg.norm(J, axis=0)
            sc[sc == 0] = 1.0
            Js = J / sc
            d0 = np.linalg.lstsq(Js, -r, rcond=None)[0] / sc
            mv0 = float(np.max(np.abs(d0) / sig))
            hist.append(f)
            if mv0 < tol:
                why = "converged"
                break
            ok = False
            for _ in range(40):
                if lam == 0.0:
                    d = d0
                else:
                    A = np.vstack([Js, np.sqrt(lam) * np.eye(n)])
                    d = np.linalg.lstsq(A, np.concatenate([-r, np.zeros(n)]), rcond=None)[0] / sc
                rn = self.residuals(x + d)
                fn = float(rn @ rn)
                if fn < f:
                    ok = True
                    break
                lam = 1e-6 if lam == 0.0 else lam * 4.0
            if not ok:
                why = "no descent"
                break
            x, r, f = x + d, rn, fn
            lam = lam / 4.0 if lam > 1e-9 else 0.0
        self.solver_log.append({"iterations": it + 1, "why": why, "last_undamped_move": mv0, "lambda": lam, "chi2": f})
        return x, hist, it + 1, mv0, f

    def solve(self, x0, tol):
        return self.lm(x0, tol) if self.cfg.solver == "lm" else self.gn(x0, tol)

    def stats(self, x):
        r0 = self.residuals(x)
        J = self.jacobian(x, r0.size)
        cov = core.scaled_cov(J.T @ J)
        sig = np.sqrt(np.maximum(np.diag(cov), 1e-300))
        return {"chi2": float(r0 @ r0), "nrow": int(r0.size), "ndf": int(r0.size - x.size),
                "sigma": sig, "cov": cov, "r": r0, "J": J}

    def two_pass(self, x0, tol):
        """kbase1.two_pass: Neyman denominators, then frozen at the pass-one solution."""
        self.sd = None
        x1, h1, it1, mv1, c1 = self.solve(x0, tol)
        s1 = self.stats(x1)
        sd = self.denominators(x1)
        self.sd = sd
        x2, h2, it2, mv2, c2 = self.solve(x1, tol)
        s2 = self.stats(x2)
        return {"x1": x1, "x2": x2, "chi2_1": s1["chi2"], "chi2_2": s2["chi2"], "iters": [int(it1), int(it2)],
                "last_move": [mv1, mv2], "sigma": s2["sigma"], "sigma_1": s1["sigma"], "cov": s2["cov"],
                "nrow": s2["nrow"], "ndf": s2["ndf"], "sd": sd, "hist": [h1, h2]}

    def fit(self, x0=None):
        """Freeze, two passes, repeat (fitv2.fit).  n_freeze None: to the fixed point; k: exactly k cycles."""
        cfg = self.cfg
        x = np.array(self.start() if x0 is None else x0, float)
        self.solver_log = []
        o, moves = None, []
        for _ in range(cfg.max_freeze if cfg.n_freeze is None else cfg.n_freeze):
            self.freeze(x)
            o = self.two_pass(x, cfg.tol)
            moves.append(float(np.max(np.abs(o["x2"][:12] - x[:12]) / np.asarray(o["sigma"], float)[:12])))
            x = o["x2"]
            if cfg.n_freeze is None and moves[-1] < cfg.tol_freeze:
                break
        r = self.residuals(x)
        b, n = self.blocks()
        return {"par": x, "theta": x[:12], "sigma": np.asarray(o["sigma"], float), "cov": np.asarray(o["cov"], float),
                "chi2": float(r @ r), "chi2_pass1": o["chi2_1"], "nrow": int(n), "ndf": int(n - x.size),
                "iters": o["iters"], "r": r, "blocks": {k: [float(r[v] @ r[v]), len(v)] for k, v in b.items()},
                "rows": b, "freeze_cycles": len(moves), "freeze_moves": moves, "par_pass1": o["x1"],
                "solver_log": list(self.solver_log)}

    # -- bookkeeping ------------------------------------------------------------------------------------------------
    def blocks(self):
        """{block name: row indices} and the number of rows (chi2_blocks.blocks, with the second prior copy named
        "prior J" when the configuration carries it)."""
        b, pos = {}, 0
        for res in RES:
            cells = core.CELLS[res]
            for k in range(len(cells)):
                nb = len(self.blk[res]["recs"][k]["xc"])
                b.setdefault(res + " control", []).extend(range(pos, pos + nb))
                for j, nm in enumerate(("count", "mean", "variance", "charge", "tail")):
                    b.setdefault(res + " " + nm, []).append(pos + nb + j)
                pos += nb + 5
            if res == RES[0] or self.cfg.prior_copies == 2:
                b["prior" if res == RES[0] else "prior J"] = list(range(pos, pos + 12))
                pos += 12
            b[res + " yield"] = list(range(pos, pos + len(cells)))
            pos += len(cells)
        return b, pos
