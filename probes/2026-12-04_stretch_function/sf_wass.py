# -*- coding: utf-8 -*-
"""Would a Wasserstein-type loss on the mass spectra do as well as the binned chi2?  (probe; CPU, closed linear world)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: Ziqing's question (2026-12-04): does the MLP-like structure still use OTUS's Wasserstein loss?  The answer in
words is in NOTE.md.  This script puts numbers on the part of it that can be measured: how precisely each loss
determines the stretch function's slopes from the same pseudo-data.

SECOND VERSION.  The first version (sf_wass_first_run.py, its products sf_wass_first_run.json and
log_wass_first_run.txt) gave distance estimates MORE precise than the chi2 fit (W1: scatter 0.5 to 7 percent of the
chi2 fit's; Cramer: 41 to 74 percent), which Gauss-Markov forbids.  Its known answer (no noise -> zero) could not
see the cause:
  1. (the cause, established by this version) the ridge of both distance fits was a fraction of the LARGEST diagonal
     element of the normal matrix.  The columns have very different units (a shift of 1 against a ln slope of 1), so
     that ridge was comparable to the slopes' own curvature and shrank their estimates towards zero; in the L1 fit
     (iteratively reweighted least squares) rows with a residual near zero get huge weights and the ridge grew
     with them.
  2. (a design asymmetry, which this version shows to be harmless) the distance fits were given the true background
     while the chi2 fit had to determine it.  Written here first as the explanation of the Cramer numbers; the
     run then showed that knowing the background changes the chi2 fit's scatter by a factor 1.01 only.
Here: no ridge (pseudo-inverse on scaled columns; the L1 problem solved exactly by linear programming); every loss
is run in two conditions, the background given (k0, k1 fixed at truth, the yield N free) and the background free
(N, k0, k1 free), and compared with the chi2 fit in the same condition.

World: the linearised model of the data fit around its last base (shares f0 + Jf delta, sf_fit.py), truth delta = 0,
the data's own nuisances (N, k0, k1 per cell) and same-sign templates, Gaussian noise of the fit's own variance
(expected counts, template counts, model statistics).  Nothing here touches the real data's bins.
Losses, on the same replicas (u = [delta (52), dN per cell, and when the background is free dk0, dk1 per cell]):
  chi2     generalised least squares on the bins with the true variance, plus the fit's priors (level 0.15, deviations
           10, shifts) so that the undetermined directions stay finite.  With the background free this is the
           estimator of sf_fit.solve_lin (checked: KW2).
  Cramer   sum over cells of sum_i (cumulative count difference)^2 / N_cell: the L2 distance of the cumulative
           spectra (1D energy / Cramer distance), least squares in closed form.
  W1       sum over cells of sum_i |cumulative count difference|: the 1-Wasserstein distance of the binned mass
           spectra (per cell, in counts x bins), minimised exactly by linear programming (HiGHS).
  The distance losses carry no prior (a distance has no scale against which a prior could be weighed); the box
  |u_k| <= 5 prior-free units keeps the linear programme bounded.
Read: for each ln slope the chi2 fit determines (scatter below SEL), the scatter over the replicas under a distance
divided by the scatter under chi2 in the same condition (1 = as precise).

Known answers (gate)
  KW   without noise every distance estimate is 0 (largest |ln slope| below 1e-6).
  KW2  the chi2 estimator written here (background free) and sf_fit.solve_lin give the same estimates: over the
       replicas and the compared slopes, the rms difference is below 0.10 of the scatter.
  KW3  Gauss-Markov: in the same condition no linear unbiased estimator is more precise than the chi2 fit, so the
       Cramer / chi2 scatter ratio must not be below 1: median at least 0.95 and no compared slope below 0.80
       (200 replicas: the ratio of two scatters is known to about 7 percent), in both conditions.
Predictions of the first version (2026-12-04, before any run), kept as written and judged on this version in the
condition of their own text (distances given the background, chi2 not):
  PW1 (0.7)  median over the compared slopes of scatter(W1) / scatter(chi2) is above 1.3.
  PW2 (0.6)  Cramer is worse than W1 for the core slopes (median ratio higher).
  PW3 (0.6)  no compared slope has a ratio below 0.95 for either distance.
Predictions added before this version's first run (after seeing the flawed first version)
  PW4 (0.7)  like for like, background given: median scatter(W1) / scatter(chi2) above 1.3.
  PW5 (0.6)  like for like, background free: median scatter(Cramer) / scatter(chi2) above 1.5.
  PW6 (0.6)  knowing the background makes the chi2 fit itself more precise by more than a factor 1.5 for the
             shoulder slopes (median of scatter(background free) / scatter(background given)).
usage: python -B sf_wass.py N [replicas]   (N: the finite-difference pass whose linearisation is used) -> sf_wass.json
"""
import json
import os
import sys

import numpy as np
from scipy.optimize import linprog

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import sf_fit as F  # noqa: E402
import sf_par as P  # noqa: E402

SEL = 0.10          # compare slopes whose chi2 scatter (background free) is below this (ln slope)
NP = F.NP


def columns(cells, lm, nuis, free):
    """Per cell: the model's derivative per bin with respect to u = [delta, dN_c, (dk0_c, dk1_c)], in counts."""
    nc = len(cells)
    nu = NP + nc * (3 if free else 1)
    out = []
    for a, (cl, p, f0, Jf) in enumerate(zip(cells, nuis, lm["f0"], lm["Jf"])):
        X = np.zeros((f0.size, nu))
        X[:, :NP] = p[0] * Jf
        X[:, NP + a] = f0
        if free:
            X[:, NP + nc + 2 * a] = cl["ss"]
            X[:, NP + nc + 2 * a + 1] = cl["x"] * cl["ss"]
        out.append(X)
    return out, nu


def prior_rows(nu, lam0, th0):
    """The chi2 fit's priors as whitened rows A u = b (wide deviations, the level's 0.15, the shifts)."""
    L = F.prior_rows(10.0)[0]
    A = np.zeros((P.NLAM + 4, nu))
    A[:P.NLAM, :P.NLAM] = L
    b = np.concatenate([-L @ lam0, -np.asarray(th0)[list(P.SHIFT_IDX)] / np.array(P.SHIFT_PRIOR)])
    for j in range(4):
        A[P.NLAM + j, P.NLAM + j] = 1.0 / P.SHIFT_PRIOR[j]
    return A, b


class Fits:
    def __init__(self, cells, lm, nuis, sig, lam0, th0, free):
        self.cols, self.nu = columns(cells, lm, nuis, free)
        self.sig = sig
        X = np.concatenate(self.cols, axis=0)
        s = np.concatenate(sig)
        A, self.b = prior_rows(self.nu, lam0, th0)
        self.G = np.concatenate([X / s[:, None], A], axis=0)                 # chi2: whitened bins + priors
        self.Gp = np.linalg.pinv(self.G)
        self.s = s
        C = np.concatenate([np.cumsum(x, axis=0) for x in self.cols], axis=0)   # cumulative counts per cell
        self.C = C
        wN = np.concatenate([np.full(x.shape[0], 1.0 / np.sqrt(p[0])) for x, p in zip(self.cols, nuis)])
        self.wN = wN
        Cw = C * wN[:, None]
        sc = np.sqrt((Cw * Cw).sum(axis=0))
        sc[sc == 0] = 1.0
        self.Cp = np.linalg.pinv(Cw / sc, rcond=1e-10) / sc[:, None]         # Cramer: least squares in closed form
        self.scl = np.max(np.abs(C), axis=0)                                 # column scales of the linear programme
        self.scl[self.scl == 0] = 1.0
        Cs = C / self.scl
        n = C.shape[0]
        eye = np.eye(n)
        self.A_ub = np.block([[-Cs, -eye], [Cs, -eye]])
        self.cost = np.concatenate([np.zeros(self.nu), np.ones(n)])
        self.bounds = [(-5.0 * s_, 5.0 * s_) for s_ in self.scl] + [(0, None)] * n

    def chi2(self, noise):
        return (self.Gp @ np.concatenate([np.concatenate(noise) / self.s, self.b]))

    def chi2_zero(self):
        return self.Gp @ np.concatenate([np.zeros(self.s.size), self.b])

    def cum(self, noise):
        return np.concatenate([np.cumsum(x) for x in noise])

    def cramer(self, noise):
        return self.Cp @ (self.cum(noise) * self.wN)

    def w1(self, noise):
        a = self.cum(noise)
        r = linprog(self.cost, A_ub=self.A_ub, b_ub=np.concatenate([-a, a]), bounds=self.bounds, method="highs")
        if r.status != 0:
            raise RuntimeError("linear programme: %s" % r.message)
        return r.x[:self.nu] / self.scl


def main():
    n = int(sys.argv[1])
    nrep = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    npz = np.load(os.path.join(HERE, "sf_out_jac%d.npz" % n))
    spec = F.J(os.path.join(HERE, "sf_in_jac%d.json" % n))
    lam0, th0 = np.array(spec["points"]["base"]["lam"]), np.array(spec["points"]["base"]["theta"])
    cells = F.load_cells()
    lm = F.build_lm(cells, npz)
    nuis, sig, mu0 = [], [], []
    for cl, f, v in zip(cells, lm["f0"], lm["vf"]):
        p = F.cell_fit(cl, f, v, "fit")[0]
        k = p[1] + p[2] * cl["x"]
        m = p[0] * f + k * cl["ss"]
        nuis.append(p)
        mu0.append(m)
        sig.append(np.sqrt(np.maximum(m, 1.0) + k * k * cl["ss"] + p[0] ** 2 * v))
    rng = np.random.default_rng(20261206)                          # not the first version's seed
    fits = {"given": Fits(cells, lm, nuis, sig, lam0, th0, False), "free": Fits(cells, lm, nuis, sig, lam0, th0, True)}
    names = P.lam_names()
    zero = [np.zeros_like(s) for s in sig]
    out = {"label": "probe; chi2 against Wasserstein-type distances on the linearised closed world, second version", "replicas": nrep, "pass_used": n}
    kw = {"%s, %s" % (k, c): float(np.max(np.abs(getattr(fits[c], k)(zero)[:P.NLAM]))) for c in fits for k in ("cramer", "w1")}
    out["KW"] = {"largest_abs_estimate_without_noise": kw, "pass": bool(max(kw.values()) < 1e-6)}
    print("KW  " + json.dumps(out["KW"]))
    est = {"%s, %s" % (k, c): [] for c in fits for k in ("chi2", "cramer", "w1")}
    est["solve_lin"] = []
    c0 = {c: fits[c].chi2_zero() for c in fits}
    pc0 = [dict(cl, d=m) for cl, m in zip(cells, mu0)]
    s0 = F.solve_lin(pc0, lm, lam0, th0, 10.0, trust=False)["delta"]
    for i in range(nrep):
        noise = [rng.standard_normal(s.size) * s for s in sig]
        for c in fits:
            est["chi2, %s" % c].append((fits[c].chi2(noise) - c0[c])[:NP])
            est["cramer, %s" % c].append(fits[c].cramer(noise)[:NP])
            est["w1, %s" % c].append(fits[c].w1(noise)[:NP])
        pc = [dict(cl, d=m + e) for cl, m, e in zip(cells, mu0, noise)]
        est["solve_lin"].append(F.solve_lin(pc, lm, lam0, th0, 10.0, trust=False)["delta"] - s0)
        if (i + 1) % 50 == 0:
            print("   %d replicas" % (i + 1), flush=True)
    E = {k: np.array(v) for k, v in est.items()}
    sd = {k: v.std(axis=0, ddof=1) for k, v in E.items()}
    pick = [i for i in range(P.NLAM) if sd["chi2, free"][i] < SEL]
    core = [j for j, i in enumerate(pick) if i % P.NK == 0]
    sho = [j for j, i in enumerate(pick) if i % P.NK == 1]
    rms = np.sqrt(((E["chi2, free"] - E["solve_lin"])[:, pick] ** 2).mean(axis=0)) / sd["chi2, free"][pick]
    out["KW2"] = {"rms_difference_over_scatter_largest": float(rms.max()), "pass": bool(rms.max() < 0.10)}
    print("KW2 " + json.dumps(out["KW2"]))
    R = lambda a, b: np.array([sd[a][i] / sd[b][i] for i in pick])
    rat = {"cramer / chi2, background given": R("cramer, given", "chi2, given"), "W1 / chi2, background given": R("w1, given", "chi2, given"),
           "cramer / chi2, background free": R("cramer, free", "chi2, free"), "W1 / chi2, background free": R("w1, free", "chi2, free"),
           "chi2 free / chi2 given": R("chi2, free", "chi2, given"),
           "as first written: cramer given / chi2 free": R("cramer, given", "chi2, free"), "as first written: W1 given / chi2 free": R("w1, given", "chi2, free")}
    out["KW3"] = {k: {"median": float(np.median(rat[k])), "smallest": float(rat[k].min())} for k in ("cramer / chi2, background given", "cramer / chi2, background free")}
    out["KW3"]["pass"] = bool(all(v["median"] >= 0.95 and v["smallest"] >= 0.80 for v in out["KW3"].values()))
    print("KW3 " + json.dumps(out["KW3"]))
    out["compared"] = {names[i]: dict({"scatter_chi2_free": float(sd["chi2, free"][i]), "scatter_chi2_given": float(sd["chi2, given"][i])},
                                      **{k: float(v[j]) for k, v in rat.items()}) for j, i in enumerate(pick)}
    out["summary"] = {k: {"median": float(np.median(v)), "range": [float(v.min()), float(v.max())], "core_median": float(np.median(v[core])) if core else None,
                          "shoulder_median": float(np.median(v[sho])) if sho else None} for k, v in rat.items()}
    out["n_compared"] = len(pick)
    for j, i in enumerate(pick):
        print("   %-22s chi2 scatter free %.4f given %.4f | given: Cramer x%.2f W1 x%.2f | free: Cramer x%.2f W1 x%.2f"
              % (names[i], sd["chi2, free"][i], sd["chi2, given"][i], rat["cramer / chi2, background given"][j], rat["W1 / chi2, background given"][j],
                 rat["cramer / chi2, background free"][j], rat["W1 / chi2, background free"][j]))
    for k, v in out["summary"].items():
        print("   %-46s median %.2f  range %.2f to %.2f  core %.2f  shoulder %.2f" % (k, v["median"], v["range"][0], v["range"][1], v["core_median"], v["shoulder_median"]))
    a1, a2 = rat["as first written: W1 given / chi2 free"], rat["as first written: cramer given / chi2 free"]
    out["PW1"] = {"median": float(np.median(a1)), "hit": bool(np.median(a1) > 1.3)}
    out["PW2"] = {"core_median_cramer": float(np.median(a2[core])), "core_median_W1": float(np.median(a1[core])), "hit": bool(np.median(a2[core]) > np.median(a1[core]))}
    out["PW3"] = {"smallest": float(min(a1.min(), a2.min())), "hit": bool(min(a1.min(), a2.min()) >= 0.95)}
    out["PW4"] = {"median": out["summary"]["W1 / chi2, background given"]["median"], "hit": bool(out["summary"]["W1 / chi2, background given"]["median"] > 1.3)}
    out["PW5"] = {"median": out["summary"]["cramer / chi2, background free"]["median"], "hit": bool(out["summary"]["cramer / chi2, background free"]["median"] > 1.5)}
    out["PW6"] = {"shoulder_median": out["summary"]["chi2 free / chi2 given"]["shoulder_median"], "hit": bool(out["summary"]["chi2 free / chi2 given"]["shoulder_median"] > 1.5)}
    for k in ("PW1", "PW2", "PW3", "PW4", "PW5", "PW6"):
        print(k, json.dumps(out[k]))
    json.dump(out, open(os.path.join(HERE, "sf_wass.json"), "w", encoding="utf-8"), indent=1)
    if not (out["KW"]["pass"] and out["KW2"]["pass"] and out["KW3"]["pass"]):
        raise SystemExit("KNOWN ANSWER FAILED: stop.")


if __name__ == "__main__":
    main()
