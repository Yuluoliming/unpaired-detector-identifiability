"""Sandbox of the validation steps V1 to V5 for the field configuration (proposal D4 of 2026-12-09, not in force).

PROBE.  Nothing here is a result; the seeds are sandbox seeds and are not to be reused by a formal run.

Configuration: the one of gt_run.py 'main_n2.0' (Z data under the rule 'both muons have a global track', Z model
times the pass probability, J/psi under the rule of 2026-12-03, direction term, wide scale prior, window
m0 +- 2 sigma68), with one difference forced by the closed-world code: the world adds and subtracts the Z's
same-sign background with one and the same factor; that factor is set to 1.75 for the whole module (ND.KSS_Z, at
run time; the file nd_step2.py is not touched).

Worlds (pseudo-data = rows of the model chain at a known truth, with the data's counts, variances and backgrounds):
  empty : truth = no field at all                                             (V2: nothing is made up)
  M     : truth = the family's layer at 'kbase2' plus the simulated map       (V1 and V3: the map and the layer are found)
  inj0  : truth = the solution on data (gt_fields.npz, main_n2p0)             (V5, reference)
  inj1  : truth = that solution plus an injected change                       (V5)
  tail  : world M with the low-mass tail on the J/psi only (ND.TAIL)          (V4: something outside the fields)
For each world: (1) the data procedure on the noise-free rows (two passes: rows from the kernel's own random part,
then rows at the first-pass solution) gives the expected centre x0 (the definition of frozen 6.4); (2) H = P + J^T W J
at x0 gives the posterior covariance H^-1 and the covariance of the recovered values H^-1 (H - P) H^-1; (3) NREP
noisy copies (Gaussian row noise with the fit's own weights, drawn as BlockD.pseudo draws it) are each solved to
convergence from x0 with the rows held at x0, and compared with the linear prediction H^-1 J^T W noise for the same
noise.

Readings (216): scale, K, L per coarse eta bin (3 x 8) and the 8 x 12 cell averages of E and of O.
pull = (estimate - centre) / (spread of recovered values), the spread from (2).

Known answers (written before the first run)
  KV0 (smoke only) the Gauss-Newton loop of this file, started at zero with S2.solve's tolerance, returns
      S2.solve's solution: largest difference below 1e-9 posterior errors.
  KV1 empty world, no noise: the centre is zero (every reading below 1e-6 posterior errors).
  KV2 inj0, no noise: centre - truth equals the linear prior term -H^-1 P x_truth within 0.05 posterior errors in
      every reading (the truth is a field vector, so the fit can represent it exactly).
  KV3 the shortcut 'rows held at x0, start at x0' against the full two-pass procedure on the same noisy copy
      (first two copies of world M): every reading within 0.05 of the spread.
Predictions (probability that the statement holds)
  PV1 (0.7) pooled rms of the pulls between 0.85 and 1.15 in each of the worlds empty, M, inj1, for each group of
      readings (scale, K, L, E, O).
  PV2 (0.6) nonlinear solve minus linear prediction: below 0.2 of the spread in every reading of every copy; median
      of the absolute values below 0.03.
  PV3 (0.6) world M, centre minus truth: scale within 0.6 posterior errors in every eta bin, K within 1.5, L within 2 MeV.
  PV4 (0.6) inj1 - inj0: the 16 injected shifts (scale and K per eta bin, 3 posterior errors each) come back with a
      ratio between 0.85 and 1.05; the injected first harmonic of O (1e-3 cos phi) comes back with a ratio between
      0.90 and 1.05 in every eta bin.
  PV5 (0.5) tail world, no noise: the J/psi group rows (means + variances) are left with chi2 above 40.
  PV6 (0.7) world M, no noise: 'centre - truth = linear prior term' FAILS for K in the two outermost eta bins (off by
      0.6 to 2 posterior errors, as on 2026-12-04) and holds within 0.3 for the other 22 of the 24 eta readings.

usage: [NC_SMOKE=1] [VP_WORLDS=empty,M,inj0,inj1,tail] [VP_NREP=8] python -B vp_worlds.py
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
sys.path.insert(0, GT)
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_scale_prior"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-04_network_step2_direction_term"))
import sp_prior as SP  # noqa: E402
import nt_run as R  # noqa: E402
import gt_common as G  # noqa: E402

M, FF, ND, S2 = R.M, R.FF, R.ND, R.S2
DA = FF.DA
T64, SMOKE, TAG = M.T64, M.SMOKE, M.TAG
NEg, NPg, NG, NU, OFF = S2.NEg, S2.NPg, S2.NG, S2.NU, S2.OFF
ITERS = R.ITERS
WI = 2                                                    # the window m0 +- 2 sigma68
KSS = 1.75                                                # the Z's same-sign factor under the rule (gt_run.py)
TOL = 2e-4                                                # stop: largest move, in units of the prior scale of the unknown
NREP = int(os.environ.get("VP_NREP", "2" if SMOKE else "8"))
SEED = 883000 if SMOKE else 20262101
ALL = ("empty", "M", "inj0", "inj1", "tail")
WORLDS = [w for w in os.environ.get("VP_WORLDS", ",".join(ALL)).split(",") if w]
GROUPS = {"scale": (0, 8), "K": (8, 16), "L": (16, 24), "E": (24, 120), "O": (120, 216)}
PHI12 = -math.pi + (np.arange(12) + 0.5) * math.pi / 6.0
INJ_O = 1e-3


class BlockV(ND.BlockD):
    """BlockD whose closed-world truth can be a field vector: pseudo() asks for stats('truth'); with truth_x set,
    that call is answered at truth_x.  Nothing else changes."""
    truth_x = None

    def stats(self, x):
        if isinstance(x, str) and x == "truth" and self.truth_x is not None:
            return super().stats(self.truth_x)
        return super().stats(x)


def readings():
    A = np.zeros((216, NU))
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        A[be, cells] = 1.0 / cells.size
        A[8 + be, OFF["K"] + rows] = 1.0 / 6.0
        A[16 + be, OFF["L"] + rows] = 1.0 / 6.0
        for bp in range(12):
            c = (rows[:, None] * NPg + np.arange(bp * 8, bp * 8 + 8)[None, :]).reshape(-1)
            A[24 + be * 12 + bp, c] = 1.0 / c.size
            A[120 + be * 12 + bp, NG + c] = 1.0 / c.size
    return T64(A)


def gn(blocks, data, P, x, iters=ITERS, tol=TOL):
    """The Gauss-Newton loop of S2.solve with a starting point.  -> x, chi2 parts, prior term, iterations, last step."""
    f0, parts = S2.objective(blocks, data, x, P)
    it, step = -1, float("nan")
    for it in range(iters):
        H = P.clone()
        g = -(P @ x)
        for B, d in zip(blocks, data):
            st, Jr, Jm, Jv = B.stats_and_jac(x)
            Jw, rw = B.white(Jr, d["w_r"]), B.white(d["y_r"] - st["mean"], d["w_r"])
            H += Jw.T @ Jw
            g += Jw.T @ rw
            del Jr, Jw
            for J, y, f, w in ((Jm, d["y_mu"], st["mu"], d["w_mu"]), (Jv, d["y_v"], st["v"], d["w_v"])):
                Js = J * torch.sqrt(w)[:, None]
                H += Js.T @ Js
                g += Js.T @ ((y - f) * torch.sqrt(w))
            del Jm, Jv
        dx = torch.linalg.solve(H, g)
        del H
        lam = 1.0
        for _ in range(5):
            f1, p1 = S2.objective(blocks, data, x + lam * dx, P)
            if f1 <= f0:
                break
            lam *= 0.5
        x, step = x + lam * dx, float(torch.max(torch.abs(lam * dx) / S2.SCALE))
        f0, parts = f1, p1
        if step < tol:
            break
    return x, parts, float(x @ (P @ x)), it + 1, step


def normal(blocks, data, x, P):
    """H = P + J^T W J at x and the whitened Jacobians of the three row classes of each block."""
    H, jac = P.clone(), []
    for B, d in zip(blocks, data):
        st, Jr, Jm, Jv = B.stats_and_jac(x)
        Jw = B.white(Jr, d["w_r"])
        Jms, Jvs = Jm * torch.sqrt(d["w_mu"])[:, None], Jv * torch.sqrt(d["w_v"])[:, None]
        H += Jw.T @ Jw
        H += Jms.T @ Jms
        H += Jvs.T @ Jvs
        jac.append((Jw, Jms, Jvs))
        del Jr, Jm, Jv
    return H, jac


def linear_shift(blocks, jac, chol, noisy, clean):
    """H^-1 J^T W (noise): the linear prediction of (solution on the noisy rows) - (solution on the clean rows)."""
    g = torch.zeros(NU, dtype=clean[0]["y_r"].dtype, device=clean[0]["y_r"].device)
    for B, (Jw, Jms, Jvs), dn, dc in zip(blocks, jac, noisy, clean):
        g += Jw.T @ B.white(dn["y_r"] - dc["y_r"], dc["w_r"])
        g += Jms.T @ ((dn["y_mu"] - dc["y_mu"]) * torch.sqrt(dc["w_mu"]))
        g += Jvs.T @ ((dn["y_v"] - dc["y_v"]) * torch.sqrt(dc["w_v"]))
    return torch.cholesky_solve(g[:, None], chol)[:, 0]


def add_noise(d0, seed):
    """Gaussian row noise with the fit's own weights, exactly as BlockD.pseudo draws it (same order, same generator)."""
    out, rng = dict(d0), np.random.default_rng(seed)
    for k, wk in (("y_r", "w_r"), ("y_mu", "w_mu"), ("y_v", "w_v")):
        sd = torch.where(d0[wk] > 0, 1.0 / torch.sqrt(torch.clamp(d0[wk], min=1e-300)), torch.zeros_like(d0[wk]))
        out[k] = d0[k] + T64(rng.standard_normal(sd.numel())) * sd
    return out


def clean_rows(blocks, tail):
    """Noise-free pseudo-data of the world the blocks are set to (the chain must point at the truth)."""
    data = []
    for B in blocks:
        d = B.pseudo(WI, "line", None, None, 20261499 if (tail and B.res == "J") else None)
        r = B.data(WI)                                                       # the used rows, as nt_run.pseudo takes them
        d["ok"], d["S0"] = r["ok"], r["S0"]
        data.append(d)
    return data


def n(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    ND.KSS_Z = KSS
    out = {"label": "probe, sandbox; validation worlds of the field configuration; nothing here is a result", "smoke": SMOKE, "nrep": NREP,
           "seed": SEED, "same_sign_factor": KSS, "tolerance": TOL, "window": ND.WNAME[WI], "groups": GROUPS, "worlds": {}}
    jpath = os.path.join(HERE, "vp_worlds%s.json" % TAG)
    if os.path.exists(jpath):
        out["worlds"].update(json.load(open(jpath, encoding="utf-8"))["worlds"])
    W = out["worlds"]
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"]))
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    SP.install("wide")
    blocks = [BlockV("Z", chain=chz, var="_glob"), BlockV("J", chain=chj, var="_rule")]
    P = S2.prior(ND.ELL)
    A = readings()
    zero = torch.zeros(NU, dtype=P.dtype, device=P.device)
    out["rows"] = [[int(B.nrow), int(B.G)] for B in blocks]
    log("blocks: Z %d phi rows in %d groups, J/psi %d in %d ; device %s ; %d copies per world   (%.0f s)"
        % (blocks[0].nrow, blocks[0].G, blocks[1].nrow, blocks[1].G, P.device, NREP, time.time() - t0))

    gt_run = json.load(open(os.path.join(GT, "gt_run%s.json" % TAG), encoding="utf-8"))["runs"]["main_n2.0"]
    x_data = T64(np.load(os.path.join(GT, "gt_fields%s.npz" % TAG))["main_n2p0"])
    sd_data = np.array(gt_run["sd"])
    dx = np.zeros(NU)
    sign = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        dx[cells] += sign[be] * 3.0 * sd_data[be]                            # the scale of this eta bin
        dx[OFF["K"] + rows] += -sign[be] * 3.0 * sd_data[16 + be]            # its K, with the opposite sign
    phi96 = -math.pi + (np.arange(NPg) + 0.5) * 2.0 * math.pi / NPg
    dx[NG:2 * NG] += np.tile(INJ_O * np.cos(phi96), NEg)
    inj = T64(dx)
    truths = {"empty": zero, "M": None, "inj0": x_data, "inj1": x_data + inj, "tail": None}

    def world(name):
        tw = time.time()
        truth = truths[name]
        for B in blocks:
            B.truth_x = truth
        M.set_model(blocks, M.MAIN, "truth" if truth is None else truth)     # the rows of the world
        d0 = clean_rows(blocks, name == "tail")
        xt = S2.truth_vector(chz) if truth is None else truth
        M.set_model(blocks, M.MAIN, None)                                    # the data procedure: pass 1
        xa, _, _, n1, _ = gn(blocks, d0, P, zero)
        ka = None
        if SMOKE and name == "M":
            xs = S2.solve(blocks, d0, ND.ELL, iters=ITERS)[0]
            x1 = gn(blocks, d0, P, zero, tol=1e-3)[0]
            Hs = normal(blocks, d0, x1, P)[0]
            sds = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T, torch.linalg.cholesky(Hs))))
            ka = float(torch.max(torch.abs(A @ (x1 - xs)) / sds))
            del xs, x1, Hs
        moved = M.set_model(blocks, M.MAIN, xa)                              # pass 2
        x0, parts0, pr0, n2, step0 = gn(blocks, d0, P, xa)
        del xa
        H, jac = normal(blocks, d0, x0, P)
        chol = torch.linalg.cholesky(H)
        del H
        X = torch.cholesky_solve(A.T, chol)                                  # H^-1 A^T
        Cpost = A @ X
        Crep = Cpost - X.T @ (P @ X)
        sdp, sdr = torch.sqrt(torch.diagonal(Cpost)), torch.sqrt(torch.clamp(torch.diagonal(Crep), min=1e-300))
        centre, tr = A @ x0, A @ xt
        w = {"truth": n(tr), "centre": n(centre), "sd_post": n(sdp), "sd_rep": n(sdr), "centre_minus_truth_in_post": n((centre - tr) / sdp),
             "linear_prior_term_in_post": n(-(X.T @ (P @ xt)) / sdp), "chi2_noise_free": parts0, "prior_term": pr0, "iterations": [n1, n2],
             "last_step": step0, "pairs_moved_before_pass_2": moved, "replicas": []}
        if ka is not None:
            w["KV0_largest_difference_in_posterior_errors"] = ka
        log("%s: centre after %d + %d iterations ; chi2 Z %s J/psi %s ; prior %.1f ; largest |centre - truth| %.2f post. errors   (%.0f s)"
            % (name, n1, n2, " ".join("%.2f" % v for v in parts0[0]), " ".join("%.2f" % v for v in parts0[1]), pr0,
               float(torch.max(torch.abs(centre - tr) / sdp)), time.time() - tw))
        nrep = 0 if name in ("inj0", "tail") else NREP
        for kk in range(nrep):
            seed = SEED + 1000 * ALL.index(name) + 10 * kk
            dk = [add_noise(d, seed + i) for i, d in enumerate(d0)]
            xk, pk, prk, nk, _ = gn(blocks, dk, P, x0)
            lin = linear_shift(blocks, jac, chol, dk, d0)
            r = {"seed": seed, "pull": n((A @ (xk - x0)) / sdr), "nonlinear_minus_linear": n((A @ (xk - x0 - lin)) / sdr), "chi2": pk,
                 "prior_term": prk, "iterations": nk}
            if name == "M" and kk < 2:                                       # KV3: the full data procedure on this copy
                M.set_model(blocks, M.MAIN, None)
                xb = gn(blocks, dk, P, zero)[0]
                M.set_model(blocks, M.MAIN, xb)
                x2 = gn(blocks, dk, P, xb)[0]
                r["two_pass_minus_shortcut"] = n((A @ (x2 - xk)) / sdr)
                del xb, x2
                M.set_model(blocks, M.MAIN, x0)
            w["replicas"].append(r)
            del xk, lin, dk
            log("   copy %d (seed %d): %d iterations ; chi2 Z %s J/psi %s ; pull rms %.3f ; nonlinear - linear max %.3f   (%.0f s)"
                % (kk, seed, nk, " ".join("%.1f" % v for v in pk[0]), " ".join("%.1f" % v for v in pk[1]), float(np.sqrt(np.mean(np.square(r["pull"])))),
                   float(np.max(np.abs(r["nonlinear_minus_linear"]))), time.time() - tw))
        if w["replicas"]:
            pl = np.array([r["pull"] for r in w["replicas"]])
            nl = np.abs(np.array([r["nonlinear_minus_linear"] for r in w["replicas"]]))
            w["pull_rms"] = {g: float(np.sqrt(np.mean(pl[:, a:b] ** 2))) for g, (a, b) in GROUPS.items()}
            w["pull_mean_largest"] = {g: float(np.max(np.abs(pl[:, a:b].mean(axis=0)))) for g, (a, b) in GROUPS.items()}
            w["nonlinear_minus_linear"] = {"max": float(nl.max()), "median": float(np.median(nl))}
            Rc = (Crep / (sdr[:, None] * sdr[None, :])).cpu().numpy()
            pb = pl.mean(axis=0)
            w["e"] = {"value": float(pl.shape[0] * pb @ np.linalg.pinv(Rc, rcond=1e-8, hermitian=True) @ pb), "rank": int(np.linalg.matrix_rank(Rc, tol=1e-8, hermitian=True)),
                      "copies": int(pl.shape[0])}
        W[name] = w
        dump()
        del jac, chol, X, Cpost, Crep, x0, d0
        torch.cuda.empty_cache()

    for name in WORLDS:
        world(name)

    T = out["tests"] = {}
    sl = lambda v, g: np.array(v)[GROUPS[g][0]:GROUPS[g][1]]
    if "M" in W and "KV0_largest_difference_in_posterior_errors" in W["M"]:
        v = W["M"]["KV0_largest_difference_in_posterior_errors"]
        T["KV0"] = {"largest_difference_in_posterior_errors": v, "pass": bool(v < 1e-9)}
    if "empty" in W:
        v = float(np.max(np.abs(np.array(W["empty"]["centre"]) / np.array(W["empty"]["sd_post"]))))
        T["KV1"] = {"largest_centre_in_posterior_errors": v, "pass": bool(v < 1e-6)}
    if "inj0" in W:
        d = np.abs(np.array(W["inj0"]["centre_minus_truth_in_post"]) - np.array(W["inj0"]["linear_prior_term_in_post"]))
        T["KV2"] = {"largest_difference_in_posterior_errors": float(d.max()), "by_group": {g: float(d[a:b].max()) for g, (a, b) in GROUPS.items()}, "pass": bool(d.max() < 0.05)}
    if "M" in W:
        tp = [np.abs(r["two_pass_minus_shortcut"]).max() for r in W["M"]["replicas"] if "two_pass_minus_shortcut" in r]
        if tp:
            T["KV3"] = {"largest_difference_in_spreads": float(max(tp)), "copies": len(tp), "pass": bool(max(tp) < 0.05)}
        b = np.array(W["M"]["centre_minus_truth_in_post"])
        bl = 1e3 * (np.array(W["M"]["centre"]) - np.array(W["M"]["truth"]))[16:24]
        T["PV3"] = {"scale_max": float(np.abs(b[0:8]).max()), "K_max": float(np.abs(b[8:16]).max()), "L_max_MeV": float(np.abs(bl).max()),
                    "hit": bool(np.abs(b[0:8]).max() <= 0.6 and np.abs(b[8:16]).max() <= 1.5 and np.abs(bl).max() <= 2.0)}
        d = np.abs(b - np.array(W["M"]["linear_prior_term_in_post"]))[:24]
        outer, rest = d[[8, 15]], np.delete(d, [8, 15])
        T["PV6"] = {"K_outer_bins": [float(v) for v in outer], "largest_of_the_other_22": float(rest.max()), "by_reading": [float(v) for v in d],
                    "hit": bool(np.all((outer >= 0.6) & (outer <= 2.0)) and rest.max() < 0.3)}
    have = [w for w in ("empty", "M", "inj1") if w in W and W[w]["replicas"]]
    if have:
        T["PV1"] = {"pull_rms": {w: W[w]["pull_rms"] for w in have}, "hit": bool(all(0.85 <= v <= 1.15 for w in have for v in W[w]["pull_rms"].values()))}
        T["PV2"] = {"by_world": {w: W[w]["nonlinear_minus_linear"] for w in have},
                    "hit": bool(all(W[w]["nonlinear_minus_linear"]["max"] < 0.2 and W[w]["nonlinear_minus_linear"]["median"] < 0.03 for w in have))}
    if "inj0" in W and "inj1" in W:
        got, want = np.array(W["inj1"]["centre"]) - np.array(W["inj0"]["centre"]), (A @ inj).cpu().numpy()
        ratio = got[:16] / want[:16]
        amp = lambda v: (2.0 / 12.0) * (np.array(v)[120:216].reshape(8, 12) * np.cos(PHI12)[None, :]).sum(axis=1)
        ro = amp(got) / amp(want)
        rest = np.abs(got - want) / np.array(W["inj1"]["sd_post"])
        T["PV4"] = {"scale_ratio": [float(v) for v in ratio[0:8]], "K_ratio": [float(v) for v in ratio[8:16]], "O_harmonic_ratio": [float(v) for v in ro],
                    "largest_miss_in_posterior_errors": {g: float(rest[a:b].max()) for g, (a, b) in GROUPS.items()},
                    "hit": bool(ratio.min() >= 0.85 and ratio.max() <= 1.05 and ro.min() >= 0.90 and ro.max() <= 1.05)}
    if "tail" in W:
        cj = W["tail"]["chi2_noise_free"][1]
        T["PV5"] = {"jpsi_group_rows_chi2": float(cj[1] + cj[2]), "jpsi_phi_rows_chi2": float(cj[0]), "z_chi2": W["tail"]["chi2_noise_free"][0],
                    "world_M_noise_free": W["M"]["chi2_noise_free"] if "M" in W else None, "hit": bool(cj[1] + cj[2] > 40.0)}
    out["wall_s"] = time.time() - t0
    dump()
    log("tests: " + json.dumps(T))
    log("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
