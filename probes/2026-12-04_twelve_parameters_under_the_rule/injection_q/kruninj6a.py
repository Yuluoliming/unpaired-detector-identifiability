# -*- coding: utf-8 -*-
"""VARIANT A (sandbox, NOT protocol v2): prior rows of c_g0, s_g0, c_g1, s_g1 kept as auxiliary measurements.

Made from kruninj6.py by _make_kruninj6a.py.  The only change: the calibration likelihood keeps four more rows
(theta_k - centre_k)/P_k for k in c_g0, s_g0, c_g1, s_g1 (539 rows); centre_k = truth_k + P_k z, z from a generator seeded with
(the pseudo-experiment seed + 5000000); noise off: centre = truth.  A smoke gate is evaluated at the end of a smoke run.

Previous docstring follows.
The data-stage injection test, protocol v2, on the joint fit version 4 (kbase4.json, the stored fit Vq, quadratic term).

kruninj6.py: made from ../injection/kruninj5.py by _make_kruninj6.py.  Changes: no OTUS_CONTINUE switch; the known answer KA is
split into KA-a (noise off, the 13 yield-prior rows also left out; gates the run, line 1e-3) and KA-b (noise off, protocol
likelihood; reported only); new seeds; reports the skewness of the zero-injection pulls and the number of pseudo-experiments in
which any of c_g0, s_g0, c_g1, s_g1 ends more than 3 prior widths from its truth.

Adapted from probes/2026-12-03_fit_v2/injection/kruninj4.py (fit version 2) by _make_kruninj5.py; the docstring below is the
old one, kept for the specification; the changes are listed in NOTE.md.  Switches by environment variables
(OTUS_SMOKE=1, OTUS_NZERO, OTUS_NPER, OTUS_MAXROSTER, OTUS_NKB, OTUS_OUT) because the fit library reads sys.argv[1] at import.

Label: probe, sandbox; my check (Sonnet subagent for Fable).  Nothing here may be quoted in the paper.
Record of the previous run: probes/2026-11-29_fit_library/kinject3.json (kruninj3.py, fit version 1).
Protocol (task_book/OTUS_PROJECT_DATA_STAGE_INJECTION_PROTOCOL_V2_2026-11-30.md) and criteria and lines are
UNCHANGED; only the likelihood and the baseline are fit version 2.

Pseudo-experiment (carried over from kinject.pull_one / kruninj2 / kruninj3):
  truth     x_t = kbase2.json par + delta (delta: one roster parameter, size kbase2.json injection_sizes, sign +-);
  draw      "aligned toy": control bins N(mu, sd^2) clipped at 0, mu = fc N_c + (k0 + k1 xc) sc and sd = the pass-two
            denominator fit version 2 uses at the truth (KB.sd_of with rho_c, i.e. sqrt(max(mu,1) + rho_c k^2 sc));
            the four window numbers of each cell N(prediction at x_t, C4) with C4 the 4 x 4 window covariance fit
            version 2 freezes at x_t (template count noise, measured charge variance, the model terms of D3), drawn
            with the same Cholesky factor the fit whitens with (the draw's covariance IS the whitener's);
  fit       the calibration likelihood: production rows minus the 12 theta prior rows minus the 13 tail rows (the
            delta_c yield rows stay); start theta = 0 with the truth's yields/backgrounds; whiteners frozen at the
            start; pass 1 (Neyman denominators), pass 2 (denominators frozen at the pass-one solution); the
            whiteners (and the model terms) refrozen at the solution for the errors (kinject.pull_one does this
            with stats(.., True)); tolerance 1e-4 (production's TOL; kinject used 1e-2);
  pull      (theta_hat - x_t[:12]) / sigma.
Departure from "everything as production": the measured charge variance of the model (kcharge TABLE) is measured
once on the real data at the baseline truth and held fixed (a pseudo-experiment has no <qv^2> to measure); the
model terms (derivative noise, theta^2-weighted) are rebuilt at each freeze point.  The real data are restored
after every pseudo-experiment.

Criteria (frozen; copied from kruninj3): e = N pbar^T R^-1 pbar on the 200 zero-injection pulls <= 29.8; per roster
parameter, 200 pulls: |mean| <= 0.30, |signed mean| <= 0.30, 108..163 inside +-1, >= 175 inside +-1.96.  The pooled
count of the 2,400 zero-injection pulls inside +-1 (band 1,541..1,734) is reported, not judged.  The verdict is
given twice: all five roster entries, and the three without eps_g0, eps_g1 (ruling of 2026-12-01).
Seeds: zero 20261510 + i; group g of roster entry k, pseudo-experiment j: 20261511 + 10000 k + 100 g + j;
smoke 881000 + i (no overlap).

KNOWN ANSWERS (written before the run; a failure stops the run):
  KA  noise switched off: zero injection returns the truth (every |pull| < 1e-3); with one injected parameter
      (kappa_g0 +, eps_g1 -) the fit returns the injected value (|pull| < 1e-3 for all twelve, injected one included).
  KB  2000 draws at the truth: the empirical variance of each of the 52 window numbers vs diag(C4) and of every
      unclipped control bin (mu >= 4 sd) vs sd^2, all within 0.85..1.15; and the fit's own whitened rows (control
      and window) have variance within 0.85..1.15 and the 4 window rows of a cell are uncorrelated (|corr| < 0.15).
  KC  rows of the calibration likelihood = production rows - 12 - 13; the production fit through this code path
      (fitv2.fit from kjoint.json's solution) gives chi2 = kbase2.json chi2 (567.5337, fixed-point baseline) to 1e-2.
PREDICTIONS (probability):
  R1 (0.75) e <= 29.8 (the previous protocol gave 6.8 .. 9.3, the bootstrap null mean 12.0, sd 5.0).
  R2 (0.55) all five roster entries pass all four lines; (0.65) the three non-eps entries pass.
  R3 (0.60) the twelve zero-injection pull widths lie in 0.88..1.12.
  R4 (0.70) the largest |zero-injection mean| among the twelve is at most 0.15.
  R5 (0.80) the pooled zero-injection count lies in 1,541..1,734.
  R6 (0.70) fewer than 2 per cent of the pseudo-experiments fail to converge (last step > 1e-3 sigma or 40 iterations).
  R7 (0.50) the real run takes between 600 and 3000 s.
usage: python -B kruninj4.py --out kinject4.json            (real run)
       python -B kruninj4.py --smoke --out _smoke.json      (smoke; ka/kb/kc and a dozen pseudo-experiments)
"""
import argparse
import json
import os
import sys
import time
import traceback

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
FV4 = os.path.dirname(HERE)
sys.path.insert(0, FV4)
import fitv4 as F  # noqa: E402

KBASE4 = os.path.join(FV4, "kbase4.json")
KB4 = F.configure_from(KBASE4)   # before anything else of the library is used

KF, KB, KC, K1, MC, R, RES = F.KF, F.KB, F.KC, F.K1, F.MC, F.R, F.RES
L = KF.L
SIGNS = (1, -1, 1, -1)
LINE_E = 29.8
KB_ORIG_R_OF = KB.r_of


# ----------------------------------------------------------------------------- the calibration likelihood
NOYIELD = {"on": False}
CS_IDX = [2, 3, 8, 9]
CENTRE = {"c": None}   # None: centre = truth (set per pseudo-experiment)
TRUTH_CS = {"t": None}


def r_of_cal(x, ctx):
    """Production residuals minus the twelve theta rows and the per-cell tail rows (protocol v2, D-d and D-e)."""
    out = []
    for res in RES:
        b = ctx[res]
        r = KF.residuals(KB.block_par(x, res), res, b["recs"], b["data"], b["base"], b["der"], b["S"], b["N_m0"],
                         b["C4"], None, ctx["sd"][res] if ctx["sd"] else None, with_prior=False)
        keep, off = [], 0
        for rec in b["recs"]:
            nb = len(rec["xc"])
            keep.append(r[off:off + nb + 4])
            off += nb + 5
        out.append(np.concatenate(keep + ([] if NOYIELD["on"] else [r[off:]])))
    P = np.asarray(F.PRIOR, float)[CS_IDX]
    cen = CENTRE["c"] if CENTRE["c"] is not None else TRUTH_CS["t"]
    out.append((np.asarray(x, float)[CS_IDX] - cen) / P)
    return np.concatenate(out)


def use_calibration(on):
    KB.r_of = r_of_cal if on else KB_ORIG_R_OF


def freeze_toy(ctx, x):
    """fitv2.freeze without the measurement of the charge variance (KC.TABLE is kept): model terms at x, whiteners at x."""
    for k, c in enumerate(KF.CELLS[RES[1]]):
        MC.MTAB[id(ctx[RES[1]]["recs"][k])] = MC.model_cov(c, x[:12], ("sampling", "derivative", "weight"))
    for k, c in enumerate(KF.CELLS[RES[0]]):
        MC.MTAB[id(ctx[RES[0]]["recs"][k])] = R.z_cov(c, x[:12])
    MC.SW["model"] = True
    KC.MODE["on"] = True
    KB.refreeze(x, ctx)


# ----------------------------------------------------------------------------- the aligned draw
def draw(ctx, x_t, rng, noise=True):
    """Pseudo-data at x_t; ctx's whiteners are refrozen at x_t first (they are the draw's covariance)."""
    freeze_toy(ctx, x_t)
    sd = KB.sd_of(x_t, ctx)
    data, mu_c_all, mu4_all = {}, {}, {}
    for res in RES:
        b = ctx[res]
        theta, Lr, per = KF.unpack(KB.block_par(x_t, res), res)
        fw, mean, var, chg, M = KF.model_moments(theta, res, b["base"], b["der"], b["S"])
        out = {}
        for k, (c, rec) in enumerate(zip(KF.CELLS[res], b["recs"])):
            N_m, N_c, k0, k1 = per[c]
            N_mw = fw[c] * N_m
            kv = k0 + k1 * rec["xc"]
            mu_c = np.clip(rec["fc"] * N_c + kv * rec["sc"], 0, None)
            z = rng.normal(size=mu_c.size) if noise else 0.0
            out[c] = {"dc": np.clip(mu_c + sd[res][k] * z, 0, None)}
            p4 = L.predict(rec, N_mw, mean[c], var[c], chg[c], k0, k1, m_res=KF.MRES[res])
            pred_w = N_mw + k0 * float(rec["sw"].sum()) + k1 * float((rec["xw"] * rec["sw"]).sum())
            mu4 = np.array([pred_w, p4["mean"], p4["var"], p4["charge"]])
            z4 = rng.normal(size=4) if noise else np.zeros(4)
            d4 = mu4 + b["C4"][k] @ z4
            out[c]["n_tot"] = float(d4[0])
            out[c]["mom"] = d4[1:]
            mu_c_all[(res, k)], mu4_all[(res, k)] = mu_c, mu4
        data[res] = out
    return data, sd, mu_c_all, mu4_all


# ----------------------------------------------------------------------------- one pseudo-experiment
def pe(ctx, x_t, rng, noise=True, seed=None):
    real = {res: ctx[res]["data"] for res in RES}
    try:
        P = np.asarray(F.PRIOR, float)[CS_IDX]
        TRUTH_CS["t"] = np.asarray(x_t, float)[CS_IDX]
        if noise:
            assert seed is not None
            CENTRE["c"] = TRUTH_CS["t"] + P * np.random.default_rng(seed + 5000000).normal(size=4)
        else:
            CENTRE["c"] = None
        data, _, _, _ = draw(ctx, x_t, rng, noise)
        for res in RES:
            b = ctx[res]
            b["data"] = data[res]
            b["N_m0"] = {c: float(KB.block_par(x_t, res)[12 + 4 * k]) for k, c in enumerate(KF.CELLS[res])}
        x0 = np.array(x_t, float)
        x0[:12] = 0.0
        ctx["sd"] = None
        freeze_toy(ctx, x0)
        x1, h1, it1, mv1, c1 = KB.gn(x0, ctx, tol=K1.TOL)
        ctx["sd"] = KB.sd_of(x1, ctx)
        x2, h2, it2, mv2, c2 = KB.gn(x1, ctx, tol=K1.TOL)
        freeze_toy(ctx, x2)
        st = KB.stats(x2, ctx, False)
        th, sg = x2[:12], st["sigma"][:12]
        return {"theta": th.tolist(), "sigma": sg.tolist(), "pull": ((th - x_t[:12]) / np.maximum(sg, 1e-300)).tolist(),
                "chi2": st["chi2"], "ndf": st["ndf"], "iters": [int(it1), int(it2)], "last_move": [mv1, mv2],
                "ok": bool(it1 < 40 and it2 < 40 and mv2 < 1e-3),
                "far": bool(np.any(np.abs(th - x_t[:12])[[2, 3, 8, 9]] > 3.0 * np.asarray(F.PRIOR, float)[[2, 3, 8, 9]])),
                "far_which": [int(j) for j in (2, 3, 8, 9) if abs(th[j] - x_t[j]) > 3.0 * float(F.PRIOR[j])]}
    finally:
        CENTRE["c"] = None
        for res in RES:
            ctx[res]["data"] = real[res]
        ctx["sd"] = None


# ----------------------------------------------------------------------------- known answers
def known_answers(ctx, x_truth, kj_par, sizes, n_kb=2000):
    """kj_par: the vector the production fit is started from (here kbase4.json par itself)."""
    out = {}
    names = list(KF.NAMES)
    # KC: rows, and the production fit through this code path
    use_calibration(False)
    F.freeze(ctx, x_truth)
    ctx["sd"] = None
    n_prod = int(KB_ORIG_R_OF(x_truth, ctx).size)
    use_calibration(True)
    n_cal = int(r_of_cal(x_truth, ctx).size)
    ncell = sum(len(KF.CELLS[r]) for r in RES)
    use_calibration(False)
    t0 = time.time()
    o, _ = F.fit(np.array(kj_par, float), ctx=ctx)
    base = json.load(open(KBASE4, encoding="utf-8"))
    out["KC"] = {"rows_production": n_prod, "rows_calibration": n_cal, "ncell": ncell,
                 "rows_ok": bool(n_cal == n_prod - 12 - ncell + 4), "chi2_fit": o["chi2"], "chi2_kbase4": base["chi2"],
                 "chi2_diff": o["chi2"] - base["chi2"], "chi2_ok": bool(abs(o["chi2"] - base["chi2"]) < 1e-2),
                 "theta_max_dsigma": float(np.max(np.abs(o["theta"] - np.array(base["theta"])) / np.array(base["sigma"][:12]))),
                 "seconds": time.time() - t0}
    out["KC"]["pass"] = bool(out["KC"]["rows_ok"] and out["KC"]["chi2_ok"])
    print("KC rows %d -> %d (ncell %d) ok %s;  chi2 %.6f vs %.6f diff %+.2e  (%.0f s)  %s"
          % (n_prod, n_cal, ncell, out["KC"]["rows_ok"], o["chi2"], base["chi2"], out["KC"]["chi2_diff"],
             out["KC"]["seconds"], "pass" if out["KC"]["pass"] else "FAIL"), flush=True)
    # the charge-variance table at the truth, on the real data
    ctx["sd"] = None
    F.freeze(ctx, x_truth)
    use_calibration(True)

    # KA: noise off.  KA-a (gates): the 13 yield-prior rows also left out; KA-b (reported): protocol likelihood
    def run_ka(tag):
        ka = {}
        rng = np.random.default_rng(1)
        r0 = pe(ctx, x_truth, rng, noise=False)
        ka["zero"] = {"max_abs_pull": float(np.max(np.abs(r0["pull"]))), "iters": r0["iters"], "ok": r0["ok"]}
        for nm, sg in (("kappa_g0", +1), ("eps_g1", -1)):
            k = names.index(nm)
            delta = np.zeros(12)
            delta[k] = sg * sizes[k]
            x_t = np.array(x_truth, float)
            x_t[:12] += delta
            r1 = pe(ctx, x_t, rng, noise=False)
            ka[nm] = {"max_abs_pull": float(np.max(np.abs(r1["pull"]))), "injected_pull": float(r1["pull"][k]),
                      "recovered_over_injected": float((r1["theta"][k] - x_truth[k]) / delta[k]), "iters": r1["iters"]}
        ka["pass"] = bool(all(v["max_abs_pull"] < 1e-3 for k, v in ka.items() if k != "pass"))
        print("KA-%s noise off: zero max|pull| %.2e; kappa_g0+ %.2e (recovered/injected %.6f); eps_g1- %.2e (%.6f)  %s"
              % (tag, ka["zero"]["max_abs_pull"], ka["kappa_g0"]["max_abs_pull"], ka["kappa_g0"]["recovered_over_injected"],
                 ka["eps_g1"]["max_abs_pull"], ka["eps_g1"]["recovered_over_injected"], "pass" if ka["pass"] else "FAIL"),
              flush=True)
        return ka

    NOYIELD["on"] = True
    out["KA_a"] = run_ka("a (yield rows left out; gates)")
    NOYIELD["on"] = False
    out["KA_b"] = run_ka("b (protocol likelihood; reported only)")
    out["KA"] = out["KA_a"]

    # KB: variances of the draws, raw and as the fit's whitened rows
    rng = np.random.default_rng(2)
    raw_c, raw_w, whit_c, whit_w = {}, {}, {}, {}
    n = 0
    cl = {}
    ctx["sd"] = None
    real = {res: ctx[res]["data"] for res in RES}
    freeze_toy(ctx, x_truth)
    sd_t = KB.sd_of(x_truth, ctx)
    C4m = {}
    for res in RES:
        for k, Lh in enumerate(ctx[res]["C4"]):
            C4m[(res, k)] = Lh @ Lh.T
    acc = {}
    for i in range(n_kb):
        data, _, mu_c, mu4 = draw(ctx, x_truth, rng)
        for res in RES:
            for k, c in enumerate(KF.CELLS[res]):
                d = data[res][c]
                acc.setdefault((res, k, "c"), []).append(d["dc"] - mu_c[(res, k)])
                acc.setdefault((res, k, "w"), []).append(np.array([d["n_tot"], *d["mom"]]) - mu4[(res, k)])
        # the fit's own whitened rows
        for res in RES:
            ctx[res]["data"] = data[res]
        ctx["sd"] = sd_t
        r = r_of_cal(x_truth, ctx)
        acc.setdefault("rows", []).append(r)
        ctx["sd"] = None
        for res in RES:
            ctx[res]["data"] = real[res]
    ctx["sd"] = None
    worst_w, worst_c, nclip, ncheck = [], [], 0, 0
    for res in RES:
        for k, c in enumerate(KF.CELLS[res]):
            w = np.array(acc[(res, k, "w")])
            v = w.var(axis=0, ddof=1) / np.diag(C4m[(res, k)])
            worst_w.append(v)
            cc = np.array(acc[(res, k, "c")])
            # unclipped bins: mu >= 4 sd
            mu_c = mu_c_k = None
    # recompute mu and sd per bin for the control check
    data, _, mu_c, mu4 = draw(ctx, x_truth, np.random.default_rng(3))
    for res in RES:
        for k, c in enumerate(KF.CELLS[res]):
            cc = np.array(acc[(res, k, "c")])
            ok = mu_c[(res, k)] >= 4.0 * sd_t[res][k]
            nclip += int((~ok).sum())
            ncheck += int(ok.sum())
            if ok.any():
                worst_c.append(cc[:, ok].var(axis=0, ddof=1) / sd_t[res][k][ok] ** 2)
    worst_w = np.concatenate(worst_w)
    worst_c = np.concatenate(worst_c)
    # fit rows: control rows are those inside each cell block, window rows next four; yield rows constant
    Rm = np.array(acc["rows"])
    pos, whit_c_v, whit_w_v, corr_max = 0, [], [], 0.0
    for res in RES:
        for k, c in enumerate(KF.CELLS[res]):
            nb = len(ctx[res]["recs"][k]["xc"])
            blk_c = Rm[:, pos:pos + nb]
            blk_w = Rm[:, pos + nb:pos + nb + 4]
            ok = mu_c[(res, k)] >= 4.0 * sd_t[res][k]
            if ok.any():
                whit_c_v.append(blk_c[:, ok].var(axis=0, ddof=1))
            whit_w_v.append(blk_w.var(axis=0, ddof=1))
            cm = np.corrcoef(blk_w.T)
            corr_max = max(corr_max, float(np.max(np.abs(cm - np.eye(4)))))
            pos += nb + 4
        pos += len(KF.CELLS[res])
    whit_c_v, whit_w_v = np.concatenate(whit_c_v), np.concatenate(whit_w_v)
    inb = lambda v: bool(np.all((v > 0.85) & (v < 1.15)))
    out["KB"] = {"n_draws": n_kb, "raw_window_var_ratio_range": [float(worst_w.min()), float(worst_w.max())],
                 "raw_control_var_ratio_range": [float(worst_c.min()), float(worst_c.max())],
                 "n_control_bins_checked": int(ncheck), "n_control_bins_clipped_skipped": int(nclip),
                 "fit_rows_control_var_range": [float(whit_c_v.min()), float(whit_c_v.max())],
                 "fit_rows_window_var_range": [float(whit_w_v.min()), float(whit_w_v.max())],
                 "fit_window_max_offdiag_corr": corr_max,
                 "pass": bool(inb(worst_w) and inb(worst_c) and inb(whit_c_v) and inb(whit_w_v) and corr_max < 0.15)}
    print("KB raw window var ratio %.3f..%.3f; raw control %.3f..%.3f (%d bins, %d skipped as clipped); "
          "fit rows control %.3f..%.3f window %.3f..%.3f, max window off-diagonal corr %.3f  %s"
          % (*out["KB"]["raw_window_var_ratio_range"], *out["KB"]["raw_control_var_ratio_range"], ncheck, nclip,
             *out["KB"]["fit_rows_control_var_range"], *out["KB"]["fit_rows_window_var_range"], corr_max,
             "pass" if out["KB"]["pass"] else "FAIL"), flush=True)
    out["pass"] = bool(out["KA_a"]["pass"] and out["KB"]["pass"] and out["KC"]["pass"])
    return out


# ----------------------------------------------------------------------------- criteria
def analyse(out, names, roster, nzero, nper):
    p0 = np.array(out["zero"]["pulls"])
    pbar = p0.mean(axis=0)
    e = float(p0.shape[0] * pbar @ np.linalg.inv(np.corrcoef(p0.T)) @ pbar) if p0.shape[0] > 13 else float("nan")
    out["zero"].update({"e": e, "line_e": LINE_E, "pull_mean": pbar.tolist(),
                        "pull_width": p0.std(axis=0, ddof=1).tolist(),
                        "in1": [int((np.abs(p0[:, k]) <= 1).sum()) for k in range(12)],
                        "in196": [int((np.abs(p0[:, k]) <= 1.96).sum()) for k in range(12)],
                        "combined_in1": int((np.abs(p0) <= 1).sum()), "combined_n": int(p0.size)})
    sk = (((p0 - pbar) ** 3).mean(axis=0) / p0.std(axis=0, ddof=0) ** 3)
    out["zero"]["skewness"] = sk.tolist()
    out["zero"]["n_far"] = int(sum(out["zero"].get("far", [])))
    out["far_injected"] = {nm: int(sum(g["n_far"] for g in out["groups"] if g["name"] == nm)) for nm in roster}
    out["far_injected_total"] = int(sum(g["n_far"] for g in out["groups"]))
    crit = []
    n = 4 * nper
    for nm in roster:
        k = names.index(nm)
        gs = [g for g in out["groups"] if g["name"] == nm]
        if len(gs) < 4:
            continue
        allp = np.concatenate([np.array(g["pulls"])[:, k] for g in gs])
        signed = np.concatenate([[g["sign"]] * len(g["pulls"]) for g in gs]) * allp
        row = {"name": nm, "n": int(allp.size), "mean": float(allp.mean()), "signed_mean": float(signed.mean()),
               "width": float(allp.std(ddof=1)), "in1": int(np.sum(np.abs(allp) <= 1.0)),
               "in196": int(np.sum(np.abs(allp) <= 1.96))}
        row["lines"] = {"mean": abs(row["mean"]) <= 0.30, "signed_mean": abs(row["signed_mean"]) <= 0.30,
                        "in1": 108 * n / 200 <= row["in1"] <= 163 * n / 200, "in196": row["in196"] >= 175 * n / 200}
        row["pass"] = bool(all(row["lines"].values()))
        crit.append(row)
        print("  crit %-9s n %d mean %+.3f signed %+.3f width %.2f |p|<=1 %d |p|<=1.96 %d  %s"
              % (nm, row["n"], row["mean"], row["signed_mean"], row["width"], row["in1"], row["in196"],
                 "pass" if row["pass"] else "FAIL"), flush=True)
    out["criterion1"] = crit
    noneps = [r for r in crit if not r["name"].startswith("eps")]
    out["verdict"] = {"e_pass": bool(e <= LINE_E),
                      "criterion1_all_roster_pass": bool(len(crit) == len(roster) and all(r["pass"] for r in crit)),
                      "criterion1_without_eps_pass": bool(noneps and all(r["pass"] for r in noneps)),
                      "roster_judged_all": [r["name"] for r in crit], "roster_judged_without_eps": [r["name"] for r in noneps]}
    out["verdict"]["overall_all_five"] = bool(out["verdict"]["e_pass"] and out["verdict"]["criterion1_all_roster_pass"])
    out["verdict"]["overall_without_eps"] = bool(out["verdict"]["e_pass"] and out["verdict"]["criterion1_without_eps_pass"])


def main():
    ev = os.environ.get
    a = argparse.Namespace(nzero=int(ev("OTUS_NZERO", "200")), nper=int(ev("OTUS_NPER", "50")),
                           max_roster=int(ev("OTUS_MAXROSTER", "99")), smoke=ev("OTUS_SMOKE", "") == "1",
                           skip_known=ev("OTUS_SKIPKNOWN", "") == "1", n_kb=int(ev("OTUS_NKB", "2000")),
                           out=ev("OTUS_OUT", "kinject6a.json"))
    t0 = time.time()
    kb2 = KB4
    x_truth = np.array(kb2["par"], float)
    kj = {"par": x_truth.tolist()}
    # kbase4.json stores no injection_sizes: the rule of kbase3.py / kbase2.py, min(3 sigma, half the prior width)
    sizes = np.minimum(3.0 * np.array(kb2["sigma"][:12], float), 0.5 * np.asarray(F.PRIOR, float))
    roster = list(kb2["roster"])[:a.max_roster]
    names = list(KF.NAMES)
    seed_zero = 880900 if a.smoke else 20261810
    print("probe, sandbox; fit version 4 (kbase4.json, Vq); roster %s" % roster, flush=True)
    print("sizes: " + " ".join("%s %.4e" % (nm, sizes[names.index(nm)]) for nm in roster), flush=True)
    ctx = F.new_context()
    TRUTH_CS["t"] = x_truth[CS_IDX]
    out = {"label": "variant A: prior rows of c, s kept as auxiliary measurements; not protocol v2 (probe, sandbox; fit version 4, Vq)", "names": names, "roster": roster, "size": {
        nm: float(sizes[names.index(nm)]) for nm in names}, "nzero": a.nzero, "nper": a.nper, "smoke": a.smoke,
        "seed_zero": seed_zero, "groups": [], "zero": {"seed0": seed_zero, "pulls": []}}
    if not a.skip_known:
        out["known_answers"] = known_answers(ctx, x_truth, kj["par"], sizes, a.n_kb)
        json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
        if not out["known_answers"]["pass"]:
            print("KNOWN ANSWER FAILED: stop.", flush=True)
            return
    else:
        F.freeze(ctx, x_truth)
        use_calibration(True)
    use_calibration(True)
    fails, nonconv, allpe = 0, 0, 0
    chi0 = []
    for i in range(a.nzero):
        try:
            r = pe(ctx, x_truth, np.random.default_rng(seed_zero + i), seed=seed_zero + i)
            out["zero"]["pulls"].append(r["pull"])
            out["zero"].setdefault("far", []).append(r["far"])
            chi0.append(r["chi2"] / r["ndf"])
            nonconv += int(not r["ok"])
        except Exception:
            fails += 1
            traceback.print_exc()
        allpe += 1
        if (i + 1) % 25 == 0:
            print("  zero %d/%d  %.0f s" % (i + 1, a.nzero, time.time() - t0), flush=True)
    p0 = np.array(out["zero"]["pulls"])
    out["zero"]["chi2_ndf_median"] = float(np.median(chi0)) if chi0 else None
    print("zero: mean  " + " ".join("%+.2f" % v for v in p0.mean(axis=0)), flush=True)
    print("zero: width " + " ".join("%.2f" % v for v in p0.std(axis=0, ddof=1)), flush=True)
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
    for ik, nm in enumerate(roster):
        k = names.index(nm)
        for g in range(4):
            seed = 20261811 + 10000 * ik + 100 * g
            if a.smoke:
                seed = 881400 + 100 * ik + 10 * g
            delta = np.zeros(12)
            delta[k] = SIGNS[g] * sizes[k]
            x_t = np.array(x_truth, float)
            x_t[:12] += delta
            pulls, fars = [], []
            for j in range(a.nper):
                try:
                    r = pe(ctx, x_t, np.random.default_rng(seed + j), seed=seed + j)
                    pulls.append(r["pull"])
                    fars.append(r["far"])
                    nonconv += int(not r["ok"])
                except Exception:
                    fails += 1
                    traceback.print_exc()
                allpe += 1
            sp = np.array(pulls)[:, k] if pulls else np.array([np.nan])
            out["groups"].append({"name": nm, "index": k, "sign": SIGNS[g], "size": float(delta[k]), "seed0": seed,
                                  "pulls": pulls, "far": fars, "n_far": int(sum(fars)), "self_mean": float(sp.mean())})
            json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
            print("  %-9s sign %+d  self mean %+.3f  (%.0f s)" % (nm, SIGNS[g], sp.mean(), time.time() - t0), flush=True)
    out["failures"] = fails
    out["nonconverged"] = nonconv
    out["n_pe"] = allpe
    if p0.shape[0] > 13 or a.smoke:
        analyse(out, names, roster, a.nzero, a.nper)
        z = out["zero"]
        print("zero: e = %.2f against %.1f; pooled in +-1: %d of %d (band 1541..1734, reported not judged); "
              "chi2/ndf median %.3f" % (z["e"], LINE_E, z["combined_in1"], z["combined_n"], z["chi2_ndf_median"]), flush=True)
        print("zero in1 " + " ".join(str(v) for v in z["in1"]) + " | in196 " + " ".join(str(v) for v in z["in196"]), flush=True)
    out["seconds"] = time.time() - t0
    med = float(np.median(chi0)) if chi0 else None
    gate_ok = bool(nonconv <= 1 and med is not None and 0.80 <= med <= 1.10)
    out["smoke_gate"] = {"nonconverged": nonconv, "n_pe": allpe, "chi2_ndf_median_zero": med, "seconds_per_pe": out["seconds"] / max(allpe, 1), "holds": gate_ok}
    print("SMOKE GATE (nonconverged <= 1, zero-injection chi2/ndf median in 0.80..1.10): nonconverged %d of %d, median %s, %.2f s/pe  %s" % (nonconv, allpe, med, out["seconds"] / max(allpe, 1), "holds" if gate_ok else "DOES NOT HOLD"), flush=True)
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
    print("failures %d, non-converged %d of %d; verdict %s; %.0f s" % (fails, nonconv, allpe, out.get("verdict"), out["seconds"]),
          flush=True)


if __name__ == "__main__":
    main()
