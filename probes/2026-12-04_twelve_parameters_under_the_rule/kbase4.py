# -*- coding: utf-8 -*-
"""The twelve-parameter fit under the rule: a ladder from the baseline kbase3 to the new one (probe; CPU).

Label: probe; my check (Fable).  Sandbox; numbers not to be quoted.
Ziqing 2026-12-03: "挪，丢掉挪不了的" (the J/psi data: phi moved to the decay point, pairs that cannot be moved
dropped); 2026-12-04: "写进，力臂固定" (the stored direction follows the momentum error) and "做完接着做十二参数那一边".
One configuration per process (env TP_FIT), each written to kbase4_<name>.json:

  name  J/psi data            same-sign      model share f_J   J/psi table          Z table     what the step adds
  V0    all pairs             all            old               2026-12-03           2026-12-03  nothing: gives back kbase3
  Va    under the rule        all            old               2026-12-03           2026-12-03  the rule on the data
  Vb    under the rule        all            old               + pass weight        2026-12-03  the pairs the model loses
  Vc    under the rule        all            old               + pass + term        + term      the direction term
  Vd    under the rule        all            new model's       + pass + term        + term      the share from the same model
  Vt    under the rule        all            old               + term (no pass)     + term      the term without the pass weight
  Ve    under the rule        all            that model's      + pass + term + D    + term      the signed opening angle in the data's proportion
  Ve2   under the rule        all            as Ve             the same, two bins   + term      control: one factor per charge ordering
  Ves   under the rule        all            as Ve             as Ve, symmetric map + term      control: the pass map without a charge asymmetry
  Vk    under the rule        kept           as Ve             as Ve                + term      the other same-sign template
  Vf    under the rule        all            that model's      as Ve, re-expanded   re-expanded the tables expanded at theta_ref' (Ve's a, kappa, d,
                                                               at theta_ref'        at theta_ref' eps; c, s kept); the table in D from the bands
                                                                                                scaled to the window mass, the model at theta_ref',
                                                                                                B from the layer with Ve's share.  The candidate.
  Vfu   as Vf                 all            as Vf             as Vf, the table     as Vf       control: the opening-angle table from the bands as
                                                               from unscaled bands              they are (the first table, the one Ve used)
(Ve, Ve2, Ves were added on 2026-12-04 after the first five rungs had been run: tp_ordering.py found that the model
with the pass weight keeps 1 to 19 percent fewer pairs per cell than the data's signal, because before the drop the
data already hold more pairs of the ordering D >= 0 than the model's one half.  Vk was moved onto Ve's model.
Predictions for them, written before they were run:
  PF9  (0.6)  Ve against Vd: kappa_g0 moves by less than 1 of Vd's errors, kappa_g1 by -0.5 to -3 (the table
              raises the model's variance by 0.1 to 0.3 percent in the cells |eta| < 1.2 and 0.8 to 1.9 percent beyond).
  PF10 (0.6)  Ve2 against Ve: no theta moves by more than 0.5 of Ve's errors (two bins carry most of the table).
  PF11 (0.6)  Ves against Ve: the J/psi charge rows' sum of squares falls by more than 5, and no theta other than
              d_g0, d_g1, eps_g0, eps_g1 moves by more than 0.5 of Ve's errors.)
(Vg<k>, k = 3, 4, ...: the tables re-expanded at the FULL solution of the fit before (c and s included): the layer
layer_all_r<k>, the tables tables_J_mix_ref<k>, tables_Z_term_ref<k>.  Added 2026-12-04 after the closure of Ve:
with c, s put back to the expansion point every entry closes to 0.55 data errors, with c, s where the fit put them
the Z variance is off by up to 12.3.  The four respond at second order to the phi-summed statistics, so one linear
table holds only near its expansion point; moving the point to the solution and fitting again is Gauss-Newton on
the exact model.  Rule, written before the first such fit: a fit is self-consistent when its closure as it is has
every mean and variance entry of both resonances within 0.3 data errors (the line of 2026-12-03); at most two
further expansions (k = 3, 4) are run.  Predictions:
  PG1 (0.5)  Vg3's closure as it is holds in every J/psi entry.
  PG2 (0.4)  Vg4's closure as it is holds in every Z entry (the iteration converges within two steps).
  PG3 (0.6)  between Vg3 and Vg4 the eight parameters a, kappa, d, eps move by less than 0.3 of Vg3's errors.
env TP_HOLD_CS=1 (output name + "h"): control, the model is evaluated with c, s at the expansion point whatever the
fit's c, s are (they then have no lever and return to the prior); it measures what the four do to the other eight.
  PH1 (0.6)  Vfh against Vf: none of a, kappa, d, eps moves by more than 0.5 of Vf's errors.
  PH2 (0.6)  Vfh: chi2 is above Vf's by more than 10 (the four soak up the Z variance rows).)
(Vz, Vq: added 2026-12-04 after Vg3, Vg4 had not become self-consistent (closure as it is 8.83 and 2.37 data errors;
c_g1 crossed zero between Vf and Vg3 and the tangent changed sign).  The tables are expanded at theta_ref_cs0.json:
Vf's a, kappa, d, eps and c = s = 0 (layer_all_cs0, tables_J_mix_cs0, tables_Z_term_cs0).
  Vz    the linear tables alone: at c = s = 0 their c, s derivatives are the true first-order terms
  Vzh   (TP_HOLD_CS=1) c = s = 0 exactly: the frozen family without its four harmonic parameters
  Vq    the tables plus the quadratic form 1/2 v^T H v in v = (c_g0, s_g0, c_g1, s_g1) (tp_build.py, TP_WHAT=quad;
        fitv4.install_quadratic): the model is then exact to second order in the four, wherever the fit puts them
env TP_START=<a kbase4_*.json>: the start takes that fit's theta instead of kbase3's; TP_TAG: a suffix of the name.
Rule, written before these fits: if the form passes its check KQ3 and the Vq fit of lowest chi2 is self-consistent
(closure as it is within 0.3 data errors in every mean and variance entry), that fit becomes kbase4.json and Vf is
kept as kbase4_Vf.json; the systematic table and the injection test (started on Vf) are rerun on it if any of a,
kappa, d, eps moved by more than 0.5 of Vf's errors, otherwise they stand with a note.
Predictions, written before the tables at c = s = 0 were read:
  PQ1 (0.6)  Vzh: the five Z variance rows' sum of squares is above 12 (Vf 4.6; Vfh, with the first point's c, s,
             10.0): without any harmonic amplitude the Z misses width.
  PQ2 (0.6)  Vzh against Vf: kappa_g0 moves by +0.5 to +2.5 of Vf's errors (kappa is raised to give the Z width).
  PQ3 (0.6)  Vz against Vzh: none of a, kappa, d, eps differs by more than 0.3 of Vf's errors (at c = s = 0 the
             four have almost no first-order lever).
  PQ5 (0.6)  Vq (default start): its closure as it is holds; the fit is self-consistent.
  PQ6 (0.5)  Vq: chi2 below Vzh's by more than 6, and the amplitude sqrt(c^2 + s^2) of the group |eta| < 1.2
             between 3e-3 and 6e-3 (the Z variance rows pay the prior for the amplitude).
  PQ7 (0.5)  Vq against Vf: none of a, kappa, d, eps moves by more than 1.0 of Vf's errors.
  PQ8 (0.5)  Vq started from Vg3's and from Vg4's theta ends within 3 of the default start's chi2 with a, kappa, d,
             eps within 0.3 errors, and for at least one start the phase atan2(s_g1, c_g1) differs from the default
             start's by more than 60 degrees (the rows fix amplitudes, not phases).)
(Vf, Vfu were added on 2026-12-04 after Ve had been run (kappa_g0 = 0.1008 against the tables' expansion point
0.1432).  Predictions, written before the tables were built:
  PF12 (0.6)  Vf against Ve: kappa_g0 moves by -0.05 to -0.5 of Ve's errors (the linear table expanded at 0.143
              reads the variance at 0.101 low by (delta kappa)^2 / (1 + kappa)^2 = 0.14 percent of its resolution
              part, so Ve's kappa_g0 is too large by about (delta kappa)^2 / (2 (1 + kappa)) = 0.0008); kappa_g1 by
              less than 0.3 in size.
  PF13 (0.6)  Vf: chi2 within 3 of Ve's.
  PF14 (0.6)  Vfu against Vf: no theta moves by more than 0.2 of Vf's errors.)
Every fit is the fixed point of the freeze cycle (fitv2.fit), started from kbase3's theta and Z block and from the
configured layer's own fit for the J/psi block.

Known answers (written before the first run, 2026-12-04):
  KF0  V0 gives back kbase3.json: no theta further than 2e-3 kbase3 errors, chi2 within 0.01 (kbase3's own K2).
  KF1  every configuration: at theta_ref the model's four numbers per cell equal the configured tables' base
       numbers exactly (0.0), and the context's window counts equal the configured cache's (0.0).
  KF2  every configuration: a refit started at the solution moves no theta by more than 2e-3 errors and chi2 by
       less than 0.01.
Predictions (2026-12-04, before the first run; probability; "errors" are kbase3's):
  PF1 (0.6)  Va: kappa_g0 moves by -0.5 to -3 errors against V0 (the signal's variance in the data falls by about
             1.4 percent in the cells |eta| < 1.2 once the smaller background share is taken out).
  PF2 (0.6)  Vb: kappa_g0 moves by a further -0.5 to -3 errors (the pass-weighted model is wider at fixed kappa).
  PF3 (0.5)  Vc against Vb (the term): kappa_g0 moves by less than 1 error and chi2 by less than 5.
  PF4 (0.5)  Vd against Vc (the model share): no theta moves by more than 1 error and chi2 by less than 10.
  PF5 (0.5)  Vd: the eight J/psi variance rows' sum of squares is below 16 (kbase3: 27.8).
  PF6 (0.6)  a_g0 and a_g1 stay within 1 error of V0 on every rung (they are fixed by the Z mean rows).
  PF7 (0.5)  Vd: the eight J/psi mean rows' sum of squares is below 12 (kbase3: 19.0).
  PF8 (0.6)  Vk against Vd (the other template): kappa_g0 moves by more than 2 of Vd's errors (the template's tilt
             changes the window background by 6 to 19 percent).
usage: env TP_FIT=<name> python -B kbase4.py
"""
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fitv4 as F  # noqa: E402

KF, RES = F.KF, F.RES
NAME = os.environ.get("TP_FIT", "V0")
HOLD = os.environ.get("TP_HOLD_CS", "") == "1"
# added 2026-12-04: TP_SOLVER=lm replaces kbase.gn by the damped solver of tp_lm.py.  The plain Gauss-Newton ended at
# its cap of 40 iterations in both passes on the quadratic-form model (the stored Vq has "iters": [40, 40]).
SOLVER = os.environ.get("TP_SOLVER", "gn")
# added 2026-12-04: TP_ZFC=<npz> takes the Z block's model shares in the control bins from the weighted model
# (fitv4.install_z_control_shares); the layer's own are from the pool without weights.
ZFC = os.environ.get("TP_ZFC", "")
H = lambda p: os.path.join(HERE, p)
CONF = {"V0": (F.OLD_LAYER, F.OLD_TABLES, F.OLD_TABLES),
        "Va": (H("layer_all"), F.OLD_TABLES, F.OLD_TABLES),
        "Vb": (H("layer_all"), H("tables_J_pass"), F.OLD_TABLES),
        "Vc": (H("layer_all"), H("tables_J_both"), H("tables_Z_term")),
        "Vd": (H("layer_all_f"), H("tables_J_both"), H("tables_Z_term")),
        "Vt": (H("layer_all"), H("tables_J_term"), H("tables_Z_term")),
        # added 2026-12-04 after tp_ordering.py (the model's two charge orderings were not in the data's proportion)
        "Ve": (H("layer_all_m"), H("tables_J_mix"), H("tables_Z_term")),
        "Ve2": (H("layer_all_m"), H("tables_J_mix2"), H("tables_Z_term")),
        "Ves": (H("layer_all_m"), H("tables_J_mixs"), H("tables_Z_term")),
        "Vk": (H("layer_kept_m"), H("tables_J_mix"), H("tables_Z_term")),
        # added 2026-12-04: the tables re-expanded near the new solution
        "Vf": (H("layer_all_r"), H("tables_J_mix_ref2"), H("tables_Z_term_ref2")),
        "Vfu": (H("layer_all_r"), H("tables_J_mix_ref2u"), H("tables_Z_term_ref2")),
        # added 2026-12-04: the tables expanded at c = s = 0; Vq adds the quadratic form in the four
        "Vz": (H("layer_all_cs0"), H("tables_J_mix_cs0"), H("tables_Z_term_cs0")),
        "Vq": (H("layer_all_cs0"), H("tables_J_mix_cs0"), H("tables_Z_term_cs0"))}
START, TAGN = os.environ.get("TP_START", ""), os.environ.get("TP_TAG", "")


def tier(v):
    return "data" if v <= 0.316 else ("prior" if v >= 0.949 else "partial")


def sig_of(J):
    return np.sqrt(np.diag(KF.scaled_cov(J.T @ J)))


def hold_cs():
    """The model evaluated with c, s at the expansion point, whatever the fit's c, s (control TP_HOLD_CS)."""
    mm, mc, zc = KF.model_moments, F.MC.model_cov, F.R.z_cov

    def held(theta):
        t = np.array(theta, float).copy()
        t[[2, 3, 8, 9]] = F.F3.THETA_REF[[2, 3, 8, 9]]
        return t

    KF.model_moments = lambda theta, *a, **k: mm(held(theta), *a, **k)
    F.MC.model_cov = lambda c, theta, parts: mc(c, held(theta), parts)
    F.R.z_cov = lambda c, theta: zc(c, held(theta))


def main():
    t0 = time.time()
    if NAME.startswith("Vg"):
        k = int(NAME[2:])
        CONF[NAME] = (H("layer_all_r%d" % k), H("tables_J_mix_ref%d" % k), H("tables_Z_term_ref%d" % k))
    layer, jdir, zdir = CONF[NAME]
    F.configure(layer, jdir, zdir)
    if NAME == "Vq":
        F.install_quadratic(H("tp_quad_cs0.json"))
    if ZFC:
        F.install_z_control_shares(H(ZFC))
    if HOLD:
        hold_cs()
    if SOLVER == "lm":
        import tp_lm
        tp_lm.install()
    kb3 = json.load(open(os.path.join(F.PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    P = F.PRIOR
    cache = np.load(os.path.join(layer, "cache.npz"))
    win = KF.BL.masks("J")[1]
    x0 = F.start(kb3["theta"], np.array(kb3["par"], float)[12:32])
    if NAME == "V0":
        x0 = np.array(kb3["par"], float)
    if START:
        x0 = F.start(json.load(open(H(START), encoding="utf-8"))["theta"], np.array(kb3["par"], float)[12:32])
    o, ctx = F.fit(x0)
    # KF1, on what the fit's context holds (the first run did this before the context existed, when the wrapped
    # library still pointed at the tables of 2026-11-29; it read 0.47 and that run is kept as *_first_run)
    k1 = 0.0
    jt = json.load(open(os.path.join(jdir, "jtc_table.json"), encoding="utf-8"))["theta0"]
    zt = json.load(open(os.path.join(zdir, "zt_theta0.json"), encoding="utf-8"))["cells"]["Z"]["moments"]
    for res, tab in ((RES[0], zt), (RES[1], jt)):
        fw, mean, var, chg, m = KF.model_moments(F.THETA_REF, res, ctx[res]["base"], ctx[res]["der"], ctx[res]["S"])
        for c in KF.CELLS[res]:
            t = tab[str(c)]
            k1 = max(k1, abs(fw[c] - t["fw"]), abs(mean[c] - t["mean"]), abs(var[c] - t["var"]), abs(chg[c] - t["charge"]))
    kc = max(abs(ctx[RES[1]]["data"][c]["n_tot"] - float(cache["os_J"][i, 0][win].sum())) for i, c in enumerate(KF.CELLS[RES[1]]))
    x, th, sg = o["par"], o["theta"], o["sigma"][:12]
    J = F.jacobian(x, ctx)
    C = KF.scaled_cov(J.T @ J)
    o3, _ = F.fit(x, ctx=ctx)
    k2 = [float(np.max(np.abs(o3["theta"] - th) / sg)), abs(o3["chi2"] - o["chi2"])]
    rho = sg / P
    Ct = C[:12, :12]
    corr = Ct / np.outer(sg, sg)
    off = np.abs(corr - np.eye(12))
    i, j = np.unravel_index(np.argmax(off), off.shape)
    lam = np.linalg.eigvalsh(Ct / np.outer(P, P))
    width = np.sqrt(np.maximum(lam, 0))
    b, n = o["rows"], o["nrow"]
    zrows = sorted(sum([v for k, v in b.items() if k.startswith("Z ") or k == "prior"], []))
    nz = 4 * len(KF.CELLS[RES[0]])
    s_z = sig_of(J[np.ix_(zrows, list(range(12 + nz)))])[:12]
    share_j = 1 - (sg / s_z) ** 2
    roster = [F.NAMES[k] for k in range(12) if share_j[k] > 0.5]
    th3, sg3 = np.array(kb3["theta"]), np.array(kb3["sigma"][:12])
    move = (th - th3) / sg3
    rows = {k: o["r"][b[k]].tolist() for k in ("Z mean", "Z variance", "Z charge", "J mean", "J variance", "J charge")}
    per = {}
    for res in RES:
        theta, Lr, pc = KF.unpack(F.KB.block_par(x, res), res)
        per[res] = {str(c): [float(v) for v in pc[c]] for c in KF.CELLS[res]}
    # the data's window numbers and their errors per cell (as kstage.py of 2026-11-29; the charge from the cache's
    # sums of qv and qv^2 over the window bins), for the closure of the tables in data errors
    dwin = {}
    for res, key in ((RES[0], "Z"), (RES[1], "J")):
        osr = cache["os_" + key]
        wm = KF.BL.masks(key)[1]
        dwin[key] = {}
        for i_cell, cell in enumerate(KF.CELLS[res]):            # names of their own: i, j above are the largest correlation's
            dd = ctx[res]["data"][cell]
            n, v = float(dd["n_tot"]), float(dd["mom"][1])
            q1, q2 = float(osr[i_cell, 5][wm].sum() / n), float(osr[i_cell, 6][wm].sum() / n)
            assert abs(float(osr[i_cell, 0][wm].sum()) - n) < 0.5, (key, cell)
            dwin[key][str(cell)] = {"n": n, "mean": float(dd["mom"][0]), "var": v, "charge": float(dd["mom"][2]), "sd_mean": float(np.sqrt(v / (n - 1.0))),
                                 "sd_var": float(v * np.sqrt(2.0 / (n - 1.0))), "sd_charge": float(np.sqrt(max(q2 - q1 * q1, 0.0) / n))}
    name = NAME + ("h" if HOLD else "") + TAGN
    print("%s  KF1 %.1e (counts %.1e)  KF2 move %.1e errors dchi2 %.1e   %.0f s" % (name, k1, kc, k2[0], k2[1], time.time() - t0))
    print("chi2 %.4f / %d (kbase3 %.4f)  cycles %d" % (o["chi2"], o["ndf"], kb3["chi2"], o["freeze_cycles"]))
    print("%-9s %13s %11s %6s %-8s %-8s %7s %7s %7s" % ("name", "theta", "sigma", "rho", "tier", "kbase3", "move", "s/s3", "shareJ"))
    for k, nm in enumerate(F.NAMES):
        print("%-9s %+13.5e %11.4e %6.3f %-8s %-8s %+7.2f %7.3f %7.3f" % (nm, th[k], sg[k], rho[k], tier(rho[k]),
              kb3["tier"][k], move[k], sg[k] / sg3[k], share_j[k]))
    for k, v in rows.items():
        print("rows %-10s %s   (ss %.1f)" % (k, " ".join("%+.1f" % u for u in v), float(np.dot(v, v))))
    print("blocks " + "  ".join("%s %.1f/%d" % (k, v[0], v[1]) for k, v in o["blocks"].items()))
    print("largest correlation %s - %s %+.3f; %d directions fixed by the data; roster %s"
          % (F.NAMES[i], F.NAMES[j], corr[i, j], int((width <= 0.316).sum()), roster))
    out = {"names": F.NAMES, "label": "probe, sandbox; the twelve-parameter fit under the rule, configuration " + name,
           "c_s_held_at_the_expansion_point": HOLD,
           "solver": SOLVER, "passes_at_the_cap": bool(SOLVER == "gn" and max(o["iters"]) >= 40),
           "solver_last_passes": (sys.modules["tp_lm"].LOG[-4:] if SOLVER == "lm" else None),
           "configuration": {"layer": layer, "J_table": jdir, "Z_table": zdir, "quadratic": F.CFG.get("quadratic"), "z_control_shares": F.CFG.get("z_control_shares")}, "theta_ref": F.THETA_REF.tolist(),
           "start": START or "kbase3",
           "chi2": o["chi2"], "nrow": n, "ndf": o["ndf"], "iters": o["iters"], "freeze_cycles": o["freeze_cycles"],
           "blocks": o["blocks"], "rows": rows, "theta": th.tolist(), "sigma": o["sigma"].tolist(), "par": x.tolist(),
           "cov": o["cov"].tolist(), "rho": rho.tolist(), "tier": [tier(v) for v in rho], "corr_theta": corr.tolist(),
           "largest_correlation": [F.NAMES[i], F.NAMES[j], float(corr[i, j])], "eigen_width_prior_units": width.tolist(),
           "n_directions_fixed_by_data": int((width <= 0.316).sum()), "share_J": share_j.tolist(), "roster": roster,
           "per_cell": per, "data_window": dwin, "vs_kbase3": {"move_over_sigma3": move.tolist(), "sigma_ratio": (sg / sg3).tolist(), "chi2_3": kb3["chi2"]},
           "known_answers": {"KF1_model": k1, "KF1_counts": kc, "KF2": k2,
                             "KF0": bool(np.max(np.abs(move)) < 2e-3 and abs(o["chi2"] - kb3["chi2"]) < 0.01) if NAME == "V0" else None},
           "wall_s": time.time() - t0}
    json.dump(out, open(os.path.join(HERE, "kbase4_%s.json" % name), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
