# -*- coding: utf-8 -*-
"""The stretch function: the driver of the fit (probe; CPU; no engine import).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
The fit alternates GPU passes (sf_points.py: exact spectra at a base point and at its finite-difference neighbours,
common random numbers) with CPU steps here (sf_fit.py: Gauss-Newton on the linearised model with a trust term).

  python -B sf_drive.py ka            KA: uniform slopes reproduce the stored spectra of 2026-12-04
  python -B sf_drive.py prep          writes sf_in_jac1.json: base = the fit with c = s = 0 and the corrected Z control
                                      shares (kbase4_Vzh_zc.json), uniform slopes 1 + kappa_g; extras: the closed
                                      world's truth, four double-step points (linearity)
  python -B sf_drive.py step N        reads sf_out_jacN.npz: prior width by leave-one-cell-out, the step of the data
                                      fit, the closed world's update; writes sf_stateN.json and sf_in_jac(N+1).json
  python -B sf_drive.py final N       writes sf_in_fin.json (exact points at the last solutions) from sf_stateN.json
Known answers and predictions: PREDICTIONS.md (written before any fit).
"""
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.stdout.reconfigure(encoding="utf-8")
import sf_fit as F  # noqa: E402
import sf_par as P  # noqa: E402

S_GRID = (0.001, 0.0075, 0.015, 0.03, 0.06, 0.125, 0.25, 0.5, 1.0, 2.0)   # the first three added after the first scan (minimum at the written grid's lower edge)
LIN_K = (6, 13, 32, 17)                    # core g0 pT20, shoulder g0 pT40, z 2-3.5 up g1 pT20, z >= 3.5 down g0 pT40
J = F.J
dump = lambda o, n: json.dump(o, open(os.path.join(HERE, n), "w", encoding="utf-8"), indent=1)


def base_point():
    th = np.array(J(os.path.join(F.TP, "kbase4_Vzh_zc.json"))["theta"], float)
    th[[2, 3, 8, 9]] = 0.0
    lam = P.lam_uniform((th[1], th[7]))
    return lam, th


def cw_truth(lam0):
    """The closed world's truth table (PREDICTIONS.md)."""
    d = np.zeros((P.NG, P.NPT, P.NK))
    d[:, :, 0] = -0.05 + 0.03 * np.arange(P.NPT)[None, :]
    d[:, :, 1] = 0.10
    d[:, :, 2], d[:, :, 3] = 0.15, 0.25
    d[:, :, 4], d[:, :, 5] = 0.20, 0.40
    return np.asarray(lam0) + d.reshape(-1)


def do_ka():
    z = np.load(os.path.join(HERE, "sf_out_ka.npz"))
    rz, rj = np.load(os.path.join(F.RN, "rn_z_shape.npz")), np.load(os.path.join(F.RN, "rn_j_shape.npz"))
    out = {}
    for res, mine, ref in (("Z", z["Z_u"], rz["hist_zh"]), ("J", z["J_u"], rj["hist_zh"])):
        worst = [float(np.max(np.abs(mine[:, :, j] - ref[:, :, j]) / np.abs(ref[:, :, j]).sum(axis=1)[:, None])) for j in range(3)]
        out[res] = {"largest_difference_over_cell_total": worst, "pass": bool(max(worst) < 1e-9)}
        print("KA %s  largest |mine - stored| / cell total, sums of (w, w x, w x^2): %s  (%s)" % (res, " ".join("%.1e" % v for v in worst), "pass" if max(worst) < 1e-9 else "FAIL"))
    for res in ("Z", "J"):
        p = z[res + "_pop"]
        out[res]["population_by_side_and_z"] = (p / p.sum()).tolist()
        print("   %s populations (z edges %s): both sides %s" % (res, list(z["zcount"]), " ".join("%.4f" % v for v in p.sum(0) / p.sum())))
    out["wall_s"] = {"Z": float(z["Z_wall"]), "J": float(z["J_wall"])}
    dump(out, "sf_ka.json")
    if not (out["Z"]["pass"] and out["J"]["pass"]):
        raise SystemExit("KNOWN ANSWER FAILED: stop.")


def do_prep():
    lam0, th0 = base_point()
    extra = {"cw": (cw_truth(lam0), th0)}
    for k in LIN_K:
        lam = lam0.copy()
        lam[k] += 2 * F.STEP_LAM[k % P.NK]
        extra["l%03d" % k] = (lam, th0)
    spec = F.fd_points(lam0, th0, extra)
    dump(spec, "sf_in_jac1.json")
    print("sf_in_jac1.json: %d points; base kappa %.5f %.5f" % (len(spec["points"]), th0[1], th0[7]))


def table_print(lam, sd=None, ref=None):
    names = P.lam_names()
    for g in range(P.NG):
        print("   |eta| group %d (%s 1.2)" % (g, "<" if g == 0 else ">="))
        for k in range(P.NK):
            row = []
            for n in range(P.NPT):
                i = (g * P.NPT + n) * P.NK + k
                v = np.exp(lam[i])
                row.append("%.3f" % v + ("" if sd is None else "±%.3f" % (v * sd[i])))
            print("      %-22s %s" % (names[k].split(" ", 2)[2], "   ".join(row)))


TRACKS = ("cw", "uni", "mask", "half", "double", "wide", "mlp")
ALPHAS = (1.0, 3.0, 10.0, 30.0, 100.0, 300.0)


def track_cells(name, cells, cells_m):
    """The data a track is fitted to: the closed world's pseudo-data, the cells without the Z's 97-101 GeV bins, or the data."""
    if name == "mask":
        return cells_m
    if name != "cw":
        return cells
    pd = np.load(os.path.join(HERE, "sf_cw_data.npz"))
    out = []
    for cl in cells:
        c2 = dict(cl)
        c2["d"] = pd[cl["name"]]
        out.append(c2)
    return out


def exact_sum(tc, npz, point, vf_point="base"):
    """Sum over cells of the exact chi2 of a point (nuisances profiled, fit variance), and the per-cell values."""
    per = {}
    for cl in tc:
        pull = F.cell_fit(cl, F.share_of(npz, point, cl), F.vf_of(npz, vf_point, cl), "fit")[1]
        per[cl["name"]] = float(pull @ pull)
    return float(sum(per.values())), per


def do_step(n):
    npz = np.load(os.path.join(HERE, "sf_out_jac%d.npz" % n))
    spec = J(os.path.join(HERE, "sf_in_jac%d.json" % n))
    lam0, th0 = np.array(spec["points"]["base"]["lam"]), np.array(spec["points"]["base"]["theta"])
    cells, cells_m = F.load_cells(), F.load_cells(mask_wing=True)
    lm, lm_m = F.build_lm(cells, npz), F.build_lm(cells_m, npz)
    state = {"tag": n, "base": {"lam": lam0.tolist(), "theta": th0.tolist()}}
    prev = J(os.path.join(HERE, "sf_state%d.json" % (n - 1))) if n > 1 else None
    # ---- the main fit: exact chi2 at the base
    ex = F.chi2_exact(cells, npz, "base")
    state["exact_at_base"] = ex
    cz = sum(v["chi2"] for k, v in ex.items() if k[0] == "Z")
    cj = sum(v["chi2"] for k, v in ex.items() if k[0] == "J")
    L0, sprior = F.prior_rows(prev["s_lam"] if prev else 0.5)
    print("pass %d.  exact chi2 at the base (fit variance): Z %.1f (300 bins), J/psi %.1f (640 bins), sum %.1f" % (n, cz, cj, cz + cj))
    print("   per cell: " + "  ".join("%s %.1f" % (k, v["chi2"]) for k, v in ex.items()))
    if prev is not None:
        pred = prev["sol"]["chi2_data"]
        print("   the previous step's linearised prediction of this number: %.1f (exact minus predicted %+.1f)" % (pred, cz + cj - pred))
        state["closure_of_previous_step"] = {"predicted": pred, "exact": cz + cj}
    if n == 1:
        kl = {}
        for k in LIN_K:
            a = np.concatenate([F.share_of(npz, "l%03d" % k, cl) - F.share_of(npz, "base", cl) for cl in cells])
            b = 2 * np.concatenate([F.share_of(npz, "p%03d" % k, cl) - F.share_of(npz, "base", cl) for cl in cells])
            kl[P.lam_names()[k]] = float(np.linalg.norm(a - b) / np.linalg.norm(b))
        state["KL"] = kl
        print("KL  |H(2 step) - H(0) - 2 (H(step) - H(0))| / |2 (H(step) - H(0))|: " + "  ".join("%s: %.3f" % kv for kv in kl.items()))
    # ---- prior width by leave-one-cell-out on this linearisation
    scan = {}
    for s in S_GRID:
        tot, per = F.loco(cells, lm, lam0, th0, s, trust=True)
        scan["%g" % s] = {"sum": tot, "cells": per}
    print("   leave-one-cell-out, held-out chi2 by s_lam: " + "  ".join("%s: %.1f" % (k, v["sum"]) for k, v in scan.items()))
    s_best = float(min((k for k in scan if float(k) >= 0.03), key=lambda k: scan[k]["sum"]))        # the written grid; the extension is reported
    s_all = float(min(scan, key=lambda k: scan[k]["sum"]))
    state["s_lam_over_the_extended_grid"], state["s_lam_by_loco"] = s_all, s_best
    if os.environ.get("SF_SLAM"):                                   # kept from an earlier step unless the scan separates them by more than 2
        s_keep = float(os.environ["SF_SLAM"])
        if scan["%g" % s_keep]["sum"] - scan["%g" % s_best]["sum"] <= 2.0:
            s_best = s_keep
    state["loco"], state["s_lam"] = scan, s_best
    sol = F.solve_lin(cells, lm, lam0, th0, s_best, trust=True)
    sol_free = F.solve_lin(cells, lm, lam0, th0, s_best, trust=False)
    sd = np.sqrt(np.diag(sol["cov"]))
    sprior = F.prior_rows(s_best)[1]
    step_sig = np.abs(sol["delta"]) / sd
    print("data step with s_lam %g: linearised chi2 %.1f (prior %.2f + %.2f); largest step: %.3f in ln slope, %.2f posterior errors; without the trust term %.3f"
          % (s_best, sol["chi2_data"], sol["chi2_prior_lam"], sol["chi2_prior_shift"], np.max(np.abs(sol["delta"][:P.NLAM])), step_sig.max(),
             np.max(np.abs(sol_free["delta"][:P.NLAM]))))
    print("   shifts (a_g0, eps_g0, a_g1, eps_g1): " + "  ".join("%.3e±%.1e" % (v, e) for v, e in zip(sol["theta"][list(P.SHIFT_IDX)], sd[P.NLAM:])))
    print("   slopes at the new point (± posterior error of this linearisation):")
    table_print(sol["lam"], sd)
    # SF_DAMP (added after step 4): the next base is base + damp * step.  Reason: from step 3 on the pair (a_g1, eps_g1)
    # jumps back and forth along its valley (successive steps -0.74 and +0.64 posterior errors, ratio -0.87); with that
    # ratio the fixed point lies 1 / (1 - ratio) = 0.54 of a step ahead, so half a step lands on it.
    damp = float(os.environ.get("SF_DAMP", "1"))
    lam_next, th_next, pred_next = sol["lam"], sol["theta"], sol["chi2_data"]
    if damp != 1.0:
        dd = damp * sol["delta"]
        lam_next, th_next = lam0 + dd[:P.NLAM], F.theta_with(th0, dd)
        pulls = [F.cell_fit(cl, f0 + Jf @ dd, vf, "fit")[1] for cl, f0, Jf, vf in zip(cells, lm["f0"], lm["Jf"], lm["vf"])]
        pred_next = float(sum(p @ p for p in pulls))
        print("   damping %.2f: the next base is base + %.2f x step; linearised chi2 there %.1f; shifts there %s"
              % (damp, damp, pred_next, "  ".join("%.3e" % v for v in th_next[list(P.SHIFT_IDX)])))
    order = np.argsort(-step_sig)[:5]
    nm = P.lam_names() + list(P.SHIFT_NAMES)
    print("   largest steps in posterior errors: " + "  ".join("%s %+.2f" % (nm[i], sol["delta"][i] / sd[i]) for i in order))
    state["sol"] = {"lam": np.asarray(lam_next).tolist(), "theta": np.asarray(th_next).tolist(), "delta": sol["delta"].tolist(), "sd": sd.tolist(),
                    "prior_sd": sprior, "chi2_data": pred_next, "chi2_cells": dict(zip(sol["cells"], sol["chi2_cells"])),
                    "chi2_prior": [sol["chi2_prior_lam"], sol["chi2_prior_shift"]], "nuis": sol["nuis"].tolist(),
                    "largest_step_in_posterior_errors": float(step_sig.max()), "cov": sol["cov"].tolist(), "damp": damp,
                    "full_step": {"lam": sol["lam"].tolist(), "theta": sol["theta"].tolist(), "chi2_data": sol["chi2_data"]}}
    # ---- side tracks: each has its own point, evaluated exactly in this pass, and is updated with this pass's Jacobian
    lm1 = lm if n == 1 else F.build_lm(cells, np.load(os.path.join(HERE, "sf_out_jac1.npz")))
    tracks, extra = {}, {}
    if n == 1:
        nuis_ref = [[ex[cl["name"]][k] for k in ("N", "k0", "k1")] for cl in cells]
        pc = F.pseudo_cells(cells, npz, "cw", nuis_ref)
        np.savez(os.path.join(HERE, "sf_cw_data.npz"), **{cl["name"]: p["d"] for cl, p in zip(cells, pc)})
        state["cw_truth"] = spec["points"]["cw"]["lam"]
    else:
        state["cw_truth"] = prev["cw_truth"]
    truth = np.array(state["cw_truth"])
    for name in TRACKS:
        if name == "mlp" and not os.environ.get("SF_MLP"):
            continue
        tc = track_cells(name, cells, cells_m)
        tl_ = lm_m if name == "mask" else (lm1 if name == "uni" else lm)
        old = prev["tracks"].get(name) if prev else None
        if old is None:
            point, lam_t, th_t, hist = "base", lam0, th0, []
        else:
            point, lam_t, th_t, hist = name, np.array(old["lam"]), np.array(old["theta"]), list(old["history"])
        f0 = [F.share_of(npz, point, cl) for cl in tc]
        vf = [F.vf_of(npz, "base", cl) for cl in tc]
        lmt = {"f0": f0, "vf": vf, "Jf": tl_["Jf"], "steps": tl_["steps"]}
        c_exact, per = exact_sum(tc, npz, point)
        rec = {"pass": n, "exact_chi2_at_point": c_exact, "exact_cells": per}
        s_t = {"cw": 10.0, "uni": 1e-3, "mask": s_best, "half": s_best / 2, "double": s_best * 2, "wide": 0.5, "mlp": s_best}[name]
        if name == "mlp":
            import sf_mlp as M
            sig = [np.sqrt(v) for v in (F.cell_fit(cl, f, v, "fit")[2] for cl, f, v in zip(tc, f0, vf))]
            alpha = old["alpha"] if old and "alpha" in old else None
            if alpha is None or os.environ.get("SF_MLP") == "scan":
                sc = {}
                for al in ALPHAS:
                    sc["%g" % al] = M.heldout(tc, lmt, sig, lam_t, th_t, al)[0]
                alpha = float(min(sc, key=sc.get))
                rec["heldout_by_alpha"] = sc
                print("   MLP: leave-one-cell-out, held-out chi2 by alpha: " + "  ".join("%s: %.1f" % kv for kv in sc.items()))
            gen, lam_new, shift, c2, L = M.train(tc, lmt, sig, lam_t, th_t, alpha)
            th_new = np.array(th_t, float)
            th_new[list(P.SHIFT_IDX)] = shift
            rec.update({"alpha": alpha, "linearised_chi2": c2, "decay_term": L})
            new = {"lam": lam_new.tolist(), "theta": th_new.tolist(), "alpha": alpha}
        else:
            so = F.solve_lin(tc, lmt, lam_t, th_t, s_t, trust=True)
            rec.update({"s_lam": s_t, "linearised_chi2": so["chi2_data"], "largest_step": float(np.max(np.abs(so["delta"][:P.NLAM])))})
            new = {"lam": so["lam"].tolist(), "theta": so["theta"].tolist(), "sd": np.sqrt(np.diag(so["cov"])).tolist()}
        if name == "cw":
            rec["largest_abs_error_at_point"] = float(np.max(np.abs(lam_t - truth)))
            rec["largest_abs_error_after_update"] = float(np.max(np.abs(np.array(new["lam"]) - truth)))
        new["history"] = hist + [rec]
        tracks[name] = new
        extra[name] = (np.array(new["lam"]), np.array(new["theta"]))
        print("   track %-6s exact chi2 at its point %.2f -> linearised after the update %.2f%s"
              % (name, c_exact, rec["linearised_chi2"], "" if name != "cw" else "   largest |ln slope - truth| %.4f -> %.4f" % (rec["largest_abs_error_at_point"], rec["largest_abs_error_after_update"])))
    state["tracks"] = tracks
    dump(state, "sf_state%d.json" % n)
    nxt = F.fd_points(lam_next, th_next, extra)
    dump(nxt, "sf_in_jac%d.json" % (n + 1))
    print("written sf_state%d.json and sf_in_jac%d.json (%d points)" % (n, n + 1, len(nxt["points"])))


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "ka":
        do_ka()
    elif cmd == "prep":
        do_prep()
    elif cmd == "step":
        do_step(int(sys.argv[2]))
    else:
        raise SystemExit("unknown command")
