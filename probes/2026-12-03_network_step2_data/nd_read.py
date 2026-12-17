# -*- coding: utf-8 -*-
"""Print the tables of step two on data from the saved products (no computation beyond arithmetic on saved numbers).

usage: python -B nd_read.py            -> prints; writes nd_read.json (the derived numbers quoted in NOTE.md)
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
f = lambda a, s=1.0, fmt="%+.3f": " ".join(fmt % (s * v) for v in a)
INNER, OUTER = [2, 3, 4, 5], [0, 1, 6, 7]


def main():
    out = {}
    kb = json.load(open(os.path.join(PROBES, "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    tw = {n: (kb["theta"][i], kb["sigma"][i]) for i, n in enumerate(kb["names"])}
    print("twelve-parameter (kbase3): a %.4e +- %.1e | %.4e +- %.1e ; kappa %.4f +- %.4f | %.4f +- %.4f ; eps %.2f +- %.2f | %.2f +- %.2f MeV"
          % (tw["a_g0"] + tw["a_g1"] + tw["kappa_g0"] + tw["kappa_g1"] + tuple(1e3 * v for v in tw["eps_g0"]) + tuple(1e3 * v for v in tw["eps_g1"])))
    # ------------------------------------------------------------ closed world
    w = json.load(open(os.path.join(HERE, "nd_world.json"), encoding="utf-8"))
    R = w["runs"]
    print("\n== closed world ==  tests:", json.dumps(w["tests"]))
    noisy = [R[k] for k in R if "_seed_" in k]
    P = np.array([r["pull"] for r in noisy])
    rms = lambda a: float(np.sqrt(np.mean(np.square(a))))
    out["world_pull_rms"] = {"K_outer_two_bins": rms(P[:, [16, 23]]), "K_other_six_bins": rms(P[:, 17:23]), "K_all": rms(P[:, 16:24]),
                             "scale_all": rms(P[:, 0:8]), "L_all": rms(P[:, 24:32]), "K_outer_two_mean": float(P[:, [16, 23]].mean())}
    print("pull rms over the three noise replicas:", {k: round(v, 3) for k, v in out["world_pull_rms"].items()})
    nn = np.array(R["n2.0_line"]["pull"])
    print("no noise, n = 2, straight-line world: K pulls %s" % f(nn[16:24], 1, "%+.2f"))
    for wn in ("frozen", "n1.5", "n2.0", "n2.5"):
        t = w["tail_bias"][wn]
        print("tail %-6s  K mean %+.4f (inner four %+.4f, outer four %+.4f) | L mean %+.2f MeV (range %+.2f to %+.2f) | scale mean %+.3e (range %+.3e to %+.3e)"
              % (wn, t["K_mean_bias"], np.mean(np.array(t["K_bias"])[INNER]), np.mean(np.array(t["K_bias"])[OUTER]), np.mean(t["L_bias_MeV"]), min(t["L_bias_MeV"]),
                 max(t["L_bias_MeV"]), t["scale_mean_bias"], min(t["scale_bias"]), max(t["scale_bias"])))
    # ------------------------------------------------------------ data
    path = os.path.join(HERE, "nd_data_run.json")
    if not os.path.exists(path):
        print("\n(no data run yet)")
        return
    d = json.load(open(path, encoding="utf-8"))
    D = d["runs"]
    print("\n== data ==  tests:", json.dumps(d.get("tests", {})))
    out["data"] = {}
    for tag, r in D.items():
        e, sd, rho = np.array(r["est"]), np.array(r["sd"]), np.array(r["rho"])
        rows = r["rows"]
        c = r["chi2"]
        per = [[c[i][0] / rows[i]["phi_dof"], c[i][1] / rows[i]["group_rows_used"], c[i][2] / rows[i]["group_rows_used"]] for i in range(2)]
        print("\n%-12s iterations %d of %d (stop line reached: %s) ; prior term %.1f" % (tag, r["iterations"], r["iteration_cap"], r["reached_the_stop_line"], r["prior_term"]))
        print("   rows: Z phi %d (dof %d), group %d ; J/psi phi %d (dof %d), group %d" % (rows[0]["phi_rows"], rows[0]["phi_dof"], rows[0]["group_rows_used"],
                                                                                 rows[1]["phi_rows"], rows[1]["phi_dof"], rows[1]["group_rows_used"]))
        print("   chi2 [phi rows, group means, group variances]: Z %s (zero fields %s) ; J/psi %s (zero fields %s)"
              % (f(c[0], 1, "%.1f"), f(r["chi2_zero_fields"][0], 1, "%.0f"), f(c[1], 1, "%.1f"), f(r["chi2_zero_fields"][1], 1, "%.0f")))
        print("   chi2 per row: Z %s ; J/psi %s" % (f(per[0], 1, "%.2f"), f(per[1], 1, "%.2f")))
        print("   scale [1e-3] %s | sd %s" % (f(e[0:8], 1e3), f(sd[0:8], 1e3, "%.3f")))
        print("   K            %s | sd %s" % (f(e[16:24]), f(sd[16:24], 1, "%.4f")))
        print("   L [MeV]      %s | sd %s" % (f(e[24:32], 1e3, "%+.2f"), f(sd[24:32], 1e3, "%.2f")))
        print("   d (phi-mean of O) [1e-3] %s | sd %s ; common d %+.3e +- %.2e" % (f(e[8:16], 1e3), f(sd[8:16], 1e3, "%.3f"), e[32], sd[32]))
        print("   rho: scale %s | K %s | L %s" % (f(rho[0:8], 1, "%.3f"), f(rho[16:24], 1, "%.3f"), f(rho[24:32], 1, "%.3f")))
        print("   corr(scale, L) %s" % f(r["corr_scale_L"], 1, "%+.2f"))
        info = r["info"]
        print("   signal pairs in the group rows: Z %.0f (background share %.4f) ; J/psi %.0f (background share %.4f)"
              % (info[0]["signal_pairs"], info[0]["background_share_window"], info[1]["signal_pairs"], info[1]["background_share_window"]))
        out["data"][tag] = {"scale_inner_mean": float(e[0:8][INNER].mean()), "scale_outer_mean": float(e[0:8][OUTER].mean()), "K_inner_mean": float(e[16:24][INNER].mean()),
                            "K_outer_mean": float(e[16:24][OUTER].mean()), "L_inner_mean_MeV": float(1e3 * e[24:32][INNER].mean()),
                            "L_outer_mean_MeV": float(1e3 * e[24:32][OUTER].mean()), "chi2_per_row": per, "chi2_total": float(sum(c[0]) + sum(c[1])),
                            "rows_total": int(rows[0]["phi_dof"] + rows[1]["phi_dof"] + 2 * (rows[0]["group_rows_used"] + rows[1]["group_rows_used"]))}
    if "n2.0" in D:
        m = np.array(D["n2.0"]["est"])
        sdm = np.array(D["n2.0"]["sd"])
        print("\n-- against the main run (n = 2), in its posterior errors --")
        for tag, r in D.items():
            if tag == "n2.0":
                continue
            e = np.array(r["est"])
            z = (e - m) / sdm
            print("%-12s scale %s | K %s | L %s" % (tag, f(z[0:8], 1, "%+.1f"), f(z[16:24], 1, "%+.1f"), f(z[24:32], 1, "%+.1f")))
            out["data"][tag]["largest_move_vs_main_in_errors"] = {"scale": float(np.abs(z[0:8]).max()), "K": float(np.abs(z[16:24]).max()), "L": float(np.abs(z[24:32]).max())}
        ref_a = np.where(np.isin(np.arange(8), INNER), tw["a_g0"][0], tw["a_g1"][0])
        ref_k = np.where(np.isin(np.arange(8), INNER), tw["kappa_g0"][0], tw["kappa_g1"][0])
        ref_e = np.where(np.isin(np.arange(8), INNER), tw["eps_g0"][0], tw["eps_g1"][0])
        print("\n-- main run minus the twelve-parameter value --")
        print("   scale [1e-3] %s   (in the fields' posterior errors %s)" % (f(m[0:8] - ref_a, 1e3), f((m[0:8] - ref_a) / sdm[0:8], 1, "%+.1f")))
        print("   K            %s   (%s)" % (f(m[16:24] - ref_k), f((m[16:24] - ref_k) / sdm[16:24], 1, "%+.1f")))
        print("   L [MeV]      %s   (%s)" % (f(m[24:32] - ref_e, 1e3, "%+.2f"), f((m[24:32] - ref_e) / sdm[24:32], 1, "%+.1f")))
        out["main_minus_twelve"] = {"scale": [float(v) for v in m[0:8] - ref_a], "K": [float(v) for v in m[16:24] - ref_k], "L_MeV": [float(1e3 * v) for v in m[24:32] - ref_e]}
    json.dump(out, open(os.path.join(HERE, "nd_read.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
