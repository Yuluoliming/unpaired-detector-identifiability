# -*- coding: utf-8 -*-
"""The ladder of the twelve-parameter fit under the rule, read from the stored fits (probe; CPU, no fit is run).

Label: probe; my check (Fable).  Reads kbase4_<name>.json of every rung that exists, prints one table, judges the
predictions PF1 to PF14 of kbase4.py and PO4 of tp_ordering.py exactly as they were written there, and writes
tp_ladder.json.  Numbers are sandbox numbers, not results.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ORDER = ("V0", "Va", "Vb", "Vc", "Vd", "Vt", "Ve", "Ve2", "Ves", "Vk", "Vf", "Vfu", "Vfh", "Vg3", "Vg4", "Vzh", "Vz", "Vq")
WHAT = {"V0": "kbase3 given back", "Va": "the rule on the data", "Vb": "+ pass weight", "Vc": "+ direction term (J/psi and Z)",
        "Vd": "+ the model's share from that model", "Vt": "term without the pass weight", "Ve": "+ signed opening angle in the data's proportion",
        "Ve2": "control: two bins (one factor per ordering)", "Ves": "control: pass map made symmetric", "Vk": "control: the kept same-sign template",
        "Vf": "Ve with the tables re-expanded near the solution", "Vfu": "control: Vf with the table from unscaled bands",
        "Vfh": "control: Vf with c, s held at the expansion point", "Vg3": "tables re-expanded at Vf's full solution",
        "Vg4": "tables re-expanded at Vg3's full solution",
        "Vzh": "tables at c = s = 0, the four held at zero", "Vz": "tables at c = s = 0, the four free (tangent at zero)",
        "Vq": "tables at c = s = 0 plus the second-order form in the four"}
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]


def main():
    R = {}
    for n in ORDER:
        p = os.path.join(HERE, "kbase4_%s.json" % n)
        if os.path.exists(p):
            R[n] = json.load(open(p, encoding="utf-8"))
    kb3 = json.load(open(os.path.join(os.path.dirname(HERE), "2026-12-03_fit_v2", "kbase3.json"), encoding="utf-8"))
    s3 = np.array(kb3["sigma"][:12])
    th = {n: np.array(r["theta"]) for n, r in R.items()}
    sg = {n: np.array(r["sigma"][:12]) for n, r in R.items()}
    ss = lambda r, k: float(np.dot(r["rows"][k], r["rows"][k]))
    print("%-4s %-48s %8s %9s %8s %9s %8s %9s %9s %6s %6s %6s %7s" % ("rung", "what", "chi2", "kappa_g0", "+-", "kappa_g1", "+-", "eps_g0", "eps_g1", "Jmean", "Jvar", "Jchg", "Jctrl"))
    table = {}
    for n, r in R.items():
        row = {"what": WHAT[n], "chi2": r["chi2"], "ndf": r["ndf"], "theta": r["theta"], "sigma": r["sigma"][:12], "rho": r["rho"], "tier": r["tier"],
               "J_mean_ss": ss(r, "J mean"), "J_variance_ss": ss(r, "J variance"), "J_charge_ss": ss(r, "J charge"), "J_control": r["blocks"]["J control"][0],
               "Z_mean_ss": ss(r, "Z mean"), "Z_variance_ss": ss(r, "Z variance"), "Z_charge_ss": ss(r, "Z charge"), "Z_control": r["blocks"]["Z control"][0],
               "roster": r["roster"], "n_directions_fixed_by_data": r["n_directions_fixed_by_data"], "largest_correlation": r["largest_correlation"],
               "configuration": r["configuration"], "theta_ref": r["theta_ref"], "known_answers": r["known_answers"]}
        table[n] = row
        print("%-4s %-48s %8.2f %9.5f %8.5f %9.5f %8.5f %+9.2e %+9.2e %6.1f %6.1f %6.1f %7.1f"
              % (n, WHAT[n], r["chi2"], th[n][1], sg[n][1], th[n][7], sg[n][7], th[n][5], th[n][11], row["J_mean_ss"], row["J_variance_ss"], row["J_charge_ss"], row["J_control"]))
    mv = lambda a, b, err: (th[a] - th[b]) / err                     # move of rung a against rung b in the given errors
    P = {}
    have = lambda *ns: all(n in R for n in ns)
    if have("V0", "Va"):
        m = mv("Va", "V0", s3)[1]
        P["PF1"] = {"hit": bool(-3 <= m <= -0.5), "kappa_g0_move": float(m)}
    if have("Va", "Vb"):
        m = mv("Vb", "Va", s3)[1]
        P["PF2"] = {"hit": bool(-3 <= m <= -0.5), "kappa_g0_move": float(m)}
    if have("Vb", "Vc"):
        m, dc = mv("Vc", "Vb", s3)[1], R["Vc"]["chi2"] - R["Vb"]["chi2"]
        P["PF3"] = {"hit": bool(abs(m) < 1 and abs(dc) < 5), "kappa_g0_move": float(m), "dchi2": float(dc)}
    if have("Vc", "Vd"):
        m, dc = mv("Vd", "Vc", s3), R["Vd"]["chi2"] - R["Vc"]["chi2"]
        P["PF4"] = {"hit": bool(np.abs(m).max() < 1 and abs(dc) < 10), "largest_move": float(np.abs(m).max()), "of": NAMES[int(np.abs(m).argmax())], "dchi2": float(dc)}
    if have("Vd"):
        P["PF5"] = {"hit": bool(table["Vd"]["J_variance_ss"] < 16), "J_variance_ss": table["Vd"]["J_variance_ss"]}
        P["PF7"] = {"hit": bool(table["Vd"]["J_mean_ss"] < 12), "J_mean_ss": table["Vd"]["J_mean_ss"]}
    if have("V0"):
        w = {n: [float(mv(n, "V0", s3)[0]), float(mv(n, "V0", s3)[6])] for n in R}
        P["PF6"] = {"hit": bool(all(abs(v) < 1 for a in w.values() for v in a)), "a_g0_a_g1_moves": w}
    if have("Vk", "Vd"):
        m = mv("Vk", "Vd", sg["Vd"])[1]
        P["PF8"] = {"hit": bool(abs(m) > 2), "kappa_g0_move_in_Vd_errors": float(m),
                    "against_Ve_in_Ve_errors": float(mv("Vk", "Ve", sg["Ve"])[1]) if have("Ve") else None,
                    "sigma_ratio_kappa_g0_Vk_over_Ve": float(sg["Vk"][1] / sg["Ve"][1]) if have("Ve") else None}
    if have("Ve", "Vd"):
        m = mv("Ve", "Vd", sg["Vd"])
        P["PF9"] = {"hit": bool(abs(m[1]) < 1 and -3 <= m[7] <= -0.5), "kappa_g0_move": float(m[1]), "kappa_g1_move": float(m[7])}
        m2 = mv("Ve", "Vd", sg["Ve"])
        P["PO4"] = {"hit": bool(abs(m2[7]) > 1 and abs(m2[1]) < 1), "kappa_g1_move_in_own_errors": float(m2[7]), "kappa_g0_move_in_own_errors": float(m2[1])}
    if have("Ve2", "Ve"):
        m = mv("Ve2", "Ve", sg["Ve"])
        P["PF10"] = {"hit": bool(np.abs(m).max() <= 0.5), "largest_move": float(np.abs(m).max()), "of": NAMES[int(np.abs(m).argmax())], "moves": m.tolist()}
    if have("Ves", "Ve"):
        m = mv("Ves", "Ve", sg["Ve"])
        other = [k for k in range(12) if NAMES[k] not in ("d_g0", "d_g1", "eps_g0", "eps_g1")]
        fall = table["Ve"]["J_charge_ss"] - table["Ves"]["J_charge_ss"]
        P["PF11"] = {"hit": bool(fall > 5 and np.abs(m[other]).max() <= 0.5), "J_charge_ss_fall": float(fall), "largest_other_move": float(np.abs(m[other]).max()), "moves": m.tolist()}
    if have("Vf", "Ve"):
        m = mv("Vf", "Ve", sg["Ve"])
        P["PF12"] = {"hit": bool(-0.5 <= m[1] <= -0.05 and abs(m[7]) < 0.3), "kappa_g0_move": float(m[1]), "kappa_g1_move": float(m[7]), "moves": m.tolist()}
        P["PF13"] = {"hit": bool(abs(R["Vf"]["chi2"] - R["Ve"]["chi2"]) < 3), "dchi2": float(R["Vf"]["chi2"] - R["Ve"]["chi2"])}
    if have("Vfu", "Vf"):
        m = mv("Vfu", "Vf", sg["Vf"])
        P["PF14"] = {"hit": bool(np.abs(m).max() <= 0.2), "largest_move": float(np.abs(m).max()), "of": NAMES[int(np.abs(m).argmax())], "moves": m.tolist()}
    eight = [0, 1, 4, 5, 6, 7, 10, 11]
    if have("Vfh", "Vf"):
        m = mv("Vfh", "Vf", sg["Vf"])
        P["PH1"] = {"hit": bool(np.abs(m[eight]).max() <= 0.5), "largest_move_of_the_eight": float(np.abs(m[eight]).max()), "of": NAMES[eight[int(np.abs(m[eight]).argmax())]], "moves": m.tolist()}
        P["PH2"] = {"hit": bool(R["Vfh"]["chi2"] - R["Vf"]["chi2"] > 10), "dchi2": float(R["Vfh"]["chi2"] - R["Vf"]["chi2"])}
    clo = {}
    for n in R:
        pc = os.path.join(HERE, "tp_closure_%s.json" % n)
        if os.path.exists(pc):
            clo[n] = json.load(open(pc, encoding="utf-8"))["largest_in_data_errors"]
    big = lambda n, tags: max(clo[n]["%s %s" % (t, q)][0] for t in tags for q in ("mean", "var"))
    if "Vf" in clo:
        P["PC1"] = {"hit": bool(big("Vf", ("J_cs_at_ref", "Z_cs_at_ref")) <= 0.3), "largest": big("Vf", ("J_cs_at_ref", "Z_cs_at_ref"))}
        P["PC2"] = {"hit": bool(clo["Vf"]["Z var"][0] > 0.3), "largest_Z_variance_entry": clo["Vf"]["Z var"][0]}
    if "Ve" in clo:
        cj = json.load(open(os.path.join(HERE, "tp_closure_Ve.json"), encoding="utf-8"))["cells"]["J"]
        v = np.array([cj[c]["var"]["in_data_errors"] for c in cj])
        P["PC3"] = {"hit": bool((np.abs(v) > 0.3).sum() >= 4 and (np.all(v > 0) or np.all(v < 0))), "J_variance_entries": v.tolist()}
    if "Vg3" in clo:
        P["PG1"] = {"hit": bool(big("Vg3", ("J",)) <= 0.3), "largest_J_entry": big("Vg3", ("J",)), "largest_Z_entry": big("Vg3", ("Z",))}
    if "Vg4" in clo:
        P["PG2"] = {"hit": bool(big("Vg4", ("Z",)) <= 0.3), "largest_Z_entry": big("Vg4", ("Z",)), "largest_J_entry": big("Vg4", ("J",))}
    if have("Vg3", "Vg4"):
        m = mv("Vg4", "Vg3", sg["Vg3"])
        P["PG3"] = {"hit": bool(np.abs(m[eight]).max() < 0.3), "largest_move_of_the_eight": float(np.abs(m[eight]).max()), "moves": m.tolist()}
    for k in sorted(P, key=lambda s: (s[:2], int(s[2:]))):
        v = {a: b for a, b in P[k].items() if a not in ("moves", "a_g0_a_g1_moves")}
        print("%-5s %-5s %s" % (k, "hit" if P[k]["hit"] else "MISS", json.dumps(v, default=float)))
    ka = {n: r["known_answers"] for n, r in R.items()}
    ok = all((v["KF1_model"] == 0.0 and v["KF1_counts"] == 0.0 and v["KF2"][0] < 2e-3 and v["KF2"][1] < 0.01) for v in ka.values())
    print("KF1, KF2 on every rung: %s;  KF0 (V0): %s" % (ok, ka.get("V0", {}).get("KF0")))
    json.dump({"label": "probe, sandbox; the ladder of the twelve-parameter fit under the rule", "names": NAMES, "kbase3_sigma": s3.tolist(), "rungs": table, "predictions": P,
               "closure_largest_in_data_errors": clo, "known_answers_all_pass": bool(ok)}, open(os.path.join(HERE, "tp_ladder.json"), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
