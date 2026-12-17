# -*- coding: utf-8 -*-
"""The fits with the tables expanded at c = s = 0 and with the quadratic form, read from the stored fits (probe;
CPU, no fit is run).  Judges PQ1 to PQ8 of kbase4.py exactly as written there; writes tp_exact.json.

Label: probe; my check (Fable).  Sandbox numbers, not results.
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
EIGHT = [0, 1, 4, 5, 6, 7, 10, 11]
ORDER = ("Vf", "Vfh", "Vg3", "Vg4", "Vzh", "Vz", "Vq", "Vq_s3", "Vq_s4", "Vq_s0")


def load(n, pre="kbase4_"):
    p = os.path.join(HERE, "%s%s.json" % (pre, n))
    return json.load(open(p, encoding="utf-8")) if os.path.exists(p) else None


def main():
    R = {n: load(n) for n in ORDER}
    R = {n: r for n, r in R.items() if r is not None}
    sf = np.array(R["Vf"]["sigma"][:12])
    th = {n: np.array(r["theta"][:12]) for n, r in R.items()}
    ss = lambda r, k: float(np.dot(r["rows"][k], r["rows"][k]))
    amp = lambda t, g: float(np.hypot(t[2 + 6 * g], t[3 + 6 * g]))
    ph = lambda t, g: float(np.degrees(np.arctan2(t[3 + 6 * g], t[2 + 6 * g])))
    print("%-6s %8s  %s   Zvar  Zmean  Jvar  Jmean  Jchg   amp0 ph0    amp1 ph1   closure(J, Z)" % ("fit", "chi2", " ".join("%7s" % NAMES[k].replace("kappa", "kap") for k in EIGHT)))
    table = {}
    for n, r in R.items():
        cl = load(n, "tp_closure_")
        big = None
        if cl is not None:
            big = [max(abs(v[q]["in_data_errors"]) for v in cl["cells"][tag].values() for q in ("mean", "var") if "in_data_errors" in v[q]) for tag in ("J", "Z")]
        mv = (th[n] - th["Vf"]) / sf
        table[n] = {"chi2": r["chi2"], "theta": th[n].tolist(), "sigma": r["sigma"][:12], "move_in_Vf_errors": mv.tolist(), "Z_variance_ss": ss(r, "Z variance"),
                    "Z_mean_ss": ss(r, "Z mean"), "J_variance_ss": ss(r, "J variance"), "J_mean_ss": ss(r, "J mean"), "J_charge_ss": ss(r, "J charge"),
                    "amp": [amp(th[n], 0), amp(th[n], 1)], "phase_deg": [ph(th[n], 0), ph(th[n], 1)], "closure_as_it_is_largest": big,
                    "start": r.get("start"), "rows_Z_variance": r["rows"]["Z variance"]}
        print("%-6s %8.2f  %s   %4.1f  %4.1f  %4.1f  %4.1f  %4.1f   %.2e %+4.0f  %.2e %+4.0f   %s" % (
            n, r["chi2"], " ".join("%+7.2f" % mv[k] for k in EIGHT), ss(r, "Z variance"), ss(r, "Z mean"), ss(r, "J variance"), ss(r, "J mean"), ss(r, "J charge"),
            amp(th[n], 0), ph(th[n], 0), amp(th[n], 1), ph(th[n], 1), "-" if big is None else "%.2f, %.2f" % tuple(big)))
    P = {}
    if "Vzh" in R:
        P["PQ1"] = {"hit": bool(table["Vzh"]["Z_variance_ss"] > 12), "Z_variance_ss": table["Vzh"]["Z_variance_ss"]}
        m = table["Vzh"]["move_in_Vf_errors"][1]
        P["PQ2"] = {"hit": bool(0.5 <= m <= 2.5), "kappa_g0_move": m}
    if "Vz" in R and "Vzh" in R:
        d = (th["Vz"] - th["Vzh"]) / sf
        P["PQ3"] = {"hit": bool(np.abs(d[EIGHT]).max() <= 0.3), "largest": float(np.abs(d[EIGHT]).max()), "of": NAMES[EIGHT[int(np.abs(d[EIGHT]).argmax())]]}
    if "Vq" in R:
        big = table["Vq"]["closure_as_it_is_largest"]
        if big is not None:
            P["PQ5"] = {"hit": bool(max(big) <= 0.3), "largest_J_Z": big}
        if "Vzh" in R:
            P["PQ6"] = {"hit": bool(R["Vzh"]["chi2"] - R["Vq"]["chi2"] > 6 and 3e-3 <= table["Vq"]["amp"][0] <= 6e-3),
                        "chi2_below_Vzh_by": R["Vzh"]["chi2"] - R["Vq"]["chi2"], "amp_g0": table["Vq"]["amp"][0]}
        m = np.array(table["Vq"]["move_in_Vf_errors"])
        P["PQ7"] = {"hit": bool(np.abs(m[EIGHT]).max() <= 1.0), "largest": float(np.abs(m[EIGHT]).max()), "of": NAMES[EIGHT[int(np.abs(m[EIGHT]).argmax())]]}
        others = [n for n in ("Vq_s3", "Vq_s4") if n in R]
        if len(others) == 2:
            sq = np.array(R["Vq"]["sigma"][:12])
            ok_chi = all(abs(R[n]["chi2"] - R["Vq"]["chi2"]) <= 3 for n in others)
            ok_eight = all(np.abs(((th[n] - th["Vq"]) / sq)[EIGHT]).max() <= 0.3 for n in others)
            dph = [abs((table[n]["phase_deg"][1] - table["Vq"]["phase_deg"][1] + 180) % 360 - 180) for n in others]
            P["PQ8"] = {"hit": bool(ok_chi and ok_eight and max(dph) > 60), "chi2": [R[n]["chi2"] for n in others], "phase_difference_g1_deg": dph,
                        "largest_move_of_the_eight": [float(np.abs(((th[n] - th["Vq"]) / sq)[EIGHT]).max()) for n in others]}
    for k, v in sorted(P.items()):
        print("%-4s %-5s %s" % (k, "hit" if v["hit"] else "MISS", json.dumps(v, default=float)))
    json.dump({"label": "probe, sandbox; the fits at c = s = 0 and with the quadratic form", "names": NAMES, "Vf_sigma": sf.tolist(), "fits": table, "predictions": P},
              open(os.path.join(HERE, "tp_exact.json"), "w", encoding="utf-8"), indent=1, default=float)


if __name__ == "__main__":
    main()
