import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmrev1

OUT = os.path.dirname(os.path.abspath(__file__))
ROOT = r"D:\otus_program_data\tmrev_kit\inputs"
RES = os.path.join(OUT, "full_checks.json")


def reldiff(a, b):
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    s = np.maximum(np.abs(a), np.abs(b))
    nz = s > 0
    if not np.any(nz):
        return 0.0
    return float(np.max(np.abs(a - b)[nz] / s[nz]))


def parts_of(line):
    m = json.load(open(os.path.join(ROOT, line, "manifest.json")))
    return [p["file"] for p in m["parts"]], [p["n_pairs"] for p in m["parts"]]


def main():
    line = sys.argv[1]
    ld = os.path.join(ROOT, line)
    tab = tmrev1.load_tables(ld)
    parts, npairs = parts_of(line)

    res = json.load(open(RES)) if os.path.exists(RES) else {}

    # ---------------- C1 + C7 diag per part (full recompute, checks on)
    c1rows = []
    wmin, wmax, wsum = np.inf, -np.inf, 0.0
    for pf in parts:
        r = tmrev1.compute_part(ld, pf, tab, {"checks": True})
        d = dict(r["diag"])
        d["part"] = pf
        d["n_pairs_manifest"] = None
        d["n_pairs_equals_manifest"] = None
        d["good_false_share_B"] = r["diag_variants"]["B"]["good_false_share"]
        d["good_false_share_N"] = r["diag_variants"]["N"]["good_false_share"]
        d["B"] = {k: r["diag_variants"]["B"][k] for k in
                  ("b_range", "ipair_range", "mass_in_range", "cosd_min", "cosd_max",
                   "n_cosd_out", "n_entering")}
        d["N"] = {k: r["diag_variants"]["N"][k] for k in
                  ("b_range", "ipair_range", "mass_in_range", "cosd_min", "cosd_max",
                   "n_cosd_out", "n_entering")}
        c1rows.append(d)
        z = np.load(os.path.join(ld, pf))
        w = z["w"]
        wmin = min(wmin, float(w.min()))
        wmax = max(wmax, float(w.max()))
        wsum += float(w.sum())
        del z, w
        print(line, pf, "checked")
        sys.stdout.flush()
    res["C1_" + line] = c1rows
    res["C5_w_" + line] = {"wmin": wmin, "wmax": wmax, "sum_w_over_pairs": wsum}

    # ---------------- C5 on the summed histogram
    z = np.load(os.path.join(OUT, "%s.npz" % line))
    c5 = {}
    for var in ("Nnp", "B"):
        h = z[var]
        c5[var] = {"lo_ok": bool(np.all(h[1] >= wmin * h[0] * (1 - 1e-12) - 1e-300)),
                   "hi_ok": bool(np.all(h[1] <= wmax * h[0] * (1 + 1e-12) + 1e-300)),
                   "total_w": float(h[0].sum()),
                   "leq_sum_w": bool(float(h[0].sum()) <= wsum * (1 + 1e-12))}
    res["C5_" + line] = dict(res["C5_w_" + line], **c5)

    # ---------------- C2 / C3 / C4 / C6 on the first part
    pf = parts[0]
    base = tmrev1.compute_part(ld, pf, tab, {"checks": True})
    ref_b = tmrev1.compute_part(ld, pf, tab, {"collect": True, "collect_var": "B"})
    c2r = tmrev1.compute_part(ld, pf, tab, {"zero_fields": True, "no_direction": True,
                                            "collect": True, "collect_var": "Nnp"})
    pb, pn = ref_b["pairs"], c2r["pairs"]
    res["C2_" + line] = {"hist_Nnp_vs_B_rel": reldiff(c2r["hist"]["Nnp"], ref_b["hist"]["B"]),
                         "ptc_p_rel": reldiff(pn["ptc_p"], pb["ptc_p"]),
                         "ptc_n_rel": reldiff(pn["ptc_n"], pb["ptc_n"]),
                         "mass_rel": reldiff(pn["mass"], pb["mass"]),
                         "row_equal": bool(np.array_equal(pn["row"], pb["row"])),
                         "b_equal": bool(np.array_equal(pn["b"], pb["b"])),
                         "n_in_Nnp": c2r["n_in"]["Nnp"], "n_in_B": ref_b["n_in"]["B"]}

    sw = tmrev1.compute_part(ld, pf, tab, {"swap": True})
    res["C3_" + line] = {v: reldiff(sw["hist"][v], base["hist"][v]) for v in ("N", "Nnp", "B")}

    p1 = tmrev1.compute_part(ld, pf, tab, {"pass_ones": True})
    hN, hNnp = base["hist"]["N"], base["hist"]["Nnp"]
    res["C4_" + line] = {
        "N_eq_Nnp_ones_exact": bool(np.array_equal(p1["hist"]["N"], p1["hist"]["Nnp"])),
        "N0_le_Nnp0_everywhere": bool(np.all(hN[0] <= hNnp[0] * (1 + 1e-12))),
        "N1_le_Nnp1_everywhere": bool(np.all(hN[1] <= hNnp[1] * (1 + 1e-12))),
    }

    gi = np.flatnonzero(pb["good"])[:1000]
    mm = float(tab["m_mu"])
    ptc_p, ptc_n = pb["ptc_p"][gi], pb["ptc_n"][gi]
    cosd = pb["cosd"][gi]
    eta_p, eta_n = pb["etar_p"][gi], pb["etar_n"][gi]
    mass = pb["mass"][gi]
    phi_n = np.arccos(np.clip(cosd, -1.0, 1.0))
    px = ptc_p + ptc_n * np.cos(phi_n)
    py = ptc_n * np.sin(phi_n)
    pz = ptc_p * np.sinh(eta_p) + ptc_n * np.sinh(eta_n)
    E = np.sqrt((ptc_p * np.cosh(eta_p)) ** 2 + mm ** 2) + \
        np.sqrt((ptc_n * np.cosh(eta_n)) ** 2 + mm ** 2)
    m4 = np.sqrt(np.maximum(E * E - px * px - py * py - pz * pz, 0.0))
    res["C6_" + line] = {"n_pairs": int(gi.size), "max_rel": reldiff(m4, mass),
                         "max_abs": float(np.max(np.abs(m4 - mass)))}

    # ---------------- C8 numbers come from <line>_counts.json
    j = json.load(open(os.path.join(OUT, "%s_counts.json" % line)))
    res["C8_" + line] = j

    with open(RES, "w") as f:
        json.dump(res, f, indent=1)
    print("wrote", RES, "for", line)


if __name__ == "__main__":
    main()
