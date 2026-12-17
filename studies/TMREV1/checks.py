import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmrev1

OUT = os.path.dirname(os.path.abspath(__file__))
SMOKE = os.path.join(OUT, "smoke")
ROOT = r"D:\otus_program_data\tmrev_kit\smoke\inputs"
LINES = ["psi2S", "Y1S", "Y2S", "Y3S"]

res = {}


def reldiff(a, b):
    """max relative difference on the support of a (b or a nonzero)."""
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    s = np.maximum(np.abs(a), np.abs(b))
    nz = s > 0
    if not np.any(nz):
        return 0.0
    return float(np.max(np.abs(a - b)[nz] / s[nz]))


def parts_of(line):
    m = json.load(open(os.path.join(ROOT, line, "manifest.json")))
    return [p["file"] for p in m["parts"]]


# ---------------------------------------------------------------- C1
c1 = {}
for line in LINES:
    ld = os.path.join(ROOT, line)
    tab = tmrev1.load_tables(ld)
    rows = []
    for pf in parts_of(line):
        r = tmrev1.compute_part(ld, pf, tab, {"checks": True})
        d = dict(r["diag"])
        d["good_false_share_B"] = r["diag_variants"]["B"]["good_false_share"]
        d["good_false_share_N"] = r["diag_variants"]["N"]["good_false_share"]
        d["part"] = pf
        rows.append(d)
    c1[line] = rows
res["C1"] = c1

# ---------------------------------------------------------------- C5 weight bounds (needs wmin, wmax over the line)
c5 = {}
for line in LINES:
    ld = os.path.join(ROOT, line)
    wmin, wmax = np.inf, -np.inf
    wsum = 0.0
    for pf in parts_of(line):
        z = np.load(os.path.join(ld, pf))
        w = z["w"]
        wmin = min(wmin, float(w.min()))
        wmax = max(wmax, float(w.max()))
        wsum += float(w.sum())
    z = np.load(os.path.join(SMOKE, "%s.npz" % line))
    entry = {"wmin": wmin, "wmax": wmax, "sum_w_over_pairs": wsum}
    for var in ("Nnp", "B"):
        h = z[var]
        ok_lo = bool(np.all(h[1] >= wmin * h[0] * (1 - 1e-12) - 1e-300))
        ok_hi = bool(np.all(h[1] <= wmax * h[0] * (1 + 1e-12) + 1e-300))
        tot = float(h[0].sum())
        entry[var] = {"lo_ok": ok_lo, "hi_ok": ok_hi, "total_w": tot,
                      "leq_sum_w": bool(tot <= wsum * (1 + 1e-12))}
    c5[line] = entry
res["C5"] = c5

# ---------------------------------------------------------------- C2 / C3 / C4 / C6 / C7 on part 0 of each line
c2, c3, c4, c6, c7 = {}, {}, {}, {}, {}
for line in LINES:
    ld = os.path.join(ROOT, line)
    tab = tmrev1.load_tables(ld)
    pf = parts_of(line)[0]
    base = tmrev1.compute_part(ld, pf, tab, {"checks": True})
    ref_b = tmrev1.compute_part(ld, pf, tab, {"collect": True, "collect_var": "B",
                                              "checks": False})
    # --- C2: fields=0 and direction off -> Nnp kinematics == B, hist Nnp == hist B
    c2r = tmrev1.compute_part(ld, pf, tab, {"zero_fields": True, "no_direction": True,
                                            "collect": True, "collect_var": "Nnp",
                                            "checks": False})
    pb = ref_b["pairs"]
    pn = c2r["pairs"]
    d2 = {"hist_Nnp_vs_B_rel": reldiff(c2r["hist"]["Nnp"], ref_b["hist"]["B"]),
          "ptc_p_rel": reldiff(pn["ptc_p"], pb["ptc_p"]),
          "ptc_n_rel": reldiff(pn["ptc_n"], pb["ptc_n"]),
          "mass_rel": reldiff(pn["mass"], pb["mass"]),
          "row_equal": bool(np.array_equal(pn["row"], pb["row"])),
          "b_equal": bool(np.array_equal(pn["b"], pb["b"])),
          "n_in_Nnp": c2r["n_in"]["Nnp"], "n_in_B": ref_b["n_in"]["B"]}
    c2[line] = d2

    # --- C3: exchange the two halves
    sw = tmrev1.compute_part(ld, pf, tab, {"swap": True, "checks": False})
    d3 = {}
    for var in ("N", "Nnp", "B"):
        d3[var] = reldiff(sw["hist"][var], base["hist"][var])
    d3["n_in_same"] = {v: bool(sw["n_in"][v] == base["n_in"][v]) for v in ("N", "Nnp", "B")}
    c3[line] = d3

    # --- C4: pass table -> ones gives N == Nnp exactly
    p1 = tmrev1.compute_part(ld, pf, tab, {"pass_ones": True, "checks": False})
    d4 = {"N_eq_Nnp_ones_exact": bool(np.array_equal(p1["hist"]["N"], p1["hist"]["Nnp"])),
          "N_eq_Nnp_ones_rel": reldiff(p1["hist"]["N"], p1["hist"]["Nnp"])}
    hN = base["hist"]["N"]
    hNnp = base["hist"]["Nnp"]
    d4["N0_le_Nnp0_everywhere"] = bool(np.all(hN[0] <= hNnp[0] * (1 + 1e-12)))
    d4["N1_le_Nnp1_everywhere"] = bool(np.all(hN[1] <= hNnp[1] * (1 + 1e-12)))
    c4[line] = d4

    # --- C6: 1000 pairs with good, four-vector mass
    good_idx = np.flatnonzero(pb["good"])[:1000]
    ptc_p = pb["ptc_p"][good_idx]
    ptc_n = pb["ptc_n"][good_idx]
    cosd = pb["cosd"][good_idx]
    eta_p = pb["etar_p"][good_idx]
    eta_n = pb["etar_n"][good_idx]
    mass = pb["mass"][good_idx]
    mm = float(tab["m_mu"])
    phi_n = np.arccos(np.clip(cosd, -1.0, 1.0))
    px = ptc_p + ptc_n * np.cos(phi_n)
    py = ptc_n * np.sin(phi_n)
    pz = ptc_p * np.sinh(eta_p) + ptc_n * np.sinh(eta_n)
    E = np.sqrt((ptc_p * np.cosh(eta_p)) ** 2 + mm ** 2) + \
        np.sqrt((ptc_n * np.cosh(eta_n)) ** 2 + mm ** 2)
    m4 = np.sqrt(np.maximum(E * E - px * px - py * py - pz * pz, 0.0))
    c6[line] = {"n_pairs": int(good_idx.size),
                "max_rel": reldiff(m4, mass),
                "max_abs": float(np.max(np.abs(m4 - mass)))}

    # --- C7
    dv = {"row_range_all": None, "col_range_all": None,
          "cosd_out_of_range": int(np.count_nonzero((pb["cosd"] < -1 - 1e-12) | (pb["cosd"] > 1 + 1e-12))),
          "cosd_min": float(pb["cosd"].min()), "cosd_max": float(pb["cosd"].max())}
    for var, r0 in (("B", base["diag_variants"]["B"]), ("N", base["diag_variants"]["N"])):
        dv[var] = {"b_range": r0["b_range"], "ipair_range": r0["ipair_range"],
                   "mass_in_range": r0["mass_in_range"],
                   "row_p_range": base["diag"]["row_p_range"],
                   "row_n_range": base["diag"]["row_n_range"],
                   "col_p_range": base["diag"]["col_p_range"],
                   "col_n_range": base["diag"]["col_n_range"]}
    c7[line] = dv
    print("done", line)
    sys.stdout.flush()

res["C2"] = c2
res["C3"] = c3
res["C4"] = c4
res["C6"] = c6
res["C7"] = c7

# ---------------------------------------------------------------- C8
c8 = {}
for line in LINES:
    j = json.load(open(os.path.join(SMOKE, "%s_counts.json" % line)))
    v = j["variants"]
    c8[line] = {"pairs_read": j["pairs_read"],
                "N": v["N"], "Nnp": v["Nnp"], "B": v["B"],
                "entering_N_eq_Nnp": v["N"]["pairs_in_histogram"] == v["Nnp"]["pairs_in_histogram"]}
res["C8"] = c8

with open(os.path.join(OUT, "smoke_checks.json"), "w") as f:
    json.dump(res, f, indent=1)
print("wrote smoke_checks.json")
