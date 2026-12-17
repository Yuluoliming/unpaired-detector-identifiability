import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))
res = json.load(open(os.path.join(OUT, "full_checks.json")))
LINES = ["psi2S", "Y1S", "Y2S", "Y3S"]

print("== C1 per part (all parts) ==")
for line in LINES:
    rows = res["C1_" + line]
    bad = []
    for d in rows:
        if not d["q_prod_ok"]:
            bad.append((d["part"], "q_prod"))
        if not d["pos1_ok"]:
            bad.append((d["part"], "pos1"))
        if not d["gpt_eq_pt"]:
            bad.append((d["part"], "gpt_pt", d["gpt_pt_maxabsdiff"]))
        if not d["r_ge_m2"]:
            bad.append((d["part"], "r<-2"))
    print(line, "n_parts", len(rows), "violations", bad if bad else "none",
          "max gpt-pt absdiff", max(d["gpt_pt_maxabsdiff"] for d in rows),
          "total r==-2", sum(d["n_r_exact_m2"] for d in rows),
          "good-false share B max", max(d["good_false_share_B"] for d in rows),
          "good-false share N max", max(d["good_false_share_N"] for d in rows),
          "gpt_min", min(d["gpt_min"] for d in rows))

print("\n== C2 ==")
for line in LINES:
    print(line, res["C2_" + line])

print("\n== C3 (max rel diff of the part contribution) ==")
for line in LINES:
    print(line, res["C3_" + line])

print("\n== C4 ==")
for line in LINES:
    print(line, res["C4_" + line])

print("\n== C5 ==")
for line in LINES:
    print(line, res["C5_" + line])

print("\n== C6 ==")
for line in LINES:
    print(line, res["C6_" + line])

print("\n== C7 ==")
for line in LINES:
    rows = res["C1_" + line]
    rmin = min(d["row_p_range"][0] for d in rows), max(d["row_p_range"][1] for d in rows)
    rminn = min(d["row_n_range"][0] for d in rows), max(d["row_n_range"][1] for d in rows)
    cmin = min(d["col_p_range"][0] for d in rows), max(d["col_p_range"][1] for d in rows)
    cminn = min(d["col_n_range"][0] for d in rows), max(d["col_n_range"][1] for d in rows)
    bmin = min(d["B"]["b_range"][0] for d in rows), max(d["B"]["b_range"][1] for d in rows)
    bminN = min(d["N"]["b_range"][0] for d in rows), max(d["N"]["b_range"][1] for d in rows)
    ipmin = min(d["B"]["ipair_range"][0] for d in rows), max(d["B"]["ipair_range"][1] for d in rows)
    ipminN = min(d["N"]["ipair_range"][0] for d in rows), max(d["N"]["ipair_range"][1] for d in rows)
    cosm = min(d["B"]["cosd_min"] for d in rows), max(d["B"]["cosd_max"] for d in rows)
    cosmN = min(d["N"]["cosd_min"] for d in rows), max(d["N"]["cosd_max"] for d in rows)
    allin = all(d["B"]["mass_in_range"] and d["N"]["mass_in_range"] for d in rows)
    nout = sum(d["B"]["n_cosd_out"] + d["N"]["n_cosd_out"] for d in rows)
    print(line, "row_p", rmin, "row_n", rminn, "col_p", cmin, "col_n", cminn,
          "| b_B", bmin, "b_N", bminN, "| ipair_B", ipmin, "ipair_N", ipminN,
          "| cosd_B", cosm, "cosd_N", cosmN, "n_out", nout, "mass_in_range_all", allin)

print("\n== C8 ==")
for line in LINES:
    j = res["C8_" + line]
    v = j["variants"]
    print(line, "read", j["pairs_read"],
          "| entering N", v["N"]["pairs_in_histogram"],
          "Nnp", v["Nnp"]["pairs_in_histogram"],
          "B", v["B"]["pairs_in_histogram"],
          "| sumw N %.6f Nnp %.6f B %.6f" % (v["N"]["sum_w"], v["Nnp"]["sum_w"], v["B"]["sum_w"]),
          "| sumw2 N %.6f Nnp %.6f B %.6f" % (v["N"]["sum_w2"], v["Nnp"]["sum_w2"], v["B"]["sum_w2"]),
          "| N==Nnp entering", v["N"]["pairs_in_histogram"] == v["Nnp"]["pairs_in_histogram"])
