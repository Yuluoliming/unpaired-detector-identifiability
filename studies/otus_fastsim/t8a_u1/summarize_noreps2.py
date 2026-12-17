import json, sys
p = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_u1/full_noreps2.json"
d = json.load(open(p, encoding="utf-8"))
h = d["headline"]
print("n_tests_reference", h["n_tests_reference"])
print("expected", {k: round(v,4) for k,v in h["expected_count_reference"].items()})
print("orig", h["original_t4c_k5"])
for k, v in h["counts"].items():
    print("%-34s" % k, {s: (v[s], None) for s in v})
print()
for vn, v in d["variants"].items():
    print(vn, "n_meas", v["n_measured"], "n_ge3", v["n_abs_pull_ge_3"])
    for s, ss in v["by_scope"].items():
        print("   ", s, ss["n_measured"], ss["n_abs_pull_ge_3"], "exp", round(ss.get("expected_0.27pct_x_tests") or -1,4))
print()
print("common set:", json.dumps(d["common_measured_set"]["counts"], indent=0))
print("n_common", d["common_measured_set"]["n_entries"])
print()
for vn, s in d["original_22_survival"]["by_variant"].items():
    print(vn, s["n_original_measured"], s["n_original_still_abs_pull_ge_3"], s["n_original_lost_unmeasured"])
print()
print("lost cells", d["n_cells_lost_to_storage_cut"], [ (x["state"],x["side"],x["cell"]) for x in d["cells_lost_to_storage_cut"]])
print("deg refs", d["n_degenerate_reference_fits_with_storage_cut"])
print("lowstat switch", len(d["ref_lowstat_switch_cells_with_storage_cut"]))
print("notes:")
for n in d["notes"]: print(" -", n)
