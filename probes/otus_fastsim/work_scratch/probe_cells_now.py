import json, time
m = json.load(open("D:/otus_program_data/otus_fastsim/priors/biased_v1/jpsi_nofsr_biased_v1_test_manifest.json"))
a = m["anchor_window"]
print("now utc", time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()))
print("n_rows_in_window", a["n_rows_in_window"], "sum_w %.1f" % a["sum_w"], "neff_total %.1f" % a["n_eff_total"])
print("n_per_cell_16", a["n_per_cell_16"])
print("neff16", ["%.1f" % x for x in a["neff_per_cell_16"]])
print("min16 %.2f min12 %.2f" % (a["min_neff_16"], a["min_neff_12"]))
