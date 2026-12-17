import json
g1 = json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4b/G1_settings_test.json", encoding="utf-8"))
for k in ("qed_off", "qed_on"):
    x = g1["control_test"]["runs"][k]
    print(k, "rows", x["n_rows"], "frac_m<3.0", x["frac_m_lt_3p0"], "frac_m<2.9", x["frac_m_lt_2p9"], "mean_ng", x["mean_n_fsr_gamma"], "frac>=1", x["frac_events_with_fsr_gamma"])
