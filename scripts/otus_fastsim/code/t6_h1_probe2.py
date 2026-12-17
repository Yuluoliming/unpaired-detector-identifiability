# -*- coding: utf-8 -*-
import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values.json", encoding="utf-8"))
for k in ("pass_dxy_all", "pass_dxy_eq_1"):
    s = d["r_k"]["samples"][k]
    print(k, "all keys", list(s["all"].keys()))
    print(k, "cell0", s["cells"][0])
    print(k, "outside keys", list(s["outside_grid"].keys()), s["outside_grid"])
print("n_rows", d["n_rows"], "n_rows_pass_dxy", d["n_rows_pass_dxy"])
