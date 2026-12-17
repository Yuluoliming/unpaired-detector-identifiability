# -*- coding: utf-8 -*-
"""T6 H1 probe: golden counts, manifest shards, npz columns (read-only)."""
import glob
import json
import numpy as np


d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values.json", encoding="utf-8"))
print("n_rows", d["n_rows"])
print("n_rows_pass_dxy", d["n_rows_pass_dxy"])
print("frac", d["n_rows_pass_dxy_fraction"])
print("split_column", d["split_column"])
print("grid", json.dumps(d["grid"], ensure_ascii=False)[:800])
m = json.load(open("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json", encoding="utf-8"))
print("manifest keys", list(m.keys()))
print("n_shards", len(m["shards"]))
print("columns", m["columns"])
print("new_columns", m["new_columns"])
print("n_rows_by_split", m["n_rows_by_split"])
print("n_rows_pass_dxy_by_split", m["n_rows_pass_dxy_by_split"])
print("shard0", m["shards"][0])
p = "D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/" + m["shards"][0]["file"]
print("first path", p)
z = np.load(p)
print("npz files", z.files)
print("dtypes", {k: (str(z[k].dtype), z[k].shape) for k in z.files})
print("artifacts", glob.glob("D:/otus_program_data/otus_fastsim/artifacts/*"))
print("golden bytes", len(open("C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/golden/golden_values.json", "rb").read()))