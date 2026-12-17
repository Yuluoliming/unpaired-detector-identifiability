import json
m=json.load(open(r"D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json",encoding="utf-8"))
print("n_rows", m["n_rows"], "pass_dxy", m["n_rows_pass_dxy"], "size", m["total_size_bytes"], "shards", m["n_shards"])
print("by_split", json.dumps(m["n_rows_by_split"]))
print("by_split_dxy", json.dumps(m["n_rows_pass_dxy_by_split"]))
print("cat", json.dumps(m["evt_gen_category"],ensure_ascii=False)[:400])
print("self_checks", json.dumps(m["self_checks"],ensure_ascii=False)[:600])
print("changes_vs_v0", json.dumps(m["changes_vs_v0"],ensure_ascii=False)[:600])
e2=json.load(open(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E2_charge_misid.json",encoding="utf-8"))
gr=e2["grid"]
print("grid type", type(gr).__name__, list(gr.keys())[:12] if isinstance(gr,dict) else len(gr))
cells=gr["cells"] if isinstance(gr,dict) and "cells" in gr else None
print("n_pairs", json.dumps(e2["n_pairs"],ensure_ascii=False)[:400])
t=e2["tables"]
print("table keys", list(t.keys())[:10] if isinstance(t,dict) else len(t))