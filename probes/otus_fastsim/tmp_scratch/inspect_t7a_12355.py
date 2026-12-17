
import json
o=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval/B0__12355.json",encoding="utf-8"))
ds=o["dataset"]
for k in ["name","path","n_rows_after_split","n_rows_pass_dxy_after_split","max_shards","row_limit","truncated","n_rows_by"]:
    print(k, "=", ds.get(k))
for cut,ev in o["evaluations"].items():
    print("cut",cut,"n_rows",ev["n_rows"],"n_a",ev["n_a"],"n_b",ev["n_b"], "cut_rule", ev.get("cut_rule"))
