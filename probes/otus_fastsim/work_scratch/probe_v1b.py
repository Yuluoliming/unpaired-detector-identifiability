import json
d = json.load(open("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json", encoding="utf-8"))
for k in ("n_rows","n_rows_pass_dxy","n_rows_by_split","n_rows_pass_dxy_by_split","n_shards","total_size_bytes","evt_gen_category","timing","changes_vs_v0"):
    print("==", k)
    print(json.dumps(d[k], ensure_ascii=False)[:700])
