
import json, os
man = json.load(open("D:/otus_program_data/otus_fastsim/datasets/sim12353_muons_v1/manifest.json", encoding="utf-8"))
print("n_rows", man["n_rows"], "size", man.get("total_size_bytes"))
print("timing", man.get("timing"))
print("n_shards", man.get("n_shards"))
print("source", json.dumps(man.get("source", {}), ensure_ascii=False)[:1500])
