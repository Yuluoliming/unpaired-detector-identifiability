# -*- coding: utf-8 -*-
import json, os
ROOT = r"D:\otus_program_data\otus_fastsim\datasets\sim1235x_muons_full_v1"
KEYS = ["12354_TTbar","12355_W1JetsToLNu","12356_W2JetsToLNu","12357_W3JetsToLNu"]
for k in KEYS:
    d = os.path.join(ROOT, k)
    man = json.load(open(os.path.join(d,"manifest.json"), encoding="utf-8"))
    gol = json.load(open(os.path.join(d,"golden_values.json"), encoding="utf-8"))
    print("###", k)
    print(" n_events", man.get("source",{}).get("n_events_processed"), "tree", man.get("source",{}).get("tree_num_entries"))
    print(" rows", man["n_rows"], "A", man.get("n_rows_cut_a"), "B", man.get("n_rows_cut_b"), "shards", man["n_shards"], "size", man["total_size_bytes"])
    print(" golden n_rows", gol["n_rows"], "pass", gol["n_rows_pass_dxy"]["total"])
    print(" self_checks", json.dumps(man.get("self_checks",{}), ensure_ascii=False))
    print(" golden_values_field", json.dumps(man.get("golden_values"), ensure_ascii=False)[:300])
    for tag in ("pass_dxy_all","pass_dxy_eq_1"):
        s = gol["r_k"]["samples"][tag]["all"]
        print("  ", tag, "N", s["N"], "med", s["med"], "s68", s["sigma68"], "f3", s["f3"], "f5", s["f5"])
    print(" shards", [(s["file"], s["rows"], s["size_bytes"]) for s in man["shards"]])
