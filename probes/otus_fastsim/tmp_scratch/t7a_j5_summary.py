# -*- coding: utf-8 -*-
import json
p = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_download.json", encoding="utf-8"))
print("DOWNLOAD keys:", list(p.keys()))
print(json.dumps(p.get("totals"), ensure_ascii=False, indent=1)[:1200])
print("disk:", json.dumps(p.get("disk"), ensure_ascii=False, indent=1)[:1200])
for r in p.get("records", []):
    print(r.get("record"), r.get("key"), r.get("size_bytes"), r.get("state"), r.get("adler32_ok"), r.get("adler32"), r.get("duration_s"), r.get("mean_speed_MBps"), r.get("attempts"))
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_derive_full.json", encoding="utf-8"))
print("\nDERIVE keys:", list(d.keys()))
print(json.dumps(d.get("totals"), ensure_ascii=False, indent=1)[:900])
for r in d.get("records", []):
    print(json.dumps({k: r.get(k) for k in ("key","record","n_events_processed","tree_num_entries","n_rows","n_rows_cut_a","n_rows_cut_b","n_shards","total_size_bytes","columns_equal_12353_v1","golden_sha_match","source_adler32_ok","total_wall_s")}, ensure_ascii=False))
q = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T7a\J5_prefix_vs_full.json", encoding="utf-8"))
print("\nPREFIX keys:", list(q.keys()))
print("summary:", json.dumps(q.get("summary"), ensure_ascii=False, indent=1)[:2500])
for k, r in q.get("records", {}).items():
    print(k, "first2m_equal", r.get("same_first_2m_events",{}).get("rows_equal"), "gc", r.get("golden_check",{}).get("pass"))
