import json
for rid in ("12351","12353"):
    d = json.load(open(rf"D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record{rid}_scan.json", encoding="utf-8"))
    print(rid, "top keys:", list(d.keys()))
    for k in ("cells_genmatched","cells_allmu"):
        if k in d: print("  ", k, "keys:", list(d[k].keys()))
d = json.load(open(r"D:/otus_program_data/otus_fastsim/data_inventory/raw/record_12353.json", encoding="utf-8"))
print("record_12353 title:", d.get("metadata",{}).get("title") or d.get("title"))
print("record_12353 keys:", list(d.keys())[:20])
