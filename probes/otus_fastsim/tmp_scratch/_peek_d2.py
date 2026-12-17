import json
d = json.load(open(r"D:/otus_program_data/otus_fastsim/data_inventory/raw/D2_wildcard_counts.json", encoding="utf-8"))
print(json.dumps(d, ensure_ascii=False)[:3000])
