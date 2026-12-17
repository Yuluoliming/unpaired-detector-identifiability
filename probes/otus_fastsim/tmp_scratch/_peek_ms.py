import json
d=json.load(open(r"D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_DYJetsToLL_pairs_1m.json",encoding="utf-8"))
print(json.dumps(d.get("match_status_counts"), ensure_ascii=False, indent=1))
print("keys:", list(d.keys()))
print("n_rows", d.get("n_rows"), "under", d.get("underflow_pt"), "over", d.get("overflow_pt"), "abseta", d.get("abseta_overflow"))
