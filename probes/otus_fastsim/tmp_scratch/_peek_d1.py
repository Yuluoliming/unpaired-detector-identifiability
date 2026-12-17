import json, glob, os
for f in sorted(glob.glob(r"D:/otus_program_data/otus_fastsim/data_inventory/raw/D1_cells_*.json")):
    d = json.load(open(f, encoding="utf-8"))
    s = sum(sum(r) for r in d["counts"])
    print(os.path.basename(f))
    print("  dataset:", d.get("dataset"), "| n_rows:", d.get("n_rows"))
    print("  sum(counts):", s, "| n_in_grid:", d.get("n_in_grid"))
    print("  under/over/abseta_ovf:", d.get("underflow_pt"), d.get("overflow_pt"), d.get("abseta_overflow"))
    print("  pt_range:", [round(x,3) for x in d["pt_range"]], "| eta_range:", [round(x,3) for x in d["abseta_range"]])
    print("  keys:", list(d.keys()))
    print("  counts:", d["counts"])
