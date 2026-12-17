import json, glob, os
for f in sorted(glob.glob(r"D:/otus_program_data/otus_fastsim/data_inventory/raw/D3_record1235*_scan.json")):
    d = json.load(open(f, encoding="utf-8"))
    print("="*70)
    print(os.path.basename(f), "| record", d.get("record"))
    print("title:", d.get("title"))
    print("source:", d.get("source"), "| file_key:", d.get("file_key"))
    print("num_entries:", d.get("num_entries"), "events_total:", d.get("events_total"), "partial:", d.get("partial"), "events_read:", d.get("events_read"))
    print("n_branches:", d.get("n_branches"), "has_GenPart:", d.get("has_GenPart"), "has_Muon_genPartIdx:", d.get("has_Muon_genPartIdx"))
    for k in ("cells_genmatched","cells_genmatched_extrapolated","cells_allmu"):
        if k in d:
            c = d[k]
            print(" ", k, "n_in_grid:", c.get("n_in_grid"), "scale:", c.get("scale"))
            print("   counts:", c["counts"])
    print("  scan:", d.get("scan"))
    print("  scan_extrapolated:", d.get("scan_extrapolated"))
