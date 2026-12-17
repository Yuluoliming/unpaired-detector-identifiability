import json, sys
sys.stdout.reconfigure(encoding="utf-8")
for reg in ["ups1s","z"]:
    d=json.load(open("D:/otus_program_data/otus_fastsim/truth/embed_v1/manifest_%s.json"%reg,encoding="utf-8"))
    print("==",reg,"status",d["status"],"wall",d["wall_s"],"cells",d["cells_usable"],"/",d["cells_total"])
    print(" in_usable",d.get("n_pairs_in_usable_cells"),"dropped",d.get("n_pairs_dropped_in_skipped_cells"),"skipped_counts",d.get("skipped_cell_pair_counts"))
    print(" blocked",{k:(v["reason_code"],v["n_pairs_in_cell"]) for k,v in d.get("blocked_cells",{}).items()})
    for v in d["variants"]:
        print("  tot",v,d["totals"][v])
    for lab,c in sorted(d["cells"].items()):
        e=c["nominal"]
        print("  ",lab,"n_cell",c["n_pairs_in_cell"],"peak",e["peak_total"],"sb",e["sideband_total"],"out",e["n_pairs_outside_windows"],"w",round(e["sideband_weight_applied"],6),"sw",round(e["sum_w"],3),"neff",round(e["n_eff"],2))
