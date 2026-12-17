import json, sys
sys.stdout.reconfigure(encoding="utf-8")
for reg in ["jpsi","psi2s"]:
    try:
        d=json.load(open("D:/otus_program_data/otus_fastsim/truth/embed_v1/manifest_%s.json"%reg,encoding="utf-8"))
    except Exception as exc:
        print(reg, "MISSING", exc); continue
    print("==",reg,"status",d["status"],"wall",round(d["wall_s"],1),"cells",d["cells_usable"],"/",d["cells_total"])
    print(" in_usable",d.get("n_pairs_in_usable_cells"),"in_region",d.get("n_pairs_in_region_cells"),"dropped",d.get("n_pairs_dropped_in_skipped_cells"),"skipped",d.get("skipped_cell_pair_counts"))
    print(" blocked",{k:(v["reason_code"],v["n_pairs_in_cell"]) for k,v in d.get("blocked_cells",{}).items()})
    for v in d["variants"]:
        t=d["totals"][v]
        print("  tot",v,{k:(round(t[k],3) if isinstance(t[k],float) else t[k]) for k in ("peak_total","peak_kept","sideband_total","sideband_weight_w","sum_w","sum_w2","n_eff","n_pairs_outside_windows")})
    for lab,c in sorted(d["cells"].items()):
        for v in d["variants"]:
            e=c[v]
            print("  ",lab,v,"peak",e["peak_total"],"kept",e.get("peak_kept", e.get("peak_pairs_kept")),"sb",e["sideband_total"],"out",e["n_pairs_outside_windows"],"w",round(e["sideband_weight_applied"],6),"sw",round(e["sum_w"],3),"neff",round(e["n_eff"],2),"dev",format(e.get("rebuild_mass_dev_gev",0),".2e"),"win",e.get("window_gev"))
