import json, sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json",encoding="utf-8"))
print("wall_total",d["wall_s_total"],"regions",list(d["regions"]))
for reg,r in d["regions"].items():
    print("==",reg,r["status"],"usable",r["cells_usable"],"/",r["cells_total"],"wall",round(r["wall_s"],1))
    print("  consistency_all_ok",r["consistency"]["all_ok"],"files_ok",r["check"]["all_files_ok"],
          "n_files",r["check"]["n_files_checked"],"failed",len(r["check"]["failed"]))
    print("  scanned",r["n_pairs_scanned"],"valid_grid",r["n_pairs_valid_grid"],"out_of_grid",r["n_pairs_out_of_grid"],
          "in_region",r["n_pairs_in_region_cells"],"in_usable",r["n_pairs_in_usable_cells"],
          "dropped",r["n_pairs_dropped_in_skipped_cells"])
    for v,bv in r["by_variant"].items():
        print("  ",v,"peak",bv["min_peak_pairs"],"-",bv["max_peak_pairs"],"kept",bv["min_peak_pairs_kept"],"-",bv["max_peak_pairs_kept"],
              "sb",bv["sideband_pairs_total"],"sum_w",round(bv["sum_w_total"],1),"neff_min",round(bv["n_eff_min"],1),
              "outside",bv["n_pairs_outside_windows_total"])
for reg in ("psi2s","ups1s"):
    r=d["regions"][reg]
    print("== low n_eff",reg)
    rows=[]
    for lab,c in r["cells"].items():
        for v in ("nominal","variation"):
            rows.append((c[v]["n_eff"],lab,v,c[v]["peak_pairs"],c[v]["sideband_pairs"],c[v]["sum_w"]))
    rows.sort()
    for row in rows[:5]:
        print("  ",round(row[0],2),row[1],row[2],"peak",row[3],"sb",row[4],"sum_w",round(row[5],2))
