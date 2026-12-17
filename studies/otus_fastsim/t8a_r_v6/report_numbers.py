import json, sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V6_embed.json",encoding="utf-8"))
def stat(cells,key):
    lo=min(cells,key=lambda t:t[1][key]); hi=max(cells,key=lambda t:t[1][key])
    return {"min":round(lo[1][key],1),"min_cell":lo[0],"max":round(hi[1][key],1),"max_cell":hi[0]}
for reg,r in d["regions"].items():
    print("==",reg,"usable",r["cells_usable"],"/",r["cells_total"],"wall",round(r["wall_s"],1),"status",r["status"])
    for v in ("nominal","variation"):
        cells=[(lab,c[v]) for lab,c in r["cells"].items()]
        pk=stat(cells,"peak_pairs"); sb=stat(cells,"sideband_pairs"); ne=stat(cells,"n_eff")
        sw=sum(c[v]["sum_w"] for lab,c in r["cells"].items())
        print("  ",v,"peak",pk,"sb",sb,"neff",ne,"sum_w",round(sw,2))
    if r["blocked_cells"]:
        print("   blocked",{k:v["n_pairs_in_cell"] for k,v in r["blocked_cells"].items()},"dropped",r["n_pairs_dropped_in_skipped_cells"])
