import json,sys
sys.stdout.reconfigure(encoding="utf-8")
for f in ("U6_closure_ups1s_aggnos.json","U6_closure_ups1s_aggvariants.json"):
    d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/"+f,encoding="utf-8"))
    for k,v in d["cases"].items():
        ga=v["merged_aggregate"]
        print("%-28s %-24s mu %+8.4f%% sigma %+8.4f%% used %s/%s" % (f,k,ga["mu"]["central_pct"],ga["sigma"]["central_pct"],ga.get("n_cells_used_mu"),ga.get("n_cells_used_sigma")))
