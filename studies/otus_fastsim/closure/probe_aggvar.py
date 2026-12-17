import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggvariants.json",encoding="utf-8"))
for k,v in d["cases"].items():
    ga=v["merged_aggregate"]
    print(k, "mu %.4f%% sigma %.4f%% cells_used %s/%s n_boot %s" % (ga["mu"]["central_pct"], ga["sigma"]["central_pct"], ga.get("n_cells_used_mu"), ga.get("n_cells_used_sigma"), v.get("n_boot")))
