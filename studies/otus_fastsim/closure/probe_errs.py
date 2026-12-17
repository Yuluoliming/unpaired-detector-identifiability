import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json",encoding="utf-8"))["cases"]["conia_ups1s_nominal"]
for k in sorted(d["cells"], key=lambda s:int(s)):
    c=d["cells"][k]
    print("cell %2s rel_mu %+7.3f err_mu %s rel_sig %+8.2f err_sig %s" % (k,c["rel_mu_pct"],c["err_mu_pct"],c["rel_sigma_pct"],c["err_sigma_pct"]))
print("cells_list aggregate:", d["merged_aggregate"].get("n_cells_used_mu"))
