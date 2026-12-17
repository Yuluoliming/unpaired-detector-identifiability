import json,sys
sys.stdout.reconfigure(encoding="utf-8")
d=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggregate.json",encoding="utf-8"))
for k,v in d["cases"].items():
    ga=v["merged_aggregate"]; b=v.get("bootstrap_cells") or {}
    print(k, "n_boot",v.get("n_boot"),"mu %.4f%% [%.4f,%.4f] sigma %.4f%% [%.4f,%.4f]" % (
      ga["mu"]["central_pct"], ga["mu"]["q16"], ga["mu"]["q84"], ga["sigma"]["central_pct"], ga["sigma"]["q16"], ga["sigma"]["q84"]),
      "boot n_ok", ga["mu"].get("n_ok"), "used", ga.get("n_cells_used_mu"), ga.get("n_cells_used_sigma"))
    print("   cells:", len(v["cells"]), "wall", v.get("wall_s"))
