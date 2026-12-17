import json,glob,sys
sys.stdout.reconfigure(encoding="utf-8")
for f in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_z_*.json"))+sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_*.json")):
    d=json.load(open(f,encoding="utf-8"))
    for k,v in d["cases"].items():
        if "smoke" in k: continue
        m=v["merged"]; fl=v.get("flag") or {}
        print("%-34s %-26s rel_mu=%+9.4f rel_sig=%+9.4f  O(mu=%8.4f sig=%7.4f) E(mu=%8.4f sig=%7.4f) wall=%s" % (
            f.split("\\")[-1], k, m["rel_mu_pct"], m["rel_sigma_pct"], m["mu_O"], m["sigma_O"], m["mu_E"], m["sigma_E"], v.get("wall_s")))
