import json, sys
sys.stdout.reconfigure(encoding="utf-8")
z = json.load(open(r"C:\\Users\\AhrixMarin\\Desktop\\otus_program\\studies\\otus_fastsim\\verify\\T8a-r3\\Y4_ladder_z.json", encoding="utf-8"))
print("status", z.get("status"), "keys", list(z.keys()))
print("steps", sorted(z.get("steps", {}).keys()))
for name in ("O","Z4","Z2b_s-0.1","Z2b_s+0.1","Z4_s-0.1","Z4_s+0.1"):
    st = z.get("steps", {}).get(name)
    if not st:
        print(name, "MISSING"); continue
    print("==", name, "keys", list(st.keys()))
    f = st.get("fit_0p02")
    if isinstance(f, dict):
        print("   fit keys", list(f.keys()))
        print("   mu", f.get("mu"), "sigma", f.get("sigma"), "sigma_err", f.get("sigma_err"), "chi2_ndf", f.get("chi2_ndf"))
    else:
        print("   fit_0p02", type(f))
print("s_scan", json.dumps(z.get("s_scan", {}))[:300])
