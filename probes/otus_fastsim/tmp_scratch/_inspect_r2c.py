import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W5_z_fsr.json", encoding="utf-8"))
print("cell_sets:", d["cell_sets"])
print("s_scan n_points", d["s_scan"]["n_points"], "s_values", d["s_scan"]["s_values"][:5], "...")
print("row0:", d["s_scan"]["rows"][0])
print("s_star_width", d["s_scan"]["s_star_width"])
print("generators keys/meta:")
for k, v in d["generators"].items():
    print("  ", k, type(v).__name__, list(v.keys()) if isinstance(v, dict) else v)
    if isinstance(v, dict):
        for kk, vv in v.items():
            if not isinstance(vv, (dict, list)):
                print("      ", kk, "=", vv)
print("qed_off sample alt:", d["qed_off"]["sample"], d["qed_off"]["n_stored"], d["qed_off"]["mean_1mx"], d["qed_off"]["mean_1mx_on"])
print()
w3 = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2/W3_upsilon_full.json", encoding="utf-8"))
print("W3 TOP:", list(w3.keys()))
for k in list(w3.keys()):
    v = w3[k]
    print("--", k, type(v).__name__, len(v) if hasattr(v,'__len__') else '')
    if isinstance(v, dict):
        print("   keys:", list(v.keys())[:25])
