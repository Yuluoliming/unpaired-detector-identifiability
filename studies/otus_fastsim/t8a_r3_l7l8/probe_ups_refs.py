import json, glob, sys
sys.stdout.reconfigure(encoding="utf-8")
for f in sorted(glob.glob(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_e_ups1s_*.json")):
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print(f, "ERR", e); continue
    print(f.split("\\")[-1], "| n_os", d.get("n_os"), "| n_ent", d.get("n_entries"), "| sum_w", d.get("sum_weight"), "| n_sel", d.get("n_selected_pairs"), "| tag", d.get("window_variant"), d.get("kernel_variant"))
print()
for f in sorted(glob.glob(r"verify/T8a*/U6_O_chains*.json")) + sorted(glob.glob(r"verify/T8a*/U6_chains*.json")):
    try:
        d = json.load(open(f, encoding="utf-8"))
    except Exception as e:
        print(f, "ERR", e); continue
    print(f.split("\\")[-1], "| n_os", d.get("n_os"), "| regions", {k: v.get("n_entries") for k, v in (d.get("regions") or {}).items()})
