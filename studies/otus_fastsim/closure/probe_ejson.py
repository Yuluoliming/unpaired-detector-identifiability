import json,glob,sys
sys.stdout.reconfigure(encoding="utf-8")
for f in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_e_*.json")):
    d=json.load(open(f,encoding="utf-8"))
    print(f.split("\\")[-1], "| ncells=%d entries=%s sumw=%s sel=%s denom=%s wall=%s seeds=%s" % (
        len(d.get("embed_cells") or {}), d.get("n_entries"), d.get("sum_weight"),
        (d.get("embed_diag") or {}).get("n_selected"), (d.get("embed_diag") or {}).get("n_input"),
        d.get("wall_s"), {k:v for k,v in (d.get("seeds") or {}).items()}))
print()
for f in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_chains.json")):
    d=json.load(open(f,encoding="utf-8"))
    print(f, list(d.keys())[:12])
