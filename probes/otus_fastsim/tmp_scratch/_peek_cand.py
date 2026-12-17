import csv, collections
rows = list(csv.DictReader(open(r"C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/data_inventory/opendata_candidates.csv", encoding="utf-8-sig")))
print("total rows:", len(rows))
print(collections.Counter((r["年份"], r["格式"]) for r in rows).most_common(12))
print("--- 2012 AODSIM with resonance keywords ---")
kw = ("Jpsi","JPsi","jpsi","Upsilon","upsilon","Onia","Psi2S","psi2s")
sel = [r for r in rows if r["年份"]=="2012" and "AODSIM" in r["格式"] and any(k in r["标题"] for k in kw)]
print("count:", len(sel))
for r in sel[:40]:
    print(r["record"], "|", r["标题"][:110], "|", r["事例数"], "| gen:", r["是否有gen-level信息"][:20])
print("--- 2012 reduced NanoAOD simulated ---")
sel2 = [r for r in rows if r["年份"]=="2012" and r["类型"]=="Simulated" and "约化" in r["格式"]]
for r in sel2:
    print(r["record"], "|", r["标题"][:90], "|", r["事例数"], "|", r["是否有gen-level信息"][:30])
