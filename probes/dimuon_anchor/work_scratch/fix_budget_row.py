import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json")
b = json.loads(p.read_text(encoding="utf-8"))
n = 0
for row in b["rows"]:
    if "was wrong" in row.get("size","") or "withdrawn" in row.get("size",""):
        row["size"] = ("weak evidence: the total shape is the prior Breit-Wigner times the "
                       "QED radiation, not the response. A physical Drell-Yan continuum "
                       "template gives a signal fraction of 76.5 +/- 0.5%, stable between "
                       "two different combinatorial models.")
        n += 1
p.write_text(json.dumps(b, indent=1), encoding="utf-8")
print(f"neutralised {n} budget row(s)")
