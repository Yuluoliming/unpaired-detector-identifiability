import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E2_charge_misid.json", encoding="utf-8"))
for tname, tb in d["tables"].items():
    print("==", tname)
    print(" keys:", list(tb.keys()))
    for k, v in tb.items():
        if not isinstance(v, (list, dict)):
            print(f"  {k} = {v}")
    cells = tb.get("cells") or tb.get("grid") or []
    if cells:
        print("  n_cells", len(cells), "first:", json.dumps(cells[0], ensure_ascii=False)[:260])
