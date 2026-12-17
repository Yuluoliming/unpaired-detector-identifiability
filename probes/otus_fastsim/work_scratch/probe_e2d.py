import json
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4/E2_charge_misid.json", encoding="utf-8"))
for tname, tb in d["tables"].items():
    print("==", tname)
    for k in ("grid_total", "all_matched_total", "outside_grid", "largest_cell"):
        print(" ", k, "=", json.dumps(tb[k], ensure_ascii=False))
    # overall fraction
    gt = tb["grid_total"]; am = tb["all_matched_total"]
    print("  grid frac =", gt["k"]/gt["N"], " overall frac =", am["k"]/am["N"])
