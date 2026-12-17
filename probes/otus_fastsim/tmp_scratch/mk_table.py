
import json, glob, os
rows=[]
for p in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/*.json")):
    base=os.path.basename(p)[:-5]
    model, ds = base.split("__")
    o=json.load(open(p,encoding="utf-8")); ev=o["evaluations"]["Bprime"]; m=ev["evaluation"]
    c1=m["C1"]["summary"]; c2=m["C2"]["summary"]; c3=m["C3"]["summary"]; c4=m["C4"]["summary"]
    rows.append(dict(ds=ds, model=model, n=ev["n_rows"], na=ev["n_a"], nb=ev["n_b"],
        f3=c1["n_cells_exceed_f3"], f5=c1["n_cells_exceed_f5"], c2=c2["n_groups_pass"],
        c3=c3["n_cells_exceed"], c4=c4["z_median"], cmax=c4["z_max"],
        cz3=c4.get("n_cells_abs_z_gt_3"), t=ev["timing_seconds"]["cut_total_seconds"]))
order={"val":0,"12354":1,"12355":2,"12356":3,"12357":4}
for r in sorted(rows, key=lambda r:(order[r["ds"]], r["model"])):
    print(f'| {r["ds"]} | {r["model"]} | {r["n"]:,} | {r["na"]:,} | {r["nb"]:,} | {r["f3"]} | {r["f5"]} | {r["c2"]}/8 | {r["c3"]} | {r["c4"]:.4f} | {r["cmax"]:.3f} | {r["cz3"]} | {r["t"]:.0f} |')
