
import json
agg=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_matrix.json",encoding="utf-8"))
print("| dataset | model | n_rows | n_a | n_b | C1 f3 | C1 f5 | C2 pass | C3 | C4 med | C4 max | C4 |z|>3 | t (s) |")
for ds in ["val","12354","12355","12356","12357"]:
    for r in [x for x in agg["rows"] if x["dataset"]==ds]:
        c1=r["C1"]; c2=r["C2"]; c3=r["C3"]; c4=r["C4"]
        print("|",ds,"|",r["model"],"|",f"{r['n_rows']:,}","|",f"{r['n_a']:,}","|",f"{r['n_b']:,}","|",
              c1["n_cells_exceed_f3"],"|",c1["n_cells_exceed_f5"],"|",f"{c2['n_groups_pass']}/8","|",c3["n_cells_exceed"],"|",
              round(c4["z_median"],4),"|",round(c4["z_max"],3),"|",c4["n_cells_abs_z_gt_3"],"|",round(r["total_seconds"],1),"|")
print()
print("exceed cells detail")
for r in agg["rows"]:
    print(r["dataset"], r["model"], "C1f3", r["C1"].get("exceed_cells_f3"), "C1f5", r["C1"].get("exceed_cells_f5"), "C3", r["C3"].get("exceed_cells"), "C2 pass", r["C2"].get("passing_groups"))
