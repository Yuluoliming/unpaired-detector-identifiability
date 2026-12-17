
import json, glob, os
for p in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/*__12354.json")):
    o=json.load(open(p,encoding="utf-8"))
    ev=o["evaluations"]["Bprime"]; m=ev["evaluation"]
    s1=m["C1"]["summary"];s2=m["C2"]["summary"];s3=m["C3"]["summary"];s4=m["C4"]["summary"]
    print(os.path.basename(p), "n:",ev["n_rows"], "n_a/b:",ev["n_a"],ev["n_b"])
    print("   C1",s1["n_cells_exceed_f3"],"/",s1["n_cells_exceed_f5"],"C2",s2["n_groups_pass"],"/",s2["n_groups"],
          "C3",s3["n_cells_exceed"], "C4 med",round(s4["z_median"],3),"max",round(s4["z_max"],3),"|z|>3",s4["n_cells_abs_z_gt_3"], "sec",round(ev["timing_seconds"]["cut_total_seconds"],1))
