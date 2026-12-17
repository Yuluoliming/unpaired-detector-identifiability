
import json, glob, os
for p in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval_aprime/*.json")):
    o=json.load(open(p,encoding="utf-8"))
    print(os.path.basename(p), list(o["evaluations"].keys()))
    ev=o["evaluations"]["Aprime"]; m=ev["evaluation"]
    s1=m["C1"]["summary"]; s3=m["C3"]["summary"]
    print("   n_rows",ev["n_rows"],"n_a/b",ev["n_a"],ev["n_b"],"C1 f3/f5",s1["n_cells_exceed_f3"],"/",s1["n_cells_exceed_f5"],
          "C1 cells f3",len(s1.get("exceed_cells_f3") or []), "C3", s3.get("n_cells_exceed"))
    print("   extra components:", [k for k in m.keys() if k.startswith("C")])
