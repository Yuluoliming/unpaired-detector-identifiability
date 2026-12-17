
import json
for name in ["B0__val","B0phi__val"]:
    p = f"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/{name}.json"
    o = json.load(open(p, encoding="utf-8"))
    ev = o["evaluations"]["Bprime"]
    m = ev["evaluation"]
    print(name, o["git"], "prereg:", o["prereg"]["version"], o["prereg"]["sha256"][:12])
    print("  cut:", ev["cut"], "| caliber:", ev["caliber"]["id"], "| n_rows:", ev["n_rows"], "n_a/b:", ev["n_a"], ev["n_b"], "| events:", ev.get("n_events_a"), ev.get("n_events_b"))
    for c in ["C1","C2","C3","C4"]:
        s = m[c]["summary"]
        print("  ", c, {k: s.get(k) for k in ["n_cells","n_cells_exceed_f3","n_cells_exceed_f5","n_groups","n_groups_pass","n_cells_exceed","z_median","z_max","z_max_abs","n_cells_abs_z_gt_3"] if k in s})
    print("  total_seconds:", ev["timing_seconds"])
