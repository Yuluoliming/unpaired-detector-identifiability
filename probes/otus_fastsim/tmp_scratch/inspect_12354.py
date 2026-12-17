
import json
o=json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/B0__12354.json",encoding="utf-8"))
ev=o["evaluations"]["Bprime"]; m=ev["evaluation"]
print("n_rows",ev["n_rows"],"n_a",ev["n_a"],"n_b",ev["n_b"],"events",ev.get("n_events_a"),ev.get("n_events_b"))
print("collision_fraction", ev.get("event_identity",{}).get("collision_fraction") if isinstance(ev.get("event_identity"),dict) else None)
print("timing", ev["timing_seconds"])
s1=m["C1"]["summary"];s2=m["C2"]["summary"];s3=m["C3"]["summary"];s4=m["C4"]["summary"]
print("C1",s1["n_cells_exceed_f3"],s1["n_cells_exceed_f5"],"C2",s2["n_groups_pass"],"C3",s3["n_cells_exceed"],"C4",round(s4["z_median"],3),round(s4["z_max"],3),s4["n_cells_abs_z_gt_3"])
# component timings?
for c in ["C1","C2","C3","C4"]:
    t=m[c].get("timing_seconds") or m[c].get("seconds")
    print(c,"timing:",t)
print("top-level keys", list(ev.keys()))
