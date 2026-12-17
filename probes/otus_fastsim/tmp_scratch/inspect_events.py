
import json, glob, os
for rec in ["12354","12355","12356","12357"]:
    for m in ["B0","B0e"]:
        p=f"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_eval/{m}__{rec}.json"
        o=json.load(open(p,encoding="utf-8")); ev=o["evaluations"]["Bprime"]
        print(rec,m,"n_rows",ev["n_rows"],"n_a/b",ev["n_a"],ev["n_b"],"events",ev["n_events_a"],ev["n_events_b"],"sec",round(ev["timing_seconds"]["cut_total_seconds"],1))
