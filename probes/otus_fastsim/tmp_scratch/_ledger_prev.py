import json, os, glob
for fn in sorted(glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/figures/otus_fastsim/progress_2026-11-07/_sources_*.json")):
    if fn.endswith("_sources_fig1_index.json"):
        continue
    d = json.load(open(fn, encoding="utf-8"))
    for k, r in d.get("items", {}).items():
        if r.get("revision"):
            print(fn.split("_sources_")[-1], k, "| rev:", r["revision"][:60], "| prev:", r.get("previous"))
