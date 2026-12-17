import json, pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/paired/results.json")
if p.exists():
    d = json.loads(p.read_text(encoding="utf-8"))
    print("paired status:", d.get("status"), "samples:", list(d.get("samples",{}).keys()), "wall:", round(d.get("total_wall_seconds") or 0,1))
p2 = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/forward_budget/results.json")
print("fwd final exists:", p2.exists())
p3 = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/bench_information/unpaired/results.json")
print("unpaired final exists:", p3.exists())
