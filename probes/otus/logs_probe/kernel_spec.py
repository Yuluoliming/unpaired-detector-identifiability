import json
from pathlib import Path
for name in ("kernel_spec.json", "kernel_spec_recommended.json"):
    p = Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/resolution_kernel") / name
    d = json.loads(p.read_text())
    print("==", name, "keys:", list(d.keys()))
    for k, v in d.items():
        if isinstance(v, dict) and "points" in v:
            print("  ", k, "has points:", len(v["points"]), "sample:", v["points"][:2])
        elif isinstance(v, list):
            print("  ", k, "list len", len(v), "first:", str(v[:1])[:200])
        else:
            print("  ", k, ":", str(v)[:160])
