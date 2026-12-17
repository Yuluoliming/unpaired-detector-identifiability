import json
from pathlib import Path
d = json.loads(Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/resolution_kernel/kernel_spec_recommended.json").read_text())
prov = d.get("provenance", {})
print("provenance keys:", list(prov.keys())[:20])
ct = prov.get("cell_table") or d.get("cell_table")
print("cell_table type:", type(ct), "len:", len(ct) if hasattr(ct, "__len__") else None)
if ct:
    print("first entry type:", type(ct[0]))
    if isinstance(ct[0], dict):
        print("keys:", list(ct[0].keys()))
        print(json.dumps(ct[0], indent=2)[:600])
    else:
        print("first:", str(ct[0])[:400])
