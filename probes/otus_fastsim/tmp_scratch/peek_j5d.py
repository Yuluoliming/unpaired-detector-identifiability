
import json
from pathlib import Path
d = json.loads((Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_download.json")).read_text(encoding="utf-8"))
print("totals:", json.dumps(d["totals"], indent=1)[:900])
print("disk:", json.dumps(d["disk"], indent=1)[:600])
for rec in d["records"]:
    print(rec.get("record"), rec.get("size_bytes"), rec.get("duration_s"), rec.get("mean_speed_MBps"), rec.get("adler32"), rec.get("adler32_ok"))
g = json.loads((Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J5_derive_full.json")).read_text(encoding="utf-8"))
print("\nderive keys:", list(g.keys()))
print(json.dumps({k: v for k, v in g.items() if k in ("totals", "summary", "events", "schema")}, indent=1)[:1200])
