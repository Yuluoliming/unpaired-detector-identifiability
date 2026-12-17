# -*- coding: utf-8 -*-
import json, hashlib
from pathlib import Path
out = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify")/"T8a-r3"/"L8_fsroff_world.json"
with open(out, "r", encoding="utf-8") as fh:
    j = json.load(fh)
print("file size", out.stat().st_size, "recorded", j["output"]["bytes"])
s = json.dumps(j, indent=1, allow_nan=True)
print("dumps len", len(s.encode("utf-8")), "chars", len(s))
print("dumps with ascii False", len(json.dumps(j, indent=1, allow_nan=True, ensure_ascii=False).encode("utf-8")))
# recompute stabilised
for i in range(6):
    j["output"]["bytes"] = out.stat().st_size
    s = json.dumps(j, indent=1, allow_nan=True)
    print(i, "candidate", len(s.encode("utf-8")))
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(j, fh, indent=1, allow_nan=True)
    print("   on disk", out.stat().st_size)
    if len(s.encode("utf-8")) == out.stat().st_size and str(len(s.encode("utf-8"))) in s.split('"bytes": ')[1].split(",")[0]:
        pass
data = out.read_bytes()
print("final size", len(data), "sha256", hashlib.sha256(data).hexdigest())
print("recorded bytes", json.loads(data)["output"]["bytes"])
