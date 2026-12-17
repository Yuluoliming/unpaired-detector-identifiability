"""HDREV1: assemble A_counts.json (SPEC 3.3) from the two per-file counters."""
import json
import os

OUT = os.path.dirname(os.path.abspath(__file__))

out = {}
for tag in ("B", "C"):
    with open(os.path.join(OUT, f"X_counts_{tag}.json"), encoding="utf-8") as f:
        c = json.load(f)
    out[tag] = {"events": int(c["events"]), "two_muons": int(c["two_muons"]),
                "in_acceptance": int(c["in_acceptance"]),
                "rows": {k: int(v) for k, v in c["rows"].items()}}

with open(os.path.join(OUT, "A_counts.json"), "w", encoding="utf-8") as f:
    json.dump(out, f, indent=1)
print(json.dumps(out, indent=1))
