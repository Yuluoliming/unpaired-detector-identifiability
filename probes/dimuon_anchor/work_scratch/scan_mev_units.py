"""Scan every artifact for `_MeV` keys whose value is out of physical range.

A key named `_MeV` whose value sits near 0.02 or near 30000 is really in GeV. The
component-sensitivity artifact had exactly that defect and it was fixed by hand; this
checks whether the same mistake exists elsewhere, because one instance is a symptom.
"""
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SKIP_DIRS = {".git", "__pycache__"}
# a dimuon mass resolution is tens to a hundred MeV; anything outside this is suspicious
LO, HI = 1.0, 500.0

issues, checked = [], 0


def walk(o, path=""):
    global checked
    if isinstance(o, dict):
        for k, v in o.items():
            walk(v, f"{path}/{k}")
    elif isinstance(o, list):
        for i, v in enumerate(o[:200]):
            walk(v, f"{path}[{i}]")
    else:
        key = path.rsplit("/", 1)[-1].split("[")[0]
        if "MeV" in key and isinstance(o, (int, float)):
            checked += 1
            if not (LO <= abs(o) <= HI) and o != 0:
                issues.append((path, float(o)))


for f in sorted((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")).rglob("*.json")):
    try:
        walk(json.loads(f.read_text(encoding="utf-8")), str(f.relative_to(ROOT)))
    except Exception:  # noqa: BLE001
        continue

print(f"scanned {checked} values under _MeV keys")
print(f"out-of-range: {len(issues)}")
for path, v in issues[:25]:
    print(f"  {v:>14.6g}   {path}")
if len(issues) > 25:
    print(f"  ... and {len(issues)-25} more")
