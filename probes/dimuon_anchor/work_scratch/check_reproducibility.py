"""Did the reproduce.sh run reproduce the numbers, or only the checkpoints?

The closure stage completed with exit 0, but the last arm printed 22/36 where a manually
identical run had given 19/36. If the pipeline is not deterministic, then every number in
the paper is one draw from a distribution nobody has measured -- which would be a more
serious problem than any of the ones already found.

This compares each arm against the value recorded before the reproduce run.
"""
import json
import pathlib

ROOT = pathlib.Path(".")
import os
BEFORE = pathlib.Path(os.environ.get("TEMP", "/tmp")) / "ml_backup_before_repro"
BAND = 0.10

ARMS = ["v26_meanlim", "v29_seed1", "v29_seed2", "v29_prior", "v29_withz",
        "v29_ftail002", "v29_ftail004", "v29_ftail008", "v22_tight"]


def passed(path: pathlib.Path) -> tuple[int, float] | None:
    if not path.exists():
        return None
    d = json.loads(path.read_text(encoding="utf-8"))
    ratios = []
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            ratios.append(float(r["ratio"]))
    if not ratios:
        return None
    ok = sum(1 for v in ratios if abs(v - 1) <= BAND)
    return ok, len(ratios)


print(f"{'arm':16s} {'before':>10s} {'after':>10s} {'delta':>7s}")
moved = []
for a in ARMS:
    hv = f"C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/{a}/hist_validation.json"
    b = passed(BEFORE / a / "hist_validation.json")
    n = passed(ROOT / hv)
    if b is None or n is None:
        print(f"{a:16s} {'-':>10s} {'-':>10s}")
        continue
    d = n[0] - b[0]
    print(f"{a:16s} {b[0]:>4d}/{b[1]:<5d} {n[0]:>4d}/{n[1]:<5d} {d:>+7d}")
    if d != 0:
        moved.append((a, b[0], n[0]))

print(f"\n{len(moved)} of {len(ARMS)} arms changed")
if moved:
    print("  a non-zero delta means the training is not reproducible run to run")
    print("  worst:", max(moved, key=lambda x: abs(x[2] - x[1])))
