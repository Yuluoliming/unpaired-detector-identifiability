"""Summarise the tail-budget sweep: how much does the one tunable knob move the count?

The tail fraction is the only hyperparameter that was chosen by looking at results.
PROTOCOL.md records the replay that selected it; this measures the sensitivity around
the chosen value instead of asserting the choice is harmless.
"""
import json
import pathlib

BAND = 0.10
ARMS = [
    ("0.02", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail002/hist_validation.json"),
    ("0.04", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail004/hist_validation.json"),
    ("0.06", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json"),
    ("0.08", "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail008/hist_validation.json"),
]

rows = []
for ft, path in ARMS:
    p = pathlib.Path(path)
    if not p.exists():
        print(f"  missing {path}")
        continue
    d = json.loads(p.read_text(encoding="utf-8"))
    n = 0
    ok = 0
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            n += 1
            ok += abs(r["ratio"] - 1.0) <= BAND
    rows.append({"f_tail": ft, "pass": ok, "n": n})
    print(f"  f_tail {ft}:  {ok}/{n}")

if rows:
    counts = [r["pass"] for r in rows]
    print(f"\n  count across the sweep: {counts}   spread {max(counts) - min(counts)}")
    out = {"band": BAND, "rows": rows,
           "spread": max(counts) - min(counts),
           "reading": ("the tail fraction is the only hyperparameter chosen after seeing "
                       "results; this is its measured effect on the headline count")}
    pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sweep.json").write_text(json.dumps(out, indent=1),
                                                          encoding="utf-8")
    print("wrote results/ml/tail_sweep.json")
