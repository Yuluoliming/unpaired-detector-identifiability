"""Is the +-50 MeV gauge window a post-hoc choice? Quantify the window dependence.

The definitive artifact is results/ml/gauge_narrow_window.json: raw data and
simulation in four windows, no sideband subtraction, floor from two data halves,
identity from truth-level. This script does not choose a new window after seeing
the answer. It reports every window and a simple average over the three windows
whose background is small enough for the raw comparison (+-30, +-50, +-80 MeV);
+-150 MeV is listed separately because the background is no longer negligible.

Run: python code/ml/gauge_definition.py
"""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_narrow_window.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "gauge_definition.json"


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    rows = []
    for w, v in d["windows"].items():
        g = v["gauge"]
        rows.append({"window_MeV": float(w) * 1000, "ks": g["ks"],
                     "w1": g["w1"], "width": g["w"],
                     "n_data": v["n_data"]})
    rows.sort(key=lambda r: r["window_MeV"])
    core = [r for r in rows if r["window_MeV"] <= 80.0]
    tail = [r for r in rows if r["window_MeV"] > 80.0]
    summary = {}
    for key in ("ks", "w1", "width"):
        vals = [r[key] for r in core]
        summary[key] = {"mean": float(np.mean(vals)), "min": float(np.min(vals)),
                        "max": float(np.max(vals)), "range": float(np.max(vals) - np.min(vals))}
    rep = {
        "source": str(SRC),
        "windows": rows,
        "core_windows_MeV": [30.0, 50.0, 80.0],
        "core_summary": summary,
        "tail_window": tail,
        "headline_window_MeV": 50.0,
        "headline": {k: next(r[k] for r in rows if r["window_MeV"] == 50.0)
                     for k in ("ks", "w1", "width")},
        "reading": ("the +-50 MeV window is not special: the three core windows "
                    "span a factor of about two in KS/W1 and a factor of ten in the "
                    "width gauge, so the headline must be quoted with the window "
                    "range, not as a window-independent number"),
        "pre_registration": ("not pre-registered in the original protocol; this is "
                             "a post-hoc sensitivity table, and the paper must say so"),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1)[:2500])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
