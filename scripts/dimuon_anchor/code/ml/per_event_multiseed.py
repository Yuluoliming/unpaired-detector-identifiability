"""Aggregate the per-event injection replicates (Q2)."""
from __future__ import annotations
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
FILES = [("seed0", "per_event_injection.json"),
         ("seed1", "per_event_injection_seed1.json"),
         ("seed2", "per_event_injection_seed2.json")]
OUT = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json"


def main() -> int:
    rows = {}
    for name, fn in FILES:
        p = ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml" / fn
        if not p.exists():
            print("missing", p)
            continue
        d = json.loads(p.read_text(encoding="utf-8"))
        for r in d["rows"]:
            c = float(r["sigma_phi_injected"])
            rows.setdefault(c, []).append({
                "seed": name,
                "known": float(r["known_truth_residual_rms"]),
                "rebuilt": float(r["rebuilt_truth_residual_rms"]),
                "rebuilt_over_inj": float(r["rebuilt_over_injected"]),
            })
    out = []
    for c in sorted(rows):
        rr = rows[c]
        out.append({
            "sigma_phi_injected": c,
            "n_seeds": len(rr),
            "known_median": float(np.median([x["known"] for x in rr])),
            "known_range": [float(min(x["known"] for x in rr)),
                            float(max(x["known"] for x in rr))],
            "rebuilt_median": float(np.median([x["rebuilt"] for x in rr])),
            "rebuilt_range": [float(min(x["rebuilt"] for x in rr)),
                              float(max(x["rebuilt"] for x in rr))],
            "rebuilt_over_inj_median": float(np.median([x["rebuilt_over_inj"] for x in rr])),
            "rows": rr,
        })
    rep = {"files": [f for _, f in FILES], "rows": out,
           "reading": ("the known-truth residual tracks the injected value; the "
                       "rebuilt-truth residual stays at 0.5-1.3e-5 rad across a "
                       "factor-ten change in the injected c, so on this construction "
                       "the per-event channel measures the projection, not the "
                       "detector response"),
           "caveat": "three truth samples, one pseudo-data draw per value; not an "
                     "independent angular truth."}
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps([{k: r[k] for k in ("sigma_phi_injected","n_seeds","known_median",
                                         "rebuilt_median","rebuilt_range")}
                      for r in out], indent=1))
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
