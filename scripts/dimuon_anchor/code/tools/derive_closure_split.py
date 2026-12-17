#!/usr/bin/env python3.10
"""Regenerate docs/paper_numbers/closure_split_v26.json from same_estimator_rerun.json."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "same_estimator_rerun.json"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\docs") / "paper_numbers" / "closure_split_v26.json"


def main() -> int:
    d = json.loads(SRC.read_text(encoding="utf-8"))
    tol = float(d["tolerance"])
    train = {tuple(r["cell"]) for r in d["train12_rows"]}
    per_cell = []
    for r in d["rows"]:
        key = (r["region"], int(r["ieta"]), int(r["ipt"]))
        soft = abs(float(r["ratio_soft_fit"]) - 1.0) <= tol
        hist = abs(float(r["ratio_fit_fit"]) - 1.0) <= tol
        per_cell.append({
            "region": r["region"],
            "ieta": int(r["ieta"]),
            "ipt": int(r["ipt"]),
            "in_sample": key in train,
            "ratio_soft_fit": float(r["ratio_soft_fit"]),
            "ratio_fit_fit": float(r["ratio_fit_fit"]),
            "soft_pass": bool(soft),
            "hist_pass": bool(hist),
        })
    n_total = len(per_cell)
    n_in = sum(1 for c in per_cell if c["in_sample"])
    n_out = n_total - n_in
    soft_in = sum(1 for c in per_cell if c["in_sample"] and c["soft_pass"])
    soft_out = sum(1 for c in per_cell if not c["in_sample"] and c["soft_pass"])
    hist_in = sum(1 for c in per_cell if c["in_sample"] and c["hist_pass"])
    hist_out = sum(1 for c in per_cell if not c["in_sample"] and c["hist_pass"])
    out = {
        "source": str(SRC.relative_to(ROOT)).replace("\\", "/"),
        "method": "in-sample cells are those listed in train12_rows (12 J/psi cells); pass when |ratio-1| <= 0.10; arms ratio_soft_fit and ratio_fit_fit",
        "tolerance": tol,
        "n_total": n_total,
        "n_in": n_in,
        "n_out": n_out,
        "soft_in": soft_in,
        "soft_out": soft_out,
        "soft_total": soft_in + soft_out,
        "hist_in": hist_in,
        "hist_out": hist_out,
        "hist_total": hist_in + hist_out,
        "per_cell": per_cell,
    }
    OUT.write_text(json.dumps(out, ensure_ascii=False, indent=1, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: out[k] for k in ("n_total", "n_in", "n_out", "soft_total", "hist_total")}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
