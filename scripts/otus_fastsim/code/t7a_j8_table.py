"""Build the J8 (four baselines x five datasets) summary table from eval JSONs.

Usage (from the workspace root):
    repo\.venv\Scripts\python.exe code\t7a_j8_table.py [--dir verify/T7a/J8_eval] [--out verify/T7a/J8_summary_table.md]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

MODEL_ORDER = ["B0", "B0phi", "B0e", "B5"]
DATASET_ORDER = ["val", "12354", "12355", "12356", "12357"]


def _summ(path: Path) -> dict:
    obj = json.loads(path.read_text(encoding="utf-8"))
    ev = obj["evaluations"]["B"]
    c1 = ev["evaluation"]["C1"]["summary"]
    c2 = ev["evaluation"]["C2"]["summary"]
    c3 = ev["evaluation"]["C3"]["summary"]
    c4 = ev["evaluation"]["C4"]["summary"]
    return {
        "model": path.stem.split("__")[0],
        "dataset": path.stem.split("__")[1],
        "git": (obj.get("git") or {}).get("short"),
        "dirty": (obj.get("git") or {}).get("dirty"),
        "n_rows": ev["n_rows"],
        "n_a": ev["n_a"],
        "n_b": ev["n_b"],
        "exceed_f3": c1["n_cells_exceed_f3"],
        "exceed_f5": c1["n_cells_exceed_f5"],
        "c2_pass": c2["n_groups_pass"],
        "c2_groups": c2["n_groups"],
        "c3_exceed": c3["n_cells_exceed"],
        "c4_med": c4["z_median"],
        "c4_max": c4["z_max"],
        "c4_abs3": c4.get("n_cells_abs_z_gt_3"),
        "seconds": round(ev["timing_seconds"]["evaluate_seconds"], 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_eval")
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J8_summary_table.md")
    args = ap.parse_args()

    root = Path(args.dir)
    rows = [_summ(p) for p in sorted(root.glob("*.json")) if p.name.startswith(tuple(MODEL_ORDER))]
    order = {(m, d): i for i, (m, d) in enumerate((m, d) for d in DATASET_ORDER for m in MODEL_ORDER)}
    rows.sort(key=lambda r: order.get((r["model"], r["dataset"]), 999))

    lines = ["| model | dataset | rows | A / B | C1 f3/f5 | C2 | C3 | C4 z med | C4 z max | C4 |z|>3 | s |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            "| {model} | {dataset} | {n_rows:,} | {n_a:,} / {n_b:,} | {exceed_f3}/{exceed_f5} | "
            "{c2_pass}/{c2_groups} | {c3_exceed} | {c4_med:.4f} | {c4_max:.4f} | {c4_abs3} | {seconds} |".format(**r)
        )
    text = "\n".join(lines) + "\n"
    Path(args.out).write_text(text, encoding="utf-8")
    print(text)
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
