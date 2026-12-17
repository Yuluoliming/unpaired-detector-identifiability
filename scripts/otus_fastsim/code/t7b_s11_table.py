#!/usr/bin/env python
"""Summarise T7b S11 eval JSONs into a markdown table + compact JSON."""
from __future__ import annotations

import argparse
import json
from pathlib import Path


def summarise(path: Path, cut: str = "Bprime") -> dict | None:
    obj = json.loads(path.read_text(encoding="utf-8"))
    block = (obj.get("evaluations") or {}).get(cut)
    if not block or not isinstance(block.get("evaluation"), dict):
        return None
    ev = block["evaluation"]
    c1 = ev["C1"]["summary"]
    c2 = ev["C2"]["summary"]
    c3 = ev["C3"]["summary"]
    c4 = ev["C4"]["summary"]
    ds = obj.get("dataset") or {}
    model = obj.get("model") or {}
    return {
        "model": model.get("name"),
        "dataset": ds.get("name"),
        "record": ds.get("record"),
        "split": ds.get("split"),
        "kind": ds.get("kind"),
        "n_rows": block.get("n_rows"),
        "n_a": block.get("n_a"),
        "n_b": block.get("n_b"),
        "n_events_a": block.get("n_events_a"),
        "n_events_b": block.get("n_events_b"),
        "c1_f3": c1.get("n_cells_exceed_f3"),
        "c1_f5": c1.get("n_cells_exceed_f5"),
        "c2_pass": c2.get("n_groups_pass"),
        "c2_groups": c2.get("n_groups"),
        "c3": c3.get("n_cells_exceed"),
        "c4_median": c4.get("z_median"),
        "c4_max": c4.get("z_max"),
        "c4_abs_gt_3": c4.get("n_cells_abs_z_gt_3"),
        "seconds": (block.get("timing_seconds") or {}).get("cut_total_seconds"),
        "git": (obj.get("git") or {}).get("commit"),
        "dirty": (obj.get("git") or {}).get("dirty"),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_eval")
    ap.add_argument("--cut", default="Bprime")
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_table.json")
    ap.add_argument("--md", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S11_table.md")
    args = ap.parse_args()

    rows = []
    for path in sorted(Path(args.dir).glob("*.json")):
        row = summarise(path, args.cut)
        if row is None:
            continue
        rows.append(row)
    rows.sort(key=lambda r: (r["kind"] != "val", r["dataset"] or "", r["model"] or ""))
    Path(args.out).write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")

    def i(value):
        return "-" if value is None else f"{value:,}"

    def f(value):
        return "-" if value is None else f"{value:.4f}"

    lines = [
        "| 模型 | 数据集 | n_rows | n_a | n_b | C1 f3 | C1 f5 | C2 | C3 | C4 中位 | C4 最大 | |z|>3 | s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        seconds = row.get("seconds")
        lines.append(
            "| {model} | {dataset} | {n_rows} | {n_a} | {n_b} | {c1_f3} | {c1_f5} | {c2_pass}/{c2_groups} | "
            "{c3} | {c4_median} | {c4_max} | {c4_abs_gt_3} | {seconds} |".format(
                model=row.get("model"),
                dataset=row.get("record") or row.get("dataset"),
                n_rows=i(row.get("n_rows")),
                n_a=i(row.get("n_a")),
                n_b=i(row.get("n_b")),
                c1_f3=row.get("c1_f3"),
                c1_f5=row.get("c1_f5"),
                c2_pass=row.get("c2_pass"),
                c2_groups=row.get("c2_groups"),
                c3=row.get("c3"),
                c4_median=f(row.get("c4_median")),
                c4_max=f(row.get("c4_max")),
                c4_abs_gt_3=row.get("c4_abs_gt_3"),
                seconds="-" if seconds is None else f"{seconds:.0f}",
            )
        )
    Path(args.md).write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps({"rows": len(rows), "out": args.out, "md": args.md}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
