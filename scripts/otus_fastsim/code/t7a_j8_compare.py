"""Compare two J8 eval JSONs field by field (used for the B5 vs B0e identity check).

Usage (workspace root):
    repo\\.venv\\Scripts\\python.exe code\\t7a_j8_compare.py <a.json> <b.json> [--out OUT]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

# (label, path relative to evaluations.B)
FIELDS = [
    ("n_rows", ("n_rows",)),
    ("n_a", ("n_a",)),
    ("n_b", ("n_b",)),
    ("C1.exceed_f3", ("evaluation", "C1", "summary", "n_cells_exceed_f3")),
    ("C1.exceed_f5", ("evaluation", "C1", "summary", "n_cells_exceed_f5")),
    ("C1.delta_f3", ("evaluation", "C1", "summary", "delta_f3")),
    ("C2.pass", ("evaluation", "C2", "summary", "n_groups_pass")),
    ("C3.exceed", ("evaluation", "C3", "summary", "n_cells_exceed")),
    ("C4.z", ("evaluation", "C4", "summary", "z")),
    ("C4.z_median", ("evaluation", "C4", "summary", "z_median")),
    ("C4.z_max", ("evaluation", "C4", "summary", "z_max")),
]


def _get(obj, path):
    for key in path:
        if not isinstance(obj, dict) or key not in obj:
            return None
        obj = obj[key]
    return obj


def _diff(a, b, path=""):
    """Return list of (path, a, b) for numeric leaves that differ."""
    out = []
    if isinstance(a, dict) and isinstance(b, dict):
        for k in sorted(set(a) | set(b)):
            out.extend(_diff(a.get(k), b.get(k), f"{path}.{k}" if path else k))
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [(path + ".len", len(a), len(b))]
        for i, (x, y) in enumerate(zip(a, b)):
            out.extend(_diff(x, y, f"{path}[{i}]"))
        return out
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        if a != b:
            out.append((path, a, b))
        return out
    if a != b:
        out.append((path, a, b))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("a")
    ap.add_argument("b")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    ja = json.loads(Path(args.a).read_text(encoding="utf-8"))
    jb = json.loads(Path(args.b).read_text(encoding="utf-8"))
    ea, eb = ja["evaluations"]["B"], jb["evaluations"]["B"]
    rows = []
    for label, path in FIELDS:
        va, vb = _get(ea, path), _get(eb, path)
        rows.append({"field": label, "a": va, "b": vb, "equal": va == vb})
    diffs = _diff(ea["evaluation"], eb["evaluation"])
    result = {
        "a": args.a,
        "b": args.b,
        "sha256_a": __import__("hashlib").sha256(Path(args.a).read_bytes()).hexdigest(),
        "sha256_b": __import__("hashlib").sha256(Path(args.b).read_bytes()).hexdigest(),
        "fields": rows,
        "n_evaluation_differences": len(diffs),
        "differences": diffs[:50],
    }
    text = json.dumps(result, indent=1, ensure_ascii=False)
    if args.out:
        Path(args.out).write_text(text + "\n", encoding="utf-8")
    print(json.dumps({r["field"]: (r["equal"], r["a"] if not r["equal"] else None) for r in rows}, indent=1))
    print("n_evaluation_differences =", len(diffs))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
