"""Check the artifacts/ directory against the git size policy (T7a J2).

Policy: an artifact of 5 MB or less may be tracked in git. Anything larger
must stay untracked and be recorded in artifacts/LARGE_FILES.md with its size,
sha256 and a rebuild command.

Usage (from the repo root):

    .venv\Scripts\python.exe tools/check_artifacts.py
"""

from __future__ import annotations

import argparse
import hashlib
import re
import sys
from pathlib import Path

SIZE_LIMIT = 5 * 1024 * 1024
TABLE_ROW = re.compile(r"^\|\s*(?P<name>[^|]+?)\s*\|")


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def listed_files(manifest: Path) -> set[str]:
    if not manifest.exists():
        return set()
    names: set[str] = set()
    for line in manifest.read_text(encoding="utf-8").splitlines():
        match = TABLE_ROW.match(line.strip())
        if not match:
            continue
        name = match.group("name").strip().strip("`").strip()
        if not name or name.lower() == "file" or set(name) <= set("-: "):
            continue
        if name.startswith("artifacts/"):
            # The manifest may record paths relative to the repo root; the scan
            # is relative to artifacts/, so normalise both to the same form.
            name = name[len("artifacts/") :]
        names.add(name)
    return names


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifacts", default="artifacts", type=Path)
    parser.add_argument("--limit-mb", default=5.0, type=float)
    parser.add_argument("--json", action="store_true", help="print machine-readable output")
    args = parser.parse_args(argv)

    limit = int(args.limit_mb * 1024 * 1024)
    root: Path = args.artifacts
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2

    manifest = root / "LARGE_FILES.md"
    listed = listed_files(manifest)
    problems: list[str] = []
    rows: list[dict[str, object]] = []

    for path in sorted(p for p in root.rglob("*") if p.is_file()):
        rel = path.relative_to(root).as_posix()
        size = path.stat().st_size
        entry = {"file": rel, "size": size, "oversize": size > limit, "listed": rel in listed}
        rows.append(entry)
        if size > limit and rel not in listed:
            problems.append(f"{rel}: {size} bytes exceeds the limit and is not listed in LARGE_FILES.md")
        if size <= limit and rel in listed:
            problems.append(f"{rel}: listed in LARGE_FILES.md but within the size limit ({size} bytes)")

    for name in sorted(listed):
        if not (root / name).exists():
            problems.append(f"{name}: listed in LARGE_FILES.md but missing on disk")

    if args.json:
        import json

        print(json.dumps({"limit": limit, "rows": rows, "problems": problems}, indent=2))
    else:
        print(f"artifact size limit: {limit} bytes ({limit / 1024 / 1024:.1f} MB)")
        for entry in rows:
            tag = "LARGE" if entry["oversize"] else "ok"
            print(f"  {tag:5s} {entry['size']:>10d}  {entry['file']}")
        if problems:
            print("\nproblems:", file=sys.stderr)
            for problem in problems:
                print(f"  - {problem}", file=sys.stderr)
        else:
            print("\nall artifacts satisfy the policy")

    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
