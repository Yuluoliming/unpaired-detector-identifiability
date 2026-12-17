"""Extra read-only checks: missing data paths, external-import availability, near-duplicate scripts.

Usage: conda run -n cms python logs/cleanup/extra_checks.py [missing|deps|sim|all]
"""
from __future__ import annotations

import ast
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = json.loads((HERE / "import_graph.json").read_text(encoding="utf-8"))
FILES = DATA["files"]
TARGET = ("scripts/", "scripts_joint/", "scripts_sota/")


def norm(p: Path) -> str:
    return p.read_bytes().decode("utf-8", "replace").replace("\r\n", "\n")


DATA_PAT = re.compile(r"(?<![\w/])(data/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*)")


def missing_data() -> None:
    print("== data/ literal paths referenced by target scripts that DO NOT exist ==")
    total = 0
    for p in sorted(FILES):
        if not p.startswith(TARGET):
            continue
        try:
            text = norm(ROOT / p)
        except OSError:
            continue
        seen = set()
        missing = []
        for m in DATA_PAT.finditer(text):
            ref = m.group(1).rstrip(".,;:)")
            if ref in seen or "{" in ref or "%" in ref:
                continue
            seen.add(ref)
            if not (ROOT / ref).exists():
                missing.append(ref)
        if missing:
            total += len(missing)
            print(f"  {p}")
            for ref in missing:
                print(f"      MISSING {ref}")
    print(f"  total missing data refs = {total}")


def deps() -> None:
    import importlib.util

    mods: dict[str, set[str]] = defaultdict(set)
    for p in sorted(FILES):
        if not p.startswith(TARGET + ("tests/",)):
            continue
        try:
            tree = ast.parse(norm(ROOT / p), filename=p)
        except (OSError, SyntaxError):
            continue
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            for name in names:
                mods[name].add(p)
    import sys as _sys
    stdlib = set(getattr(_sys, "stdlib_module_names", set()))
    local_stems = {Path(p).stem for p in FILES}
    print("== non-stdlib imports and whether they resolve in the cms env ==")
    for name in sorted(mods):
        if name in stdlib or name in local_stems:
            continue
        try:
            ok = importlib.util.find_spec(name) is not None
        except (ImportError, ValueError, ModuleNotFoundError):
            ok = False
        if not ok:
            print(f"  MISSING PACKAGE {name!r} used by: {', '.join(sorted(mods[name])[:6])}")


def tokens(text: str) -> set[str]:
    # token multiset shingling: split identifiers/operators, ignore docstrings/comments crudely
    return set(re.findall(r"[A-Za-z_][A-Za-z0-9_]{2,}|[0-9.]+|==|!=|<=|>=|\+=|-=|\*\*", text))


def sim() -> None:
    files = [p for p in sorted(FILES) if p.startswith(TARGET)]
    contents = {}
    for p in files:
        try:
            contents[p] = tokens(norm(ROOT / p))
        except OSError:
            continue
    print("== near-duplicate script pairs (token Jaccard >= 0.80, different files) ==")
    seen = set()
    pairs = []
    for i, a in enumerate(files):
        for b in files[i + 1:]:
            if a not in contents or b not in contents:
                continue
            ta, tb = contents[a], contents[b]
            if not ta or not tb:
                continue
            j = len(ta & tb) / len(ta | tb)
            if j >= 0.80:
                pairs.append((j, a, b))
    for j, a, b in sorted(pairs, reverse=True):
        print(f"  {j:.2f}  {a}  <=>  {b}")
    print(f"  pairs={len(pairs)}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which in ("missing", "all"):
        missing_data()
    if which in ("deps", "all"):
        deps()
    if which in ("sim", "all"):
        sim()
