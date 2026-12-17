"""Read-only static evidence engine for the scripts/tests cleanup audit.

Builds:
  * import graph among tracked repo Python files (bare-name imports resolved by stem,
    relative imports resolved by package layout, package-qualified imports by dotted name)
  * one unimported / unresolved-import / duplicate-content / reference analysis
  * per-file metadata: last git touch date, main guard, argparse, line count, output hints
  * test metadata: test counts, assertion counts, imported modules

Writes only  logs/cleanup/import_graph.json  (this file itself lives under logs/cleanup).

Usage:  conda run -n cms python logs/cleanup/import_graph.py
"""
from __future__ import annotations

import ast
import hashlib
import json
import os
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
OUT = Path(__file__).resolve().parent / "import_graph.json"

TARGET_TOPDIRS = (
    "scripts",
    "scripts_joint",
    "scripts_sota",
    "tests",
    "experiments",
    "scaffold",
    "debug_nan",
    "deliverables",
)
LIBRARY_TOPDIRS = ("utilityFunctions", "litreview", "pilot_delphes", "dataGenerationCode")
SNAPSHOT_TOPDIRS = ("outputs",)  # tracked copies, only for duplicate detection

EXTERNAL_MODULES = set(getattr(sys, "stdlib_module_names", set())) | {
    "numpy", "np", "torch", "torchvision", "h5py", "yaml", "uproot", "awkward",
    "matplotlib", "mpl_toolkits", "seaborn", "scipy", "sklearn", "pandas", "tqdm",
    "PIL", "ROOT", "cppyy", "numba", "particle", "hepunits", "fastjet", "pyhepmc",
    "pyjet", "energyflow", "vector", "tensorflow", "keras", "statsmodels", "iminuit",
    "xgboost", "shap", "dask", "joblib", "pytest", "pytest_benchmark", "optuna",
    "geomloss", "ot", "pot", "cv2", "hdf5plugin", "lz4", "zstandard", "click",
    "rich", "psutil", "GPUtil", "pynvml", "coverage", "IPython", "ipywidgets",
    "notebook", "nbformat", "graphviz", "pydot", "tabulate", "colorama", "requests",
    "urllib3", "six", "setuptools", "packaging", "typing_extensions", "filelock",
    "safetensors", "accelerate", "einops", "timm", "transformers", "datasets",
    "wrapt", "pkg_resources", "distutils", "imp", "commands",
}


def run_git(*args: str) -> str:
    proc = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8", errors="replace"
    )
    if proc.returncode != 0:
        raise RuntimeError(f"git {' '.join(args)} failed: {proc.stderr[:500]}")
    return proc.stdout


def tracked_files() -> list[str]:
    out = run_git("ls-files", "-z")
    return [p for p in out.split("\0") if p]


def last_touch_dates() -> tuple[dict[str, str], dict[str, dict]]:
    """First date a path is listed in `git log --name-only` == its last touch date."""
    out = run_git(
        "log",
        "--date=short",
        "--format=@@%h %ad %s",
        "--name-only",
        "--no-renames",
        "HEAD",
    )
    dates: dict[str, str] = {}
    commits: dict[str, dict] = {}
    meta = None
    for raw in out.splitlines():
        line = raw.strip()
        if not line:
            continue
        if line.startswith("@@"):
            parts = line[2:].split(" ", 2)
            meta = {"hash": parts[0], "date": parts[1], "subject": parts[2] if len(parts) > 2 else ""}
            continue
        if meta and line not in dates:
            dates[line] = meta["date"]
            commits[line] = meta
    return dates, commits


def norm_text(p: Path) -> str:
    raw = p.read_bytes()
    text = raw.decode("utf-8", errors="replace").replace("\r\n", "\n").replace("\r", "\n")
    return text


def md5(s: str) -> str:
    return hashlib.md5(s.encode("utf-8", errors="replace")).hexdigest()


def collapse(s: str) -> str:
    return re.sub(r"\s+", " ", s).strip()


def module_stems(py_paths: list[str]) -> dict[str, list[str]]:
    stems: dict[str, list[str]] = defaultdict(list)
    for rel in py_paths:
        stem = Path(rel).stem
        if stem != "__init__":
            stems[stem].append(rel)
    return stems


def dotted_names(rel: str) -> list[str]:
    """Candidate dotted module names for a repo file relative to repo root."""
    parts = rel.replace("\\", "/").split("/")
    if not parts[-1].endswith(".py"):
        return []
    stem = parts[-1][:-3]
    dirs = parts[:-1]
    names = []
    if stem != "__init__":
        names.append(stem)
    # dotted from every suffix of the directory path, e.g. scripts_joint.upsilon.decode_prior
    for i in range(len(dirs)):
        base = ".".join(dirs[i:])
        if stem == "__init__":
            names.append(base)
        else:
            names.append(base + "." + stem)
    return names


def is_pkg_dir(rel_dir: str) -> bool:
    return (ROOT / rel_dir / "__init__.py").is_file()


def parse_py(rel: str) -> dict:
    path = ROOT / rel
    info = {
        "path": rel,
        "lines": 0,
        "bytes": 0,
        "parse_error": None,
        "imports": [],  # raw
        "has_main_guard": False,
        "has_argparse": False,
        "docstring": "",
        "functions": 0,
        "classes": 0,
        "toplevel_run_calls": 0,
        "test_classes": [],
        "test_methods": 0,
        "tests_without_assert": [],
        "assertions": 0,
        "undefined_pyflakes": [],
    }
    try:
        text = norm_text(path)
    except OSError as exc:
        info["parse_error"] = f"read: {exc}"
        return info
    info["lines"] = text.count("\n") + (0 if text.endswith("\n") else 1)
    info["bytes"] = len(text.encode("utf-8", "replace"))
    try:
        tree = ast.parse(text, filename=rel)
    except SyntaxError as exc:
        info["parse_error"] = f"SyntaxError: {exc}"
        return info
    info["docstring"] = (ast.get_docstring(tree) or "").split("\n")[0][:200]
    info["has_argparse"] = "import argparse" in text or "argparse" in text
    for node in tree.body:
        if isinstance(node, ast.If):
            test = node.test
            # if __name__ == "__main__"
            if isinstance(test, ast.Compare) and any(
                isinstance(n, ast.Name) and n.id == "__name__" for n in [test.left]
            ):
                info["has_main_guard"] = True
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            info["functions"] += 1
        if isinstance(node, ast.ClassDef):
            info["classes"] += 1
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call):
            info["toplevel_run_calls"] += 1
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                info["imports"].append(
                    {"kind": "import", "module": alias.name, "name": None,
                     "asname": alias.asname, "level": 0, "lineno": node.lineno}
                )
        elif isinstance(node, ast.ImportFrom):
            info["imports"].append(
                {"kind": "from", "module": node.module, "name": None,
                 "names": [a.name for a in node.names], "level": node.level,
                 "lineno": node.lineno}
            )
    # test structure
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef):
            bases = [getattr(b, "id", getattr(b, "attr", "")) for b in node.bases]
            methods = [m.name for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
            tmethods = [m for m in methods if m.startswith("test")]
            if tmethods or "TestCase" in bases:
                info["test_classes"].append({"name": node.name, "tests": tmethods})
                info["test_methods"] += len(tmethods)
                for m in node.body:
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef)) and m.name.startswith("test"):
                        n_assert = sum(
                            1
                            for n in ast.walk(m)
                            if isinstance(n, ast.Assert)
                            or (
                                isinstance(n, ast.Call)
                                and isinstance(n.func, ast.Attribute)
                                and n.func.attr.startswith("assert")
                                or isinstance(n, ast.Call)
                                and isinstance(n.func, ast.Name)
                                and n.func.id.startswith("assert")
                            )
                        )
                        info["assertions"] += n_assert
                        if n_assert == 0:
                            info["tests_without_assert"].append(m.name)
    return info


def resolve_import(importer: str, imp: dict, stem_index: dict, dotted_index: dict) -> list[dict]:
    """Return list of {target, how, external, unresolved_name}."""
    out: list[dict] = []

    def add(target, how):
        out.append({"target": target, "how": how, "external": False})

    if imp["kind"] == "from" and imp["level"] > 0:
        base = Path(importer).parent
        for _ in range(imp["level"] - 1):
            base = base.parent
        mod = imp["module"] or ""
        parts = mod.split(".") if mod else []
        target_dir = base.joinpath(*parts) if parts else base
        cand_file = ROOT / target_dir.with_suffix(".py")
        cand_pkg = ROOT / target_dir / "__init__.py"
        if cand_file.is_file():
            add(str(target_dir.with_suffix(".py")).replace("\\", "/"), "relative")
        elif cand_pkg.is_file():
            add(str(target_dir / "__init__.py").replace("\\", "/"), "relative-package")
        for name in imp.get("names", []):
            sub = ROOT / target_dir / (name + ".py")
            if sub.is_file():
                add(str(target_dir / (name + ".py")).replace("\\", "/"), "relative-submodule")
        return out or [{"target": None, "how": "relative", "external": False,
                        "unresolved_name": (mod or ".")}]

    mod = imp["module"] or (imp.get("names") or [None])[0]
    if not mod:
        out.append({"target": None, "how": "from", "external": False, "unresolved_name": "?"})
        return out
    mod = mod.lstrip(".")
    # 1. dotted match
    if mod in dotted_index:
        target = dotted_index[mod]
        if isinstance(target, list):
            for t in target:
                add(t, "dotted")
        else:
            add(target, "dotted")
        # submodule of a package
        for name in imp.get("names", []):
            submod = mod + "." + name
            if submod in dotted_index:
                t = dotted_index[submod]
                for tt in t if isinstance(t, list) else [t]:
                    add(tt, "dotted-submodule")
        return out
    # 2. bare stem
    head = mod.split(".")[0]
    if imp["kind"] == "import" and "." in mod:
        # e.g. import scripts_joint.upsilon.foo -> try full dotted, then head
        if mod in dotted_index:
            return out
    candidates = stem_index.get(head, [])
    if candidates:
        for t in candidates:
            add(t, "basename")
        return out
    if head in EXTERNAL_MODULES or mod in EXTERNAL_MODULES:
        return [{"target": None, "how": "external", "external": True, "unresolved_name": mod}]
    return [{"target": None, "how": "from", "external": False, "unresolved_name": mod}]


CORPUS_GLOBS = [
    "memory.md",
    "CLAUDE.md",
    "README.md",
    "README_MPS.md",
    "restart-dsh-web.ps1",
    "docs/**/*",
    "litreview/**/*",
    "configs/**/*",
    "configs_joint/**/*",
    "configs_sota/**/*",
    "configs_priors/**/*",
    "logs/*.ps1",
    "logs/*.log",
    "logs/*.txt",
    "logs/*.out",
    "logs/*.err",
    ".agents/**/*",
    "deliverables/**/*",
]


def build_corpus(tracked: list[str]) -> dict[str, str]:
    corpus: dict[str, str] = {}
    tracked_set = set(tracked)
    for pattern in CORPUS_GLOBS:
        for p in sorted(ROOT.glob(pattern)):
            rel = p.relative_to(ROOT).as_posix()
            if p.is_dir():
                continue
            if rel not in tracked_set and not rel.startswith("logs/"):
                continue
            if p.suffix.lower() not in {".md", ".txt", ".yaml", ".yml", ".json", ".ps1", ".sh", ".rst", ".ipynb", ".log", ".out", ".err"}:
                continue
            try:
                corpus[rel] = norm_text(p)
            except OSError:
                pass
    for rel in tracked:
        if rel.lower().endswith((".sh", ".ps1")) and rel not in corpus:
            try:
                corpus[rel] = norm_text(ROOT / rel)
            except OSError:
                pass
    # commit messages: weaker evidence that a file was ever touched/run
    corpus["<git-commit-messages>"] = run_git("log", "--format=%B%n@@@")
    return corpus


def ref_scan(py_rel: str, corpus: dict[str, str], py_texts: dict[str, str]) -> dict:
    basename = Path(py_rel).name
    stem = Path(py_rel).stem
    if stem == "__init__":
        return {"path": 0, "filename": 0, "stem": 0, "sources": {}, "py_text": [],
                "memory_stem": 0, "docs_stem": 0, "configs_stem": 0, "scripts_stem": 0,
                "logs_stem": 0, "readme_stem": 0, "commit_stem": 0, "deliverables_stem": 0,
                "log_invocations": 0, "memory_lines": []}
    path_pat = re.compile(re.escape(py_rel))
    name_pat = re.compile(re.escape(basename))
    stem_pat = re.compile(r"(?<![\w.])" + re.escape(stem) + r"(?![\w])")
    res = {"path": 0, "filename": 0, "stem": 0, "sources": {},
           "memory_stem": 0, "docs_stem": 0, "configs_stem": 0, "scripts_stem": 0,
           "logs_stem": 0, "readme_stem": 0, "commit_stem": 0, "deliverables_stem": 0,
           "log_invocations": 0, "memory_lines": []}
    for src, text in corpus.items():
        p = len(path_pat.findall(text))
        n = len(name_pat.findall(text))
        s = len(stem_pat.findall(text))
        if p or n or s:
            res["path"] += p
            res["filename"] += n
            res["stem"] += s
            if len(res["sources"]) < 10:
                line = 0
                m = path_pat.search(text) or name_pat.search(text) or stem_pat.search(text)
                if m:
                    line = text.count("\n", 0, m.start()) + 1
                res["sources"][src] = {"path": p, "filename": n, "stem": s, "first_line": line}
            if src == "memory.md":
                res["memory_stem"] += s
                for m in list(stem_pat.finditer(text))[:4]:
                    res["memory_lines"].append(text.count("\n", 0, m.start()) + 1)
            elif src.startswith(("docs/", "litreview/")):
                res["docs_stem"] += s
            elif src.startswith("configs"):
                res["configs_stem"] += s
            elif src.endswith((".ps1", ".sh")):
                res["scripts_stem"] += s
            elif src.startswith("logs/"):
                res["logs_stem"] += s
                res["log_invocations"] += n + p
            elif src in ("README.md", "README_MPS.md", "CLAUDE.md"):
                res["readme_stem"] += s
            elif src.startswith("<git-commit"):
                res["commit_stem"] += s
            elif src.startswith("deliverables/"):
                res["deliverables_stem"] += s
    # textual mention in other tracked python files
    hits = []
    for other, text in py_texts.items():
        if other == py_rel:
            continue
        if stem_pat.search(text):
            hits.append(other)
    res["py_text"] = hits[:12]
    return res


OUTPUT_PAT = re.compile(r"(?<![\w/])(outputs/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*)")
DATA_PAT = re.compile(r"(?<![\w/])(data/[A-Za-z0-9_.\-]+(?:/[A-Za-z0-9_.\-]+)*)")


def artifact_scan(py_rel: str) -> dict:
    try:
        text = norm_text(ROOT / py_rel)
    except OSError:
        return {"outputs_found": 0, "outputs_missing": 0, "data_found": 0, "data_missing": 0,
                "missing_sample": [], "paths": []}
    res = {"outputs_found": 0, "outputs_missing": 0, "data_found": 0, "data_missing": 0,
           "missing_sample": [], "existing": []}
    seen = set()
    for pat, kind in ((OUTPUT_PAT, "outputs"), (DATA_PAT, "data")):
        for m in pat.finditer(text):
            ref = m.group(1).rstrip(".,;:)")
            if ref in seen:
                continue
            seen.add(ref)
            # only literal-looking paths; ignore obvious format strings
            if "{" in ref or "%" in ref:
                continue
            exists = (ROOT / ref).exists()
            if exists:
                res[f"{kind}_found"] += 1
                if len(res["existing"]) < 5:
                    res["existing"].append(ref)
            else:
                res[f"{kind}_missing"] += 1
                if len(res["missing_sample"]) < 5:
                    res["missing_sample"].append(ref)
    return res


def walk_dirs() -> dict:
    empty_dirs = []
    pycache_dirs = 0
    pyc_files = 0
    untracked_files = []
    all_dirs = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        rel = Path(dirpath).relative_to(ROOT).as_posix()
        if rel == ".":
            rel = ""
        if ".git" in rel.split("/"):
            dirnames[:] = []
            continue
        if rel.split("/")[0] in {"data", "outputs"}:
            # only look for pycache markers there, do not recurse fully
            pass
        dirnames[:] = [d for d in dirnames if d != ".git"]
        all_dirs.append(rel)
        if not dirnames and not filenames and rel:
            empty_dirs.append(rel)
        for d in list(dirnames):
            if d == "__pycache__":
                pycache_dirs += 1
                full = Path(dirpath) / d
                pyc_files += len(list(full.glob("*.pyc")))
        for f in filenames:
            if f.endswith((".pyc", ".pyo")):
                pyc_files += 1
    return {
        "empty_dirs": sorted(empty_dirs),
        "pycache_dirs": pycache_dirs,
        "pyc_files": pyc_files,
        "dir_count": len(all_dirs),
    }


def main() -> int:
    tracked = tracked_files()
    tracked_set = set(tracked)
    dates, commits = last_touch_dates()

    py_all = [p for p in tracked if p.endswith(".py")]
    py_target = [
        p for p in py_all
        if p.split("/")[0] in TARGET_TOPDIRS
    ]
    py_lib = [p for p in py_all if p.split("/")[0] in LIBRARY_TOPDIRS]
    py_snap = [p for p in py_all if p.split("/")[0] in SNAPSHOT_TOPDIRS]

    stem_index = module_stems(py_target + py_lib + py_snap)
    dotted_index: dict[str, str | list[str]] = {}
    for rel in py_target + py_lib:
        for name in dotted_names(rel):
            if name in dotted_index:
                cur = dotted_index[name]
                if isinstance(cur, list):
                    cur.append(rel)
                elif cur != rel:
                    dotted_index[name] = [cur, rel]
            else:
                dotted_index[name] = rel

    infos = {rel: parse_py(rel) for rel in py_target}
    texts = {}
    for rel in py_target:
        try:
            texts[rel] = norm_text(ROOT / rel)
        except OSError:
            texts[rel] = ""

    # ---- edges ----
    edges = []
    imported_by: dict[str, set] = defaultdict(set)
    imported_by_tests: dict[str, set] = defaultdict(set)
    unresolved: list[dict] = []
    for rel, info in infos.items():
        if info["parse_error"]:
            continue
        for imp in info["imports"]:
            for sol in resolve_import(rel, imp, stem_index, dotted_index):
                if sol["external"]:
                    continue
                if sol["target"] is None:
                    unresolved.append(
                        {"importer": rel, "name": sol.get("unresolved_name"),
                         "lineno": imp["lineno"], "kind": imp["kind"],
                         "module": imp.get("module")}
                    )
                    continue
                tgt = sol["target"]
                edges.append({"importer": rel, "target": tgt, "how": sol["how"],
                              "lineno": imp["lineno"]})
                imported_by[tgt].add(rel)
                if rel.startswith("tests/"):
                    imported_by_tests[tgt].add(rel)

    # ---- duplicates ----
    dup_groups = []
    by_hash: dict[str, list[str]] = defaultdict(list)
    by_exact: dict[str, list[str]] = defaultdict(list)
    for rel in py_target + py_snap:
        try:
            text = norm_text(ROOT / rel)
        except OSError:
            continue
        if not text.strip():
            continue
        by_hash[md5(collapse(text))].append(rel)
        by_exact[md5(text)].append(rel)
    for h, group in by_hash.items():
        if len(group) > 1:
            dup_groups.append({"normalized_md5": h, "files": sorted(group)})
    dup_groups.sort(key=lambda g: -len(g["files"]))
    exact_groups = [
        {"exact_md5": h, "files": sorted(g)} for h, g in by_exact.items() if len(g) > 1
    ]

    # ---- corpus refs ----
    corpus = build_corpus(tracked)
    refs = {rel: ref_scan(rel, corpus, texts) for rel in py_target}
    artifacts = {rel: artifact_scan(rel) for rel in py_target}

    # ---- test linkage ----
    test_imports: dict[str, list] = {}
    for rel in py_target:
        if rel.startswith("tests/"):
            test_imports[rel] = sorted({e["target"] for e in edges if e["importer"] == rel})

    # ---- filesystem ----
    fs = walk_dirs()

    # untracked files in target dirs
    untracked = []
    for top in TARGET_TOPDIRS + ("logs",):
        for p in (ROOT / top).rglob("*"):
            if not p.is_file():
                continue
            rel = p.relative_to(ROOT).as_posix()
            if rel not in tracked_set:
                untracked.append(rel)
    untracked = sorted(untracked)

    # ---- assemble per-file record ----
    records = {}
    for rel, info in infos.items():
        ref = refs[rel]
        art = artifacts[rel]
        importers = sorted(imported_by.get(rel, set()))
        records[rel] = {
            **{k: info[k] for k in ("path", "lines", "bytes", "parse_error", "has_main_guard",
                                    "has_argparse", "docstring", "functions", "classes",
                                    "toplevel_run_calls", "test_methods", "assertions",
                                    "tests_without_assert", "test_classes")},
            "last_touch": dates.get(rel),
            "last_commit": commits.get(rel),
            "imported_by": importers,
            "imported_by_count": len(importers),
            "imported_by_tests": sorted(imported_by_tests.get(rel, set())),
            "imports_targets": sorted({e["target"] for e in edges if e["importer"] == rel}),
            "unresolved_imports": [u for u in unresolved if u["importer"] == rel],
            "refs": ref,
            "artifacts": art,
            "dup_normalized": [g["files"] for g in dup_groups if rel in g["files"]],
            "dup_exact": [g["files"] for g in exact_groups if rel in g["files"]],
        }

    payload = {
        "repo_root": str(ROOT),
        "counts": {
            "tracked_files": len(tracked),
            "tracked_py": len(py_all),
            "py_target": len(py_target),
            "py_lib": len(py_lib),
            "py_snapshot": len(py_snap),
            "edges": len(edges),
            "unresolved": len(unresolved),
            "dup_groups": len(dup_groups),
            "exact_dup_groups": len(exact_groups),
            "corpus_files": len(corpus),
        },
        "files": records,
        "unresolved": unresolved,
        "dup_groups": dup_groups,
        "exact_dup_groups": exact_groups,
        "filesystem": fs,
        "untracked_in_target_dirs": untracked,
    }
    OUT.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(json.dumps(payload["counts"], indent=1))
    print(f"wrote {OUT}")
    print("--- unresolved imports (non-external) ---")
    for u in unresolved:
        print(f"{u['importer']}:{u['lineno']}  {u['module']}  ({u['kind']})")
    print("--- duplicate groups (whitespace-normalised) ---")
    for g in dup_groups:
        print(" == " + " | ".join(g["files"]))
    print("--- empty dirs ---")
    for d in fs["empty_dirs"]:
        print("  " + d)
    print(f"__pycache__ dirs: {fs['pycache_dirs']}, .pyc files: {fs['pyc_files']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
