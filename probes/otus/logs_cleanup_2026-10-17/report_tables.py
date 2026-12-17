"""Read-only report tables built from logs/cleanup/import_graph.json + test_times.json.

Usage:  python logs/cleanup/report_tables.py <section>
Sections: summary zero weak probes broken dups tests extras mg5 libs dirs
"""
from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = json.loads((HERE / "import_graph.json").read_text(encoding="utf-8"))
TIMES = json.loads((HERE / "test_times.json").read_text(encoding="utf-8"))
FILES = DATA["files"]
PYFLAKES = {}
pf = HERE / "pyflakes_full.txt"
if pf.is_file():
    for raw in pf.read_text(encoding="utf-8", errors="replace").splitlines():
        m = re.match(r"(.+?):(\d+):(\d+): (.*)", raw)
        if not m:
            continue
        p = m.group(1).replace("\\", "/")
        idx = p.find("/otus/")
        rel = p[idx + 6:] if idx >= 0 else p
        PYFLAKES.setdefault(rel, []).append((int(m.group(2)), m.group(4)))

CORE_DIRS = ("scripts/", "scripts_joint/", "scripts_sota/")
EXTRA_DIRS = ("experiments/", "scaffold/", "debug_nan/", "deliverables/")
DIR_LABEL = ("scripts", "scripts_joint", "scripts_sota", "tests", "experiments",
             "scaffold", "debug_nan", "deliverables")


def by_dir(prefix: str) -> list[str]:
    return sorted(p for p in FILES if p.startswith(prefix))


def top_dir(path: str) -> str:
    return path.split("/")[0]


def ref_total(r: dict) -> int:
    return sum(r.get(k, 0) for k in ("path", "filename", "stem"))


def strong_ref(r: dict) -> int:
    return (r.get("memory_stem", 0) + r.get("docs_stem", 0) + r.get("configs_stem", 0)
            + r.get("scripts_stem", 0) + r.get("readme_stem", 0)
            + r.get("deliverables_stem", 0))


def run_ref(r: dict) -> int:
    return r.get("logs_stem", 0) + r.get("log_invocations", 0) + r.get("commit_stem", 0)


def short_refs(r: dict) -> str:
    parts = []
    for key, label in (("memory_stem", "mem"), ("docs_stem", "docs"),
                       ("configs_stem", "cfg"), ("scripts_stem", "ps1/sh"),
                       ("logs_stem", "logs"), ("readme_stem", "readme"),
                       ("commit_stem", "commit"), ("deliverables_stem", "deliv")):
        if r.get(key):
            parts.append(f"{label}={r[key]}")
    return ",".join(parts) or "-"


def test_modules(path: str) -> list[str]:
    return FILES[path].get("imports_targets", [])


def is_test(p: str) -> bool:
    return p.startswith("tests/")


def fmt(path: str, rec: dict, extra: str = "") -> str:
    tags = []
    if rec.get("has_main_guard"):
        tags.append("main")
    if rec.get("parse_error"):
        tags.append("PARSE_ERR")
    if rec.get("unresolved_imports"):
        tags.append("UNRESOLVED:" + ",".join(str(u["module"]) for u in rec["unresolved_imports"]))
    if PYFLAKES.get(path):
        und = [m for _, m in PYFLAKES[path] if "undefined name" in m]
        if und:
            tags.append("PYFLAKES_UNDEF:" + str(len(und)))
    if rec.get("dup_normalized"):
        tags.append("DUP")
    return (
        f"{path:<62} {str(rec.get('last_touch')):<10} {rec['lines']:>5}L "
        f"imp={rec['imported_by_count']:<2} refs[{short_refs(rec['refs'])}] "
        f"out={rec['artifacts']['outputs_found']} miss={rec['artifacts']['outputs_missing']} "
        f"{' '.join(tags)} {extra}"
    )


def section_summary() -> None:
    print("== per top-dir counts (target py files) ==")
    counts = defaultdict(lambda: [0, 0, 0])
    for p in FILES:
        d = top_dir(p)
        counts[d][0] += 1
        if FILES[p]["has_main_guard"]:
            counts[d][1] += 1
        if FILES[p]["parse_error"]:
            counts[d][2] += 1
    for d in DIR_LABEL:
        if d in counts:
            print(f"  {d:<16} files={counts[d][0]:<4} main_guard={counts[d][1]:<4} parse_err={counts[d][2]}")
    print("\n== test totals ==")
    print(f"  tests_run={TIMES['tests_run']} total_seconds={TIMES['total_seconds']} "
          f"skipped={len(TIMES['skipped'])} failures={len(TIMES['failures'])} errors={len(TIMES['errors'])}")
    print(f"  test files={len(by_dir('tests/'))}  test methods={sum(FILES[p]['test_methods'] for p in by_dir('tests/'))}")
    print(f"  test assertions={sum(FILES[p]['assertions'] for p in by_dir('tests/'))}")
    print(f"  tests_without_assert={sum(len(FILES[p]['tests_without_assert']) for p in by_dir('tests/'))}")
    print(f"  empty dirs={len(DATA['filesystem']['empty_dirs'])} pycache_dirs={DATA['filesystem']['pycache_dirs']} "
          f"pyc={DATA['filesystem']['pyc_files']} untracked_target_files={len(DATA['untracked_in_target_dirs'])}")
    print("\n== parse errors ==")
    for p in FILES:
        if FILES[p]["parse_error"]:
            print(" ", p, FILES[p]["parse_error"])


def section_zero() -> None:
    print("== ZERO-EVIDENCE files: no importers, no py-text mention, no strong/run refs ==")
    rows = []
    for p in FILES:
        r = FILES[p]
        refs = r["refs"]
        if (r["imported_by_count"] == 0 and not refs.get("py_text")
                and strong_ref(refs) == 0 and run_ref(refs) == 0):
            rows.append(p)
    for p in sorted(rows):
        print(" ", fmt(p, FILES[p]))
    print(f"  total={len(rows)}")
    print("\n== ZERO strong refs but run evidence (logs/commits) only ==")
    rows = []
    for p in FILES:
        r = FILES[p]
        refs = r["refs"]
        if r["imported_by_count"] == 0 and not refs.get("py_text") and strong_ref(refs) == 0 and run_ref(refs) > 0:
            rows.append(p)
    for p in sorted(rows):
        print(" ", fmt(p, FILES[p], f"run={run_ref(FILES[p]['refs'])}"))


def section_weak() -> None:
    print("== unimported but strong-ref'd (probes / entry points kept by docs) ==")
    for p in sorted(FILES):
        r = FILES[p]
        if r["imported_by_count"] == 0 and (strong_ref(r["refs"]) > 0 or r["refs"].get("py_text")):
            print(" ", fmt(p, r), "| py_text:", ",".join(r["refs"]["py_text"][:3]))
    print("\n== imported ONLY by tests ==")
    for p in sorted(FILES):
        r = FILES[p]
        if (r["imported_by_count"] > 0 and len(r["imported_by_tests"]) == r["imported_by_count"]
                and not is_test(p)):
            print(" ", fmt(p, r), "| tests:", ",".join(r["imported_by_tests"]))
    print("\n== unimported AND no refs but has main guard (orphan scripts) ==")
    for p in sorted(FILES):
        r = FILES[p]
        if (r["imported_by_count"] == 0 and not r["refs"].get("py_text")
                and strong_ref(r["refs"]) == 0 and run_ref(r["refs"]) == 0 and r["has_main_guard"]):
            print(" ", fmt(p, r))


def section_probes() -> None:
    print("== probes with memory refs + output artifacts (ARCHIVE candidates) ==")
    for p in sorted(FILES):
        r = FILES[p]
        if not p.startswith(CORE_DIRS):
            continue
        if r["refs"].get("memory_stem", 0) > 0 or r["artifacts"]["outputs_found"] > 0:
            print(" ", fmt(p, r), "| mem_lines:", r["refs"].get("memory_lines", [])[:3],
                  "| art:", r["artifacts"]["existing"][:2])


def section_broken() -> None:
    print("== BROKEN candidates: unresolved imports / pyflakes undefined / missing data paths ==")
    for p in sorted(FILES):
        r = FILES[p]
        und = [m for _, m in PYFLAKES.get(p, []) if "undefined name" in m]
        missing_data = r["artifacts"]["data_missing"]
        missing_out = r["artifacts"]["outputs_missing"]
        if r["unresolved_imports"] or und or missing_data > 2:
            print(" ", fmt(p, r))
            if r["unresolved_imports"]:
                for u in r["unresolved_imports"]:
                    print(f"      unresolved line {u['lineno']}: {u['module']} ({u['kind']})")
            if und:
                print("      pyflakes:", "; ".join(und[:3]))
            if missing_data > 2:
                print(f"      missing data refs={missing_data}: {r['artifacts']['missing_sample'][:3]}")
            if missing_out > 0:
                print(f"      missing outputs refs={missing_out}: {r['artifacts']['missing_sample'][:2]}")


def section_dups() -> None:
    print("== exact / whitespace-normalised duplicate groups ==")
    for g in DATA["dup_groups"]:
        print("  GROUP", g["files"])
        for f in g["files"]:
            r = FILES.get(f)
            if r:
                print("    ", fmt(f, r))
            else:
                print("    ", f, "(snapshot copy, not in target records)")
    print("\n== exact-content duplicate groups (md5, CRLF-normalised) ==")
    for g in DATA["exact_dup_groups"]:
        print("  ", g["files"])


def section_libs() -> None:
    print("== library modules imported by >=1 repo file (KEEP evidence) ==")
    rows = sorted(
        (p for p in FILES if FILES[p]["imported_by_count"] > 0 and p.startswith(CORE_DIRS)),
        key=lambda p: -FILES[p]["imported_by_count"],
    )
    for p in rows:
        r = FILES[p]
        non_test = [i for i in r["imported_by"] if not is_test(i)]
        print(f"  {r['imported_by_count']:>2} importers ({len(non_test)} non-test): {p}  <- {', '.join(r['imported_by'][:6])}")


def section_tests() -> None:
    # per-file aggregate timing
    per_module = defaultdict(float)
    per_module_count = defaultdict(int)
    for t in TIMES["tests"]:
        mod = t["id"].split(".")[0]
        if not mod.startswith("test_"):
            mod = "<load_tests or module-level>:" + mod
        per_module[mod] += t["seconds"]
        per_module_count[mod] += 1
    print("== TEST FILES (methods, asserts, no-assert, imports, timing) ==")
    for p in by_dir("tests/"):
        r = FILES[p]
        mod = Path(p).stem
        secs = per_module.get(mod, 0.0)
        n = per_module_count.get(mod, 0)
        print(f"  {p:<55} tests={r['test_methods']:<3} assert={r['assertions']:<3} "
              f"noassert={len(r['tests_without_assert']):<2} secs={secs:7.2f} ran={n:<3} "
              f"touch={r['last_touch']} refs[{short_refs(r['refs'])}]")
        noassert = [x for x in r["tests_without_assert"]]
        if noassert:
            print("      no-assert tests:", ", ".join(noassert))
        imports = test_modules(p)
        if imports:
            unused_by_repo = [m for m in imports if FILES.get(m) and FILES[m]["imported_by_count"] > 0
                              and len(FILES[m]["imported_by_tests"]) == FILES[m]["imported_by_count"]]
            print(f"      imports({len(imports)}):", ", ".join(imports[:8]),
                  ("| TEST-ONLY modules: " + ", ".join(unused_by_repo)) if unused_by_repo else "")
        if not imports:
            print("      imports: none")
    print("\n== slowest individual tests (top 25) ==")
    for t in TIMES["tests"][:25]:
        print(f"  {t['seconds']:8.3f}s  {t['id']}")
    print("\n== aggregate timing by test module (top 15) ==")
    for mod, secs in sorted(per_module.items(), key=lambda kv: -kv[1])[:15]:
        print(f"  {secs:8.2f}s ({per_module_count[mod]:>2} tests)  {mod}")
    print("\n== skipped tests ==")
    for s in TIMES["skipped"]:
        print("  ", s)
    print("\n== test files with zero assertions ==")
    for p in by_dir("tests/"):
        if FILES[p]["assertions"] == 0:
            print("  ", p, "tests=", FILES[p]["test_methods"])


def section_extras() -> None:
    print("== experiments/ scaffold/ debug_nan/ deliverables/ py files (light) ==")
    for p in sorted(p for p in FILES if p.startswith(EXTRA_DIRS)):
        r = FILES[p]
        print(" ", fmt(p, r), "| doc:", r["docstring"][:60])
    print("\n== untracked files in target dirs ==")
    for p in DATA["untracked_in_target_dirs"]:
        print("  ", p)
    print("\n== empty dirs ==")
    for d in DATA["filesystem"]["empty_dirs"]:
        print("  ", d)
    print(f"\n__pycache__ dirs={DATA['filesystem']['pycache_dirs']} pyc={DATA['filesystem']['pyc_files']}")


def section_mg5() -> None:
    print("== scripts/mg5_cards py files ==")
    for p in sorted(FILES):
        if p.startswith("scripts/mg5_cards/"):
            print(" ", fmt(p, FILES[p]))
    print("\n== mg5-related refs ==")
    for p in ("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/mg5_vm_runbook.md",):
        pass


SECTIONS = {
    "summary": section_summary, "zero": section_zero, "weak": section_weak,
    "probes": section_probes, "broken": section_broken, "dups": section_dups,
    "libs": section_libs, "tests": section_tests, "extras": section_extras,
    "mg5": section_mg5,
}

if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "summary"
    if which == "all":
        for name, fn in SECTIONS.items():
            print(f"\n{'#' * 70}\n# {name}\n{'#' * 70}")
            fn()
    elif which in SECTIONS:
        SECTIONS[which]()
    else:
        print(__doc__)
        raise SystemExit(2)
