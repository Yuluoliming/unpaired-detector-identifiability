"""Draft classification of the script surface into the audit taxonomy.

Read-only; prints markdown tables used to build logs/cleanup/audit_scripts.md.

Usage: python logs/cleanup/classify.py [counts|candidates|broken|keeps]
"""
from __future__ import annotations

import json
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = json.loads((HERE / "import_graph.json").read_text(encoding="utf-8"))
F = DATA["files"]
CORE = ("scripts/", "scripts_joint/", "scripts_sota/")

FIXER_PAT = ("fix_", "_fix", "patch", "repair", "migrate", "backfill", "generate_",
             "write_", "make_")
PROBE_PAT = ("probe", "diagnostic", "audit", "study", "scan", "readout", "compare",
             "check", "survey", "figure", "plot", "monitor", "inspect", "dump",
             "summarise", "report", "status", "occupancy", "decompos", "closure",
             "transfer", "medians", "scorecard", "unify", "estimator")

# hand decisions after reading the evidence
KEEP_OVERRIDES = {
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/arm_comparison_table.py": ("canonical entry point",
                                               "HEAD commit: builds outputs/cms_Joint/arm_comparison/arm_comparison.json that arm_comparison_report.py renders; part of the 2026-10-15 step-1 deliverable"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/plot_joint_losses.py": ("canonical entry point",
                                           "invoked by the canonical plot aggregator scripts_joint/make_plots.py (subprocess at line 56)"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/plot_joint_run.py": ("canonical entry point",
                                        "invoked by dashboard.py and make_plots.py (subprocess)"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/make_plots.py": ("canonical entry point",
                                    "the standard plotting aggregator; invokes plot_joint_losses / plot_joint_run / plot_joint_paperstyle; memory 2026-10-14 renewal item 4 wants one plotting entry point per run"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/upsilon/compare_retry_metrics.py": ("one-off probe",
                                                       "exact duplicate of a code snapshot inside outputs/cms_Joint/Upsilon_zero_shot/; the canonical-location copy is kept, the outputs snapshot is the delete candidate"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_sota/run_e.py": ("canonical entry point (SOTA line)",
                              "SOTA Run E entry; imported by 4 plot/protocol scripts; SOTA Run E results recorded in memory §§2-3"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_sota/run_g.py": ("canonical entry point (SOTA line)",
                              "3-line launcher of run_e/run_g0 for the parked SOTA Run G line; py_text launcher"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_sota/run_g0.py": ("canonical entry point (SOTA line)",
                               "SOTA Run G0 entry; test_run_g0.py imports it; project_tree §7 records the parked G0 result"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_sota/plot_run_e_paperstyle.py": ("diagnostic tool",
                                              "paper-style plot suite for the SOTA Run E record; sibling of plot_run_e.py"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/arm_comparison_report.py": ("canonical entry point",
                                               "newest tracked script (2026-10-15, HEAD commit): writes the step-1 arm comparison REPORT; keep until the renewal's plotting consolidation"),
            "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_joint/execute_notebook.py": ("diagnostic tool",
                                          "notebook executor; memory §5 P-branch instruments; nbclient installed"),
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/mg5_cards/unified/make_cards.py": ("canonical entry point", "docs/mg5_vm_runbook.md + sm_onia docs reference the card builder"),
}
DELETE_OVERRIDES = {
    "scripts_joint/fix_sigma_reads.py": ("one-time fixer (spent)",
                                         "HEAD 67e0ae5 message: 'New scripts_joint/fix_sigma_reads.py rewrote the ten analysis scripts'; --check: all targets 'already fixed'; git history retains it"),
    "scripts_joint/make_anchor_strong_config.py": ("one-time fixer (spent)",
                                                   "writes configs_joint/cms_Joint_runH_kneeAmpAnchorStrong.yaml; that config is committed and its WHY header preserved in the file"),
}
# files that are referenced only because they are their own duplicate/snapshot
ARCHIVE_OVERRIDES = {
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts/legacy/stage_diagnostic.py": "one-off probe (legacy paper run)",
}
SNAPSHOT_DUP = "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/Upsilon_zero_shot/compare_retry_metrics.py"


def dir_of(p: str) -> str:
    return p.split("/")[0]


def core_files() -> list[str]:
    return sorted(p for p in F if p.startswith(CORE))


def feat(p: str) -> dict:
    r = F[p]
    refs = r["refs"]
    imp_nontest = [i for i in r["imported_by"] if not i.startswith("tests/")]
    imp_test = [i for i in r["imported_by"] if i.startswith("tests/")]
    strong = sum(refs.get(k, 0) for k in ("memory_stem", "docs_stem", "configs_stem",
                                          "scripts_stem", "readme_stem", "deliverables_stem"))
    run = refs.get("logs_stem", 0) + refs.get("log_invocations", 0) + refs.get("commit_stem", 0)
    return {
        "r": r, "imp_nontest": imp_nontest, "imp_test": imp_test,
        "strong": strong, "run": run,
        "pytext": len(refs.get("py_text", [])),
        "main": r["has_main_guard"],
        "last": r["last_touch"],
        "subject": ((r.get("last_commit") or {}).get("subject", "") or "").replace("\ufeff", "").strip(),
        "hash": (r.get("last_commit") or {}).get("hash", ""),
        "out_found": r["artifacts"]["outputs_found"],
        "out_existing": r["artifacts"]["existing"],
        "out_missing": r["artifacts"]["outputs_missing"],
        "data_missing": r["artifacts"]["data_missing"],
        "dup": r["dup_normalized"],
        "unresolved": r["unresolved_imports"],
    }


def classify(p: str) -> tuple[str, str]:
    """return (taxonomy_class, decision)"""
    f = feat(p)
    r = f["r"]
    if p in DELETE_OVERRIDES:
        return DELETE_OVERRIDES[p][0], "DELETE"
    if p in KEEP_OVERRIDES:
        cls = KEEP_OVERRIDES[p][0]
        return cls, "KEEP"
    name = Path(p).stem
    # mg5 provenance copies (models, cards): canonical provenance, duplicates are required by MG5
    if p.startswith("scripts/mg5_cards/"):
        return "canonical library module", "KEEP"
    if f["dup"]:
        return "superseded duplicate", "DELETE"
    # $__init__$ packages
    if name == "__init__":
        return "canonical library module", "KEEP"
    if f["imp_nontest"]:
        return "canonical library module", "KEEP"
    if f["imp_test"] and not f["imp_nontest"]:
        return ("diagnostic tool" if f["main"] else "canonical library module"), "KEEP"
    if p in ARCHIVE_OVERRIDES:
        return ARCHIVE_OVERRIDES[p], "ARCHIVE"
    if f["strong"] > 0:
        if p.startswith("scripts/legacy/"):
            return "one-off probe (legacy paper run)", "KEEP"
        if any(k in name for k in PROBE_PAT):
            return "diagnostic tool", "KEEP"
        return "canonical entry point", "KEEP"
    # no importers, no strong refs
    if any(k in name for k in FIXER_PAT):
        return "one-time fixer", "DELETE"
    if f["run"] > 0:
        return "one-off probe", "ARCHIVE"
    if f["data_missing"] > 1:
        return "broken", "DELETE"
    return "one-off probe", "ARCHIVE"


def evidence(p: str) -> str:
    f = feat(p)
    r = f["r"]
    bits = []
    bits.append(f"importers={len(f['imp_nontest'])} repo / {len(f['imp_test'])} tests")
    bits.append(f"refs: memory/docs/config/launchers/readme/deliv={f['strong']}; run-logs/commits={f['run']}; py-text={f['pytext']}")
    if f["out_found"]:
        bits.append(f"literal output paths exist={f['out_found']} ({'; '.join(f['out_existing'][:2])})")
    if f["out_missing"]:
        bits.append(f"missing literal output paths={f['out_missing']}")
    if f["data_missing"]:
        bits.append(f"missing data defaults={f['data_missing']} ({'; '.join(r['artifacts']['missing_sample'][:2])})")
    if f["dup"]:
        bits.append("normalised-md5 duplicate of: " + "; ".join(f["dup"][0]))
    bits.append(f"last touched {f['last']} ({f['hash']} '{f['subject'][:60]}')")
    if f["out_found"] == 0 and f["out_missing"] == 0:
        bits.append("no literal output path in file")
    return "; ".join(bits)


def risk(p: str, decision: str) -> str:
    if decision == "DELETE":
        if "fixer" in classify(p)[0]:
            return "low - work already applied and committed in git history"
        return "low"
    if "legacy" in classify(p)[0]:
        return "medium - 2 of these files are referenced by docs/Jpsi_v3.8_vanilla_paper_runbook.md; move/update links together"
    return "low - record retained in outputs/ or referenced elsewhere; move, do not delete"


def section_counts() -> None:
    by_class = defaultdict(lambda: defaultdict(int))
    decisions = defaultdict(int)
    for p in core_files():
        cls, dec = classify(p)
        by_class[dir_of(p)][(cls, dec)] += 1
        decisions[dec] += 1
    print("== decisions x directory (scripts/*) ==")
    print(f"{'dir':<14}{'KEEP':>6}{'ARCHIVE':>9}{'DELETE':>8}   total")
    for d in ("scripts", "scripts_joint", "scripts_sota"):
        keep = sum(v for (c, dec), v in by_class[d].items() if dec == "KEEP")
        arch = sum(v for (c, dec), v in by_class[d].items() if dec == "ARCHIVE")
        dele = sum(v for (c, dec), v in by_class[d].items() if dec == "DELETE")
        print(f"{d:<14}{keep:>6}{arch:>9}{dele:>8}   {keep + arch + dele}")
    print(f"{'TOTAL':<14}{decisions['KEEP']:>6}{decisions['ARCHIVE']:>9}{decisions['DELETE']:>8}   {sum(decisions.values())}")
    print("\n== taxonomy class counts ==")
    cls_count = defaultdict(lambda: defaultdict(int))
    for p in core_files():
        c, dec = classify(p)
        cls_count[c][dec] += 1
    print(f"{'class':<32}{'KEEP':>6}{'ARCHIVE':>9}{'DELETE':>8}")
    for c in sorted(cls_count):
        print(f"{c:<32}{cls_count[c]['KEEP']:>6}{cls_count[c]['ARCHIVE']:>9}{cls_count[c]['DELETE']:>8}")


def section_candidates() -> None:
    print("| path | class | decision | evidence | risk |")
    print("|---|---|---|---|---|")
    for p in core_files():
        cls, dec = classify(p)
        if dec == "KEEP":
            continue
        if p in DELETE_OVERRIDES:
            cls = DELETE_OVERRIDES[p][0]
        print(f"| `{p}` | {cls} | **{dec}** | {evidence(p)} | {risk(p, dec)} |")


def section_keeps() -> None:
    print("== KEEP files that a naive dead-code scan would misclassify ==")
    for p in core_files():
        cls, dec = classify(p)
        f = feat(p)
        if dec != "KEEP":
            continue
        if f["imp_nontest"] or f["imp_test"]:
            continue  # library/tested: not interesting here
        if f["strong"] == 0 and f["run"] == 0 and f["pytext"] == 0:
            print(f"  {p}  ({cls})  <-- zero refs but kept by override/pattern")
    print("\n== KEEP files referenced ONLY by ps1/sh launchers or logs (run-evidence) ==")
    for p in core_files():
        cls, dec = classify(p)
        f = feat(p)
        if dec != "KEEP":
            continue
        refs = f["r"]["refs"]
        if f["strong"] > 0 and refs.get("memory_stem", 0) == 0 and refs.get("docs_stem", 0) == 0:
            print(f"  {p}  refs: cfg={refs.get('configs_stem')} ps1/sh={refs.get('scripts_stem')} logs={refs.get('logs_stem')} commit={refs.get('commit_stem')}")


def section_broken() -> None:
    print("== files with a literal data/ default that no longer exists (2026-09-08 move to data/legacy) ==")
    for p in core_files():
        f = feat(p)
        if f["data_missing"]:
            print(f"  {p}  missing={f['data_missing']}  {F[p]['artifacts']['missing_sample'][:3]}")


if __name__ == "__main__":
    which = sys.argv[1] if len(sys.argv) > 1 else "counts"
    if which == "counts":
        section_counts()
    elif which == "candidates":
        section_candidates()
    elif which == "keeps":
        section_keeps()
    elif which == "broken":
        section_broken()
    elif which == "all":
        section_counts()
        print()
        section_candidates()
        print()
        section_keeps()
        print()
        section_broken()
