# -*- coding: utf-8 -*-
"""T8a-r3 Y2 item 3: implementation-correctness tests and audit roll-up.

Runs the four pre-registered implementation tests (permutation invariance,
per-event alignment, kernel round trip, rebuild round trip) and folds them
together with the positional-vs-keyed access scan into one JSON.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PY = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\.venv", "Scripts", "python.exe")
TEST_FILE = "C:/Users/AhrixMarin/Desktop/otus_program/tests/otus_fastsim/unit/test_closure_keyedchain.py"

TESTS = {
    "permutation_invariance": "test_permutation_invariance",
    "per_event_alignment": "test_per_event_alignment",
    "kernel_roundtrip": "test_kernel_roundtrip_is_exact_identity",
    "rebuild_roundtrip": "test_rebuild_at_own_mass_is_identity",
}


def run_test(name):
    node = "%s::%s" % (TEST_FILE, name)
    t0 = time.time()
    p = subprocess.run([PY, "-m", "pytest", node, "-q", "--no-header"],
                       cwd=ROOT, capture_output=True, text=True)
    tail = [ln for ln in (p.stdout or "").splitlines() if ln.strip()]
    return {"node": node, "passed": p.returncode == 0, "returncode": p.returncode,
            "summary": tail[-1] if tail else "", "wall_s": round(time.time() - t0, 2),
            "stderr_tail": (p.stderr or "")[-400:] if p.returncode else ""}


def main():
    scan = json.load(open(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3", "Y2_scan_table.json"),
                          encoding="utf-8"))
    tests = {k: run_test(v) for k, v in TESTS.items()}
    counts = scan.get("counts", {})
    wrong = scan.get("wrong_rows", [])
    fixed = [r for r in wrong if "FIXED" in str(r.get("fix_status", "")) or
             str(r.get("status", "")).lower().startswith("fixed")]
    audit = {
        "task": "T8a-r3",
        "step": "Y2 item 3",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "scan_source": "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3/Y2_scan_table.json",
        "scan_counts": counts,
        "tests": tests,
        "tests_all_pass": all(t["passed"] for t in tests.values()),
        "access_errors": {
            "n_wrong": len(wrong),
            "wrong_rows": wrong,
            "n_fixed_live": len(fixed),
            "n_unfixed_live": len(wrong) - len(fixed),
            "fix_policy": ("live code that still indexes a per-event array by "
                           "position is recorded, not rewritten: rewriting an "
                           "already-run analysis script would not change any "
                           "delivered number and would break provenance. New "
                           "T8a-r3 modules are keyed (keyed_rng / keyedchain)."),
        },
        "notes": [
            "The four tests exercise the keyed chain against four independent "
            "physical expectations: a permutation of the input rows must not "
            "change the filled histograms; per-event random draws must follow "
            "the event key rather than the row position; applying a kernel "
            "entry with x=1 and zero angles must return the input four-vectors "
            "exactly; rebuilding muons at their own invariant mass must be the "
            "identity.",
            "Positional access in diagnostic-only scripts that never feed a "
            "reported number is classed 'latent'; it is listed so a later "
            "reader is not surprised.",
        ],
    }
    out = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3", "Y2_audit.json")
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(audit, fh, ensure_ascii=False, indent=2)
    print("wrote", out)
    print("scan counts:", counts)
    for k, v in tests.items():
        print(k, v["passed"], v["summary"])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
