# -*- coding: utf-8 -*-
"""Re-run the four Y2 implementation-correctness tests and record every run.

The audit snapshot verify/T8a-r3/Y2_audit.json recorded test_per_event_alignment
as failed at 2026-11-08T08:47Z but stored no stderr, so the failure cannot be
inspected.  This script re-runs the four nodes (and the whole file) several
times and stores every outcome, so the report can state exactly how often each
node fails on the current tree.
"""
import json
import os
import subprocess
import sys
import time

P = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = os.path.join(P, "repo")
PY = os.path.join(REPO, ".venv", "Scripts", "python.exe")
FILE = "tests/unit/test_closure_keyedchain.py"
NODES = {
    "permutation_invariance": "test_permutation_invariance",
    "per_event_alignment": "test_per_event_alignment",
    "kernel_roundtrip": "test_kernel_roundtrip_is_exact_identity",
    "rebuild_roundtrip": "test_rebuild_at_own_mass_is_identity",
}
OUT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a-r3", "Y2_tests_rerun.json")


def run(node, n_rep):
    rows = []
    for i in range(n_rep):
        cmd = [PY, "-m", "pytest", "%s::%s" % (FILE, node), "-x", "-q"]
        t0 = time.time()
        pr = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True)
        rows.append({"run": i + 1, "returncode": pr.returncode,
                     "wall_s": time.time() - t0,
                     "summary": pr.stdout.strip().splitlines()[-1] if pr.stdout.strip() else "",
                     "tail": (pr.stdout[-600:] if pr.returncode else "")})
        print("%-26s run %2d rc=%d %s" % (node, i + 1, pr.returncode,
                                          rows[-1]["summary"]), flush=True)
    return {"node": node, "n_runs": n_rep,
            "n_pass": sum(1 for r in rows if r["returncode"] == 0),
            "n_fail": sum(1 for r in rows if r["returncode"] != 0),
            "runs": rows}


def main():
    n_rep = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    out = {"task": "T8a-r3", "step": "Y2 rerun of implementation tests",
           "generated_at_local": time.strftime("%Y-%m-%dT%H:%M:%S"),
           "git_head": subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO,
                                      capture_output=True, text=True).stdout.strip(),
           "note": "Y2_audit.json recorded per_event_alignment as failed at "
                   "2026-11-08T08:47Z with empty stderr; these reruns quantify the "
                   "failure rate on the current tree.",
           "nodes": {}}
    for key, node in NODES.items():
        out["nodes"][key] = run(node, n_rep)
    # whole file once per repetition set
    rows = []
    for i in range(max(2, n_rep // 4)):
        pr = subprocess.run([PY, "-m", "pytest", FILE, "-q"], cwd=REPO,
                            capture_output=True, text=True)
        rows.append({"run": i + 1, "returncode": pr.returncode,
                     "summary": pr.stdout.strip().splitlines()[-1] if pr.stdout.strip() else "",
                     "tail": pr.stdout[-800:] if pr.returncode else ""})
        print("whole-file run %d rc=%d %s" % (i + 1, pr.returncode, rows[-1]["summary"]), flush=True)
    out["whole_file"] = {"runs": rows,
                         "n_pass": sum(1 for r in rows if r["returncode"] == 0),
                         "n_fail": sum(1 for r in rows if r["returncode"] != 0)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote", OUT)
    for k, v in out["nodes"].items():
        print("%-24s %d/%d pass" % (k, v["n_pass"], v["n_runs"]))


if __name__ == "__main__":
    main()
