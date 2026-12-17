# -*- coding: utf-8 -*-
"""The author's check of the two reviews of G3-r (REV11 by DeepSeek, REV12 by a Sonnet subagent).

1. Each reviewer's scripts are run again in the same interpreter, on copies whose output folder points to a
   scratch folder, and the output is compared with what the reviewer stored.
2. The two scripts are compared with each other and with the author's own check (were they copied?).
3. Without using the reviewers' comparison scripts: every number of the verdict file that a reviewer could have
   counted is looked up among the numbers the reviewer stored.
Nothing is written into studies/.  usage: python -B check_reviews.py <scratch folder>
"""
import difflib
import io
import json
import os
import subprocess
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SCR = os.path.abspath(sys.argv[1])
PY = sys.executable
res = {}


def read(p):
    return io.open(p, encoding="utf-8", errors="replace").read().replace("\r\n", "\n")


def leaves(o, out):
    if isinstance(o, dict):
        for v in o.values():
            leaves(v, out)
    elif isinstance(o, (list, tuple)):
        for v in o:
            leaves(v, out)
    elif isinstance(o, bool) or o is None or isinstance(o, str):
        pass
    elif isinstance(o, (int, float)):
        out.append(float(o))
    return out


verdict = json.load(io.open(os.path.join(ROOT, "studies", "G3-r", "S9_verdict.json"), encoding="utf-8"))
want = {}
kw, fs = verdict["kernel_world"], verdict["full_simulation"]
for k in ("0e_K_zero", "0e_S_zero"):
    want[k] = [kw[k]["value"]]
for k, r in kw["criterion_1"].items():
    want["c1/" + k] = [r[x] for x in ("mean", "signed_mean", "in1", "in196") if x in r] + ([r["in1"]] if k == "merged" else [])
for k, r in kw["far_from_zero"].items():
    want["far/" + k] = [r["mean"], r["in1"], r["in196"]]
for k, r in kw["criterion_2"].items():
    want["c2/" + k] = [r["mean"], r["in1"], r["in196"]] if isinstance(r, dict) else [r]
for kind, r in kw["criterion_3"].items():
    want["c3/" + kind] = [r[kind + "_g0"]["mean_pull"], r[kind + "_g1"]["mean_pull"]]
for k, r in fs["criterion_4"].items():
    want["c4/" + k] = [r["D"], r["e"], r["m"], r["tolerance"]]
for k, r in fs["criterion_5_reported_not_judged"].items():
    want["c5/" + k] = [r["mean"], r["error"], r["in_errors"]]
for k, r in verdict["forms"].items():
    want["forms/" + k] = [r["largest_mean_shift"], r["median_p"], r["n_p_below_0p05"]]
n_want = sum(len(v) for v in want.values())

for n in ("11", "12"):
    src = os.path.join(ROOT, "studies", "REV" + n)
    dst = os.path.join(SCR, "REV" + n)
    os.makedirs(dst, exist_ok=False)
    row = {}
    for name in ("rev%s.py" % n, "rev%s_compare.py" % n):
        s = read(os.path.join(src, name))
        a1 = 'OUT = os.path.join(ROOT, "studies", "REV%s")' % n
        a2 = 'OUT = r"C:\\Users\\AhrixMarin\\Desktop\\otus_program\\studies\\REV%s"' % n
        assert (s.count(a1) == 1) != (s.count(a2) == 1), name
        s = s.replace(a1, "OUT = r\"%s\"" % dst).replace(a2, "OUT = r\"%s\"" % dst)
        assert ("REV%s_" % n) in s
        io.open(os.path.join(dst, name), "w", encoding="utf-8", newline="\n").write(s)
    p = subprocess.run([PY, "-B", os.path.join(dst, "rev%s.py" % n)], capture_output=True, cwd=dst)
    out = p.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    stored = read(os.path.join(src, "REV%s_table.txt" % n))
    row["rerun_exit_code"] = p.returncode
    row["table_lines_stored"], row["table_lines_rerun"] = len(stored.splitlines()), len(out.splitlines())
    d = [x for x in difflib.unified_diff(stored.splitlines(), out.splitlines(), lineterm="", n=0) if x[:1] in "+-" and x[:3] not in ("+++", "---")]
    row["table_lines_that_differ"] = len(d)
    row["first_differences"] = d[:6]
    a = json.load(io.open(os.path.join(src, "REV%s_numbers.json" % n), encoding="utf-8"))
    b = json.load(io.open(os.path.join(dst, "REV%s_numbers.json" % n), encoding="utf-8"))
    la, lb = np.array(leaves(a, [])), np.array(leaves(b, []))
    row["numbers_stored"], row["numbers_rerun_equal"] = int(la.size), bool(la.shape == lb.shape and np.allclose(la, lb, rtol=1e-12, atol=1e-12, equal_nan=True))
    p2 = subprocess.run([PY, "-B", os.path.join(dst, "rev%s_compare.py" % n)], capture_output=True, cwd=dst)
    out2 = p2.stdout.decode("utf-8", errors="replace").replace("\r\n", "\n")
    tail = [x for x in out2.splitlines() if x.strip()][-1:] if out2.strip() else []
    cmp_file = os.path.join(dst, "REV%s_compare.txt" % n)
    if not tail and os.path.isfile(cmp_file):
        tail = [x for x in read(cmp_file).splitlines() if x.strip()][-1:]
    row["compare_rerun_exit_code"], row["compare_rerun_last_line"] = p2.returncode, tail
    # my own look-up of the verdict's numbers among the reviewer's numbers
    absla = np.abs(la)
    missing = []
    for k, vals in want.items():
        for v in vals:
            if not np.any(np.isclose(absla, abs(v), rtol=1e-9, atol=1e-12)):
                missing.append("%s: %r" % (k, v))
    row["verdict_numbers_looked_up"], row["verdict_numbers_not_found"] = n_want, missing
    res["REV" + n] = row

s11, s12 = read(os.path.join(ROOT, "studies", "REV11", "rev11.py")), read(os.path.join(ROOT, "studies", "REV12", "rev12.py"))
mine = read(os.path.join(ROOT, "probes", "2026-11-27_g3r_sandbox", "verify_g3r.py"))
pay = read(os.path.join(ROOT, "task_book", "G3Fr_payload", "g3.py"))


def common(a, b):
    """Number of non-trivial code lines of a that appear word for word in b."""
    lb = {x.strip() for x in b.splitlines()}
    la_ = [x.strip() for x in a.splitlines() if len(x.strip()) >= 40 and not x.strip().startswith("#")]
    return sum(1 for x in la_ if x in lb), len(la_)


res["scripts"] = {"lines_REV11": len(s11.splitlines()), "lines_REV12": len(s12.splitlines()),
                  "long_lines_of_REV11_found_in_REV12": common(s11, s12), "long_lines_of_REV11_found_in_the_author_check": common(s11, mine),
                  "long_lines_of_REV12_found_in_the_author_check": common(s12, mine), "long_lines_of_REV11_found_in_the_payload": common(s11, pay),
                  "long_lines_of_REV12_found_in_the_payload": common(s12, pay),
                  "similarity_REV11_REV12": round(difflib.SequenceMatcher(None, s11, s12, autojunk=False).quick_ratio(), 3)}
io.open(os.path.join(HERE, "check_reviews.json"), "w", encoding="utf-8", newline="\n").write(json.dumps(res, ensure_ascii=False, indent=1))
print(json.dumps(res, ensure_ascii=False, indent=1))
