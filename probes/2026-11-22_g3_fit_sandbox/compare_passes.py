# -*- coding: utf-8 -*-
"""Compare parts\\<step>.json (rerun with the final g3fit.py) with parts_first_pass\\<step>.json: every number
present in both must agree.  Timings and memory are skipped.  Reading aid only."""
import json
import os
import sys

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
SKIP = ("times_s", "peak_memory_mb")


def walk(a, b, path, out):
    if isinstance(a, dict) and isinstance(b, dict):
        for k in a:
            if k in b and k not in SKIP:
                walk(a[k], b[k], path + "/" + k, out)
    elif isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        for i, (x, y) in enumerate(zip(a, b)):
            walk(x, y, path + "/" + str(i), out)
    elif isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        out["n"] += 1
        d = abs(a - b) / max(abs(a), abs(b), 1e-300)
        if d > out["max"]:
            out["max"], out["where"] = d, path
    elif a != b:
        out["other"].append(path)


for step in sys.argv[1:]:
    with open(os.path.join(HERE, "parts", step + ".json"), encoding="utf-8") as fh:
        new = json.load(fh)
    with open(os.path.join(HERE, "parts_first_pass", step + ".json"), encoding="utf-8") as fh:
        old = json.load(fh)
    out = {"n": 0, "max": 0.0, "where": "", "other": []}
    walk(new, old, "", out)
    print("{}: {} numbers compared, largest relative difference {:.2e} at {}; non-numeric differences: {}".format(
        step, out["n"], out["max"], out["where"], out["other"][:5]))
