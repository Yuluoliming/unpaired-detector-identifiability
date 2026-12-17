# -*- coding: utf-8 -*-
"""Writes task_book/JPG1M_payload/inputs_sha256.json: the sha256 of every file of JPG1-r2 that JPG1M reads
(the records of the stopped run and the text output of its step 26), as they are on disk on 2026-11-27.

Run once by the author before the task is sent; the task compares the files with this list in its S1.
"""
import hashlib
import io
import json
import os

ROOT = "C:/Users/AhrixMarin/Desktop/otus_program"
PREV = ROOT + "/studies/JPG1-r2"
D26 = "D:/otus_program_data/JPG1/csv/G_26"
CELLS = ROOT + "/src/otus_fastsim/anchors/cells.py"
OUT = ROOT + "/task_book/JPG1M_payload/inputs_sha256.json"


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


prev = ["jpg1.py", "S1_checks.json", "S2_smoke.json"] + ["G_{:02d}.json".format(k) for k in range(1, 26)]
g26 = sorted(os.listdir(D26))
assert len(g26) == 56 and all(n.startswith("G_26_202726") and n[-4:] in (".csv", ".log") for n in g26)
out = {"written": "2026-11-27", "previous_run": {n: sha(PREV + "/" + n) for n in prev},
       "step_26_text_output": {n: sha(D26 + "/" + n) for n in g26}, "cells_py": sha(CELLS)}
assert not os.path.exists(OUT)
with io.open(OUT, "w", encoding="ascii", newline="\n") as f:
    f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
print(len(out["previous_run"]), len(out["step_26_text_output"]), sha(OUT))
