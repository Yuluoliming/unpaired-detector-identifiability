# -*- coding: utf-8 -*-
"""Check of the products of task JPG1M-r (the rerun of JPG1M) by its author ("my check", not a review by a second session).

Reads studies/JPG1M-r and the data folders; writes verify_JPG1M.json next to this file.  It does not use the
driver's functions: the text output of step 26 is read again with the csv module, the totals are added up
again from the records of the steps, and every part is hashed again.
"""
import csv
import hashlib
import io
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
ROOT = "C:/Users/AhrixMarin/Desktop/otus_program"
OUT = ROOT + "/studies/JPG1M-r"
PREV = ROOT + "/studies/JPG1-r2"
PAY = ROOT + "/task_book/JPG1M-r_payload"
D26 = "D:/otus_program_data/JPG1/csv/G_26"
HERE = os.path.dirname(os.path.abspath(__file__))
SHA = {"jpg1m.py": "42545c506e14ae400ba05e930d2c8751b73a661d4733f79d92b16837a82aebe4",
       "inputs_sha256.json": "8fd18465e084c66952d80a236f6cc99340ebb10f24a41d28906b8b50e9858852"}
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma",
        "e_fsr_gamma_sum", "weight")


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load(p):
    with io.open(p, encoding="utf-8") as f:
        return json.load(f)


res = {}
res["payload_copies"] = {n: bool(sha(OUT + "/" + n) == s and sha(PAY + "/" + n) == s) for n, s in SHA.items()}
s1, g26, man = load(OUT + "/S1_checks.json"), load(OUT + "/G_26.json"), load(OUT + "/S3_manifest.json")
res["s1"] = {"all_pass": bool(s1["all_pass"]), "criteria": s1["criteria"], "sandbox": s1["sandbox"],
             "frozen_as_sent": bool(s1["frozen"] == SHA), "inputs_checked": len(s1["inputs"]),
             "inputs_all_pass": bool(all(r["pass"] for r in s1["inputs"].values()))}
block = io.open(OUT + "/JPG1M_CLOSING_BLOCK.txt", encoding="utf-8").read()
res["closing_block_names_the_manifest"] = bool(sha(OUT + "/S3_manifest.json") in block)

# step 26 read again from the text, by another reader
rows, seeds = [], []
for s in g26["seeds"]:
    with open("{}/G_26_{}.csv".format(D26, s), newline="") as f:
        r = list(csv.reader(f))
    assert r[0] == ["source"] + list(COLS) and all(x[0] == "jpsi" for x in r[1:])
    rows += [x[1:] for x in r[1:]]
    seeds += [s] * (len(r) - 1)
a = np.array(rows, dtype=np.float64)
with np.load(g26["part"]["path"]) as z:
    part = {c: z[c] for c in z.files}
res["step_26"] = {"part_path": g26["part"]["path"], "part_sha256_as_recorded": bool(sha(g26["part"]["path"]) == g26["part"]["sha256"]),
                  "columns": bool(sorted(part) == sorted(list(COLS) + ["seed"])), "rows": int(a.shape[0]),
                  "rows_as_recorded": bool(a.shape[0] == g26["shape"]["rows"] == part["m"].size),
                  "every_value_equal": bool(all(np.array_equal(part[c], a[:, i]) for i, c in enumerate(COLS))),
                  "seeds_equal": bool(np.array_equal(part["seed"], np.array(seeds, dtype=np.int64))),
                  "rows_at_abs_eta_2p5": int(((np.abs(a[:, 4]) == 2.5) | (np.abs(a[:, 8]) == 2.5)).sum()),
                  "rows_at_pt_2p5": int(((a[:, 3] == 2.5) | (a[:, 7] == 2.5)).sum()),
                  "rows_beyond_the_bounds": int(((a[:, 3] < 2.5) | (a[:, 7] < 2.5) | (np.abs(a[:, 4]) > 2.5) | (np.abs(a[:, 8]) > 2.5)).sum()),
                  "criteria": g26["criteria"], "sandbox": g26["sandbox"]}

# the manifest against the records of the steps and the files
steps = [load("{}/G_{:02d}.json".format(PREV, k)) for k in range(1, 26)] + [g26]
keys = ("events", "has", "two_mu", "stored", "sumw", "sumw2", "sumw_stored", "sumw2_stored", "user")
tot = {k: float(sum(j["totals"][k] for j in steps)) for k in keys}
n_rows, hashes_ok, rows_ok, uniq = 0, True, True, []
for j, p in zip(steps, man["parts"]):
    hashes_ok = hashes_ok and p["path"] == j["part"]["path"] and sha(p["path"]) == p["sha256"] == j["part"]["sha256"]
    with np.load(p["path"]) as z:
        n = int(z["m"].size)
        uniq.append(np.stack([z["pt1"], z["eta1"], z["phi1"], z["pt2"], z["eta2"], z["phi2"]], axis=1))
    rows_ok = rows_ok and n == p["rows"] == j["shape"]["rows"]
    n_rows += n
allrows = np.concatenate(uniq)
res["manifest"] = {"sandbox": man["sandbox"], "criteria": man["criteria"], "all_pass": bool(man["all_pass"]),
                   "n_steps": man["n_steps"], "n_parts": len(man["parts"]), "n_seeds": man["n_seeds"],
                   "totals_equal_the_sum_of_the_records": bool(all(man["totals"][k] == tot[k] for k in keys)),
                   "part_hashes": bool(hashes_ok), "part_rows": bool(rows_ok), "rows": n_rows,
                   "rows_as_in_manifest": bool(n_rows == man["rows"] == int(tot["stored"])),
                   "rows_in_onia_cells": man["rows_in_onia_cells"],
                   "rows_in_onia_cells_as_the_sum": bool(man["rows_in_onia_cells"] == sum(j["shape"]["rows_in_onia_cells"] for j in steps)),
                   "no_repeated_row_six_columns": bool(np.unique(allrows, axis=0).shape[0] == n_rows),
                   "events": int(tot["events"]), "two_mu": int(tot["two_mu"]), "data_dirs": man["data_dirs"],
                   "rows_at_the_pt_bound": man["rows_at_the_pt_bound"], "rows_at_the_eta_bound": man["rows_at_the_eta_bound"],
                   "steps_not_generated": man["steps_not_generated"]}
res["out_files"] = sorted(os.listdir(OUT))
res["data_dir_new"] = sorted(os.listdir(OUT + "/data"))
res["drive_e_top"] = sorted(os.listdir("D:/otus_program_data"))
flat = [res["payload_copies"], {k: v for k, v in res["s1"].items() if isinstance(v, bool) and k != "sandbox"},
        {k: v for k, v in res["step_26"].items() if isinstance(v, bool) and k != "sandbox"},
        {k: v for k, v in res["manifest"].items() if isinstance(v, bool) and k != "sandbox"},
        s1["criteria"], g26["criteria"], man["criteria"]]
res["not_sandbox"] = bool(not (s1["sandbox"] or g26["sandbox"] or man["sandbox"]))
res["all_true"] = bool(all(all(d.values()) for d in flat) and res["closing_block_names_the_manifest"] and res["not_sandbox"]
                       and res["step_26"]["rows_beyond_the_bounds"] == 0)
with io.open(HERE + "/verify_JPG1M-r.json", "w", encoding="utf-8", newline="\n") as f:
    f.write(json.dumps(res, indent=1, ensure_ascii=False) + "\n")
for k in ("payload_copies", "s1", "step_26", "manifest", "out_files", "data_dir_new", "drive_e_top", "not_sandbox", "all_true"):
    print(k, json.dumps(res[k], ensure_ascii=False))
