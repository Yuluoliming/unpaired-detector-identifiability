import os, re, subprocess, sys, json
sys.path.insert(0, "code")
import numpy as np
import t4c_k3_analyze as K

P = K.PILOT_DIR
tim = {}
tp = os.path.join(P, "timings.txt")
for line in open(tp):
    p = line.split()
    if len(p) == 3:
        tim[(int(p[0]), p[1])] = float(p[2])

# running processes: tag -> etimes
ps = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "ps_snapshot.txt"), errors="replace").read()
running = {}
for line in ps.splitlines():
    if "t4c_onia_bias_gen" not in line or "grep" in line:
        continue
    m = re.search(r"gen_(\d+)_([A-Za-z0-9_]+)\.csv \2 ", line)
    if not m:
        continue
    running[(int(m.group(1)), m.group(2))] = float(line.split()[0])

rows = []
for st in (443, 100443, 553):
    for fn in sorted(os.listdir(P)):
        mm = re.fullmatch(r"gen_(\d+)_(.+)\.csv", fn)
        if not mm or int(mm.group(1)) != st:
            continue
        tag = mm.group(2)
        if (st, tag) in tim:
            wall, state_ = tim[(st, tag)], "done"
        elif (st, tag) in running:
            wall, state_ = running[(st, tag)], "run"
        else:
            continue
        r = K.analyse(st, os.path.join(P, fn), wall)
        ne = np.array(r["neff_per_cell"]).reshape(4, 5)
        rows.append(dict(state=st, tag=tag, status=state_, wall=wall,
                         stored=r["n_stored"], accwin=r["n_anchor_window"],
                         neff=r["neff_total"], min16=r["neff_min_16"], min12=r["neff_min_12"],
                         cells=np.round(ne, 1).tolist()))
print("%-6s %-12s %4s %6s %7s %6s %6s %6s %8s" % ("state", "tag", "st", "wall", "stored", "accwin", "min16", "min12", "min12/s"))
for r in rows:
    print("%-6d %-12s %4s %6.0f %7d %6d %6.1f %6.1f %8.2e" % (
        r["state"], r["tag"], r["status"], r["wall"], r["stored"], r["accwin"],
        r["min16"], r["min12"], r["min12"] / r["wall"]))
print()
for r in rows:
    print(r["state"], r["tag"], "cells:", r["cells"])
json.dump(rows, open("C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/work_scratch/t4c_k3_partial_metrics.json", "w"), indent=1)
