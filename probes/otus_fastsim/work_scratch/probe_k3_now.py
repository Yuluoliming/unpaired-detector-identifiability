import os, sys, re
sys.path.insert(0, "code")
import numpy as np
import t4c_k3_analyze as K

P = K.PILOT_DIR
tim = {}
for line in open(os.path.join(P, "timings.txt")):
    p = line.split()
    if len(p) == 3:
        tim[(int(p[0]), p[1])] = float(p[2])
print("%-19s %5s %8s %8s %7s %7s %7s %6s" % ("run", "wall", "stored", "accwin", "neffT", "min16", "min12", "ev/s"))
for (st, tag), wall in sorted(tim.items()):
    fp = os.path.join(P, "gen_%d_%s.csv" % (st, tag))
    if not os.path.exists(fp):
        continue
    r = K.analyse(st, fp, wall)
    ne = np.array(r["neff_per_cell"]).reshape(4, 5)
    print("%-19s %5.0f %8d %8d %7.1f %7.1f %7.1f %6.1f" % (
        "%s/%s" % (st, tag), wall, r["n_stored"], r["n_anchor_window"],
        r["neff_total"], r["neff_min_16"], r["neff_min_12"], 20000.0 / wall))
    print("     cells:", np.round(ne, 1).tolist())
