import sys, os, json
sys.path.insert(0, "code")
import numpy as np
import t4c_k3_analyze as K

runs = [
    (443, "unbiased", 629.359565654), (443, "pow1_ref4", 928.107972402),
    (100443, "unbiased", 605.339735212), (100443, "pow1_ref4", 1076.433862585),
]
for st, tag, wall in runs:
    p = os.path.join(K.PILOT_DIR, "gen_%d_%s.csv" % (st, tag))
    r = K.analyse(st, p, wall)
    ne = np.array(r["neff_per_cell"]).reshape(4, 5)
    n = np.array(r["n_per_cell"]).reshape(4, 5)
    print("=== state", st, tag, "stored", r["n_stored"], "bad", r["n_bad_rows"],
          "accwin", r["n_anchor_window"], "neff_tot %.1f" % r["neff_total"],
          "min16 %.2f" % r["neff_min_16"], "min12 %.2f" % r["neff_min_12"])
    print("  N per cell (rows=ieta 0..3, cols=ipt 0..4):")
    for i in range(4):
        print("   ", n[i], " N_eff:", np.round(ne[i], 1))
