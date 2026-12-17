import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tmrev1

OUT = os.path.dirname(os.path.abspath(__file__))


def main():
    line = sys.argv[1]           # psi2S Y1S Y2S Y3S
    root = sys.argv[2]           # input root (contains <line>/)
    dest = sys.argv[3]           # output dir for <line>.npz etc
    parts = sys.argv[4].split(",")
    line_dir = os.path.join(root, line)
    tab = tmrev1.load_tables(line_dir)
    pdir = os.path.join(dest, "partial")
    os.makedirs(pdir, exist_ok=True)
    os.makedirs(dest, exist_ok=True)
    for part in parts:
        stem = os.path.splitext(part)[0]
        pfile = os.path.join(pdir, "%s_%s.npz" % (line, stem.split("part_")[-1]))
        if os.path.exists(pfile):
            print("skip", part, "(partial exists)")
            continue
        t0 = time.time()
        r = tmrev1.compute_part(line_dir, part, tab, {"checks": True})
        np.savez(pfile,
                 N=r["hist"]["N"], Nnp=r["hist"]["Nnp"], B=r["hist"]["B"],
                 n_in_N=np.array(r["n_in"]["N"]), n_in_Nnp=np.array(r["n_in"]["Nnp"]),
                 n_in_B=np.array(r["n_in"]["B"]), n_pairs=np.array(r["n_pairs"]))
        dt = time.time() - t0
        print("%s %s n=%d N=%d Nnp=%d B=%d good_false=%.6g cosd[%.3g,%.3g] dt=%.1fs"
              % (line, part, r["n_pairs"], r["n_in"]["N"], r["n_in"]["Nnp"],
                 r["n_in"]["B"],
                 r["diag_variants"]["B"]["good_false_share"],
                 r["diag_variants"]["B"]["cosd_min"],
                 r["diag_variants"]["B"]["cosd_max"], dt))
        sys.stdout.flush()


if __name__ == "__main__":
    main()
