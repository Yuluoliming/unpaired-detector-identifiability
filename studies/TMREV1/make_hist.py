import json
import os
import sys

import numpy as np


def stems_for(root, line):
    m = json.load(open(os.path.join(root, line, "manifest.json")))
    return [os.path.splitext(p["file"])[0].split("part_")[-1] for p in m["parts"]], \
           [p["n_pairs"] for p in m["parts"]]


def main():
    line = sys.argv[1]
    root = sys.argv[2]
    dest = sys.argv[3]
    stems, npairs = stems_for(root, line)
    pdir = os.path.join(dest, "partial")
    acc = None
    n_in = {"N": 0, "Nnp": 0, "B": 0}
    n_pairs = 0
    n_parts_done = 0
    for stem in stems:
        pfile = os.path.join(pdir, "%s_%s.npz" % (line, stem))
        if not os.path.exists(pfile):
            print("MISSING partial", pfile)
            sys.exit(1)
        z = np.load(pfile)
        if acc is None:
            acc = {"N": z["N"].copy(), "Nnp": z["Nnp"].copy(), "B": z["B"].copy()}
        else:
            for v in acc:
                acc[v] += z[v]
        n_in["N"] += int(z["n_in_N"])
        n_in["Nnp"] += int(z["n_in_Nnp"])
        n_in["B"] += int(z["n_in_B"])
        n_pairs += int(z["n_pairs"])
        n_parts_done += 1
    if acc is None:
        print("no partials")
        sys.exit(1)
    out = os.path.join(dest, "%s.npz" % line)
    np.savez(out, N=acc["N"], Nnp=acc["Nnp"], B=acc["B"])
    counts = {
        "line": line,
        "parts": n_parts_done,
        "pairs_read": n_pairs,
        "pairs_read_from_manifest": int(sum(npairs)),
        "variants": {v: {"pairs_in_histogram": n_in[v],
                         "sum_w": float(acc[v][0].sum()),
                         "sum_w2": float(acc[v][1].sum())} for v in ("N", "Nnp", "B")},
    }
    with open(os.path.join(dest, "%s_counts.json" % line), "w") as f:
        json.dump(counts, f, indent=1)
    print(json.dumps(counts, indent=1))
    print("C8 N==Nnp entering:", n_in["N"] == n_in["Nnp"])


if __name__ == "__main__":
    main()
