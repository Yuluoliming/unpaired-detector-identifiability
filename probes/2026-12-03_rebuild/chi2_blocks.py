# -*- coding: utf-8 -*-
"""chi2 by block of rows, for the variants of jointrefit.py (same runs, repeated; prints sums and row counts).
Blocks: control bins, window count / mean / variance / charge, tail, prior, yield; Z and J/psi apart.
Probe, sandbox.  Known answer: each variant's total equals jointrefit.json's refrozen chi2 to 1e-6."""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import jointrefit as JR  # noqa: E402

KC, K1, KB, KF, RES = JR.KC, JR.K1, JR.KB, JR.KF, JR.RES


def blocks(ctx):
    b, pos = {}, 0
    for i, res in enumerate(RES):
        t = "Z" if i == 0 else "J"
        cells = KF.CELLS[res]
        for k in range(len(cells)):
            nb = len(ctx[res]["recs"][k]["xc"])
            b.setdefault(t + " control", []).extend(range(pos, pos + nb))
            for j, nm in enumerate(("count", "mean", "variance", "charge", "tail")):
                b.setdefault(t + " " + nm, []).append(pos + nb + j)
            pos += nb + 5
        if i == 0:
            b["prior"] = list(range(pos, pos + 12))
            pos += 12
        b[t + " yield"] = list(range(pos, pos + len(cells)))
        pos += len(cells)
    return b, pos


def main():
    ref = json.load(open(os.path.join(HERE, "jointrefit.json"), encoding="utf-8"))["variants"]
    kj = json.load(open(os.path.join(JR.FIT, "kjoint.json"), encoding="utf-8"))
    x0 = np.array(kj["par"], float)
    out = {}
    for tag, nt, fl, ch in JR.VARIANTS:
        os.environ["KF_J_MODEL"] = JR.TABLE if nt else JR.ADOPTED_TABLE
        for i, r in enumerate(RES):
            KF.MEAN_FLOOR[r] = JR.FLOOR["Z" if i == 0 else "J"] * fl["Z" if i == 0 else "J"]
        ctx = K1.context(prior_once=True)
        x = x0
        for _ in range(2):
            KC.TABLE.clear()
            KC.MODE["on"] = False
            KC.measured(ctx, x)
            KC.MODE["on"] = ch
            KB.refreeze(x, ctx)
            o = K1.two_pass(x, ctx)
            x = o["x2"]
        r = KB.r_of(x, ctx)
        KC.MODE["on"] = False
        b, n = blocks(ctx)
        assert n == r.size
        tot = float(r @ r)
        assert abs(tot - ref[tag]["second"]["chi2_2"]) < 1e-6, (tag, tot)
        out[tag] = {k: [float(r[v] @ r[v]), len(v)] for k, v in b.items()}
        out[tag]["total"] = [tot, int(n)]
    keys = [k for k in out["V0"] if k != "total"] + ["total"]
    print("%-12s rows " % "block" + " ".join("%8s" % t for t in out))
    for k in keys:
        print("%-12s %4d " % (k, out["V0"][k][1]) + " ".join("%8.1f" % out[t][k][0] for t in out))
    json.dump(out, open(os.path.join(HERE, "chi2_blocks.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
