# -*- coding: utf-8 -*-
"""The two arrays the figure needs and zang.py does not store: the weight distribution on the pool, and the
per-bin closure on the held-out full files.  Same code path (this imports zang), so the numbers agree with
zang.json by construction."""
import glob
import json
import os
import sys

import numpy as np

os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import zang as Z  # noqa: E402


def main():
    nown, ntest = 20, 6
    fr = sorted(glob.glob(os.path.join(Z.DATADIR, "full_*.bin")))
    fs = sorted(glob.glob(os.path.join(Z.DATADIR, "part_*.bin")))[:24]
    fown = fr[:nown]
    ftest = fr[nown:nown + ntest] or fown[:ntest]
    with open(Z.TAB, encoding="utf-8") as fh:
        tab = json.load(fh)
    own = {}
    for label, key, use in Z.SETS:
        if key is None:
            continue
        own[label] = Z.accum(fown, tab[key])
    tgt = Z.target_tables(tab, own)
    out = {"hist": {}, "closure": {}, "targets": {}}

    # ---- the weight distribution: every 100th pair of the pool
    hist = {}
    for label, key, use in Z.SETS:
        if key is None:
            continue
        w = []
        for f in fs:
            a, col = Z.read(f)
            c, phi, _ = Z.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
            mb, ptb, absyb = col(11), col(14), np.abs(col(15))
            ip, iy, _, _ = Z.binning(tab[key], ptb, absyb)
            ny, npt = own[label]["n"].shape
            ci, cj = np.clip(iy, 0, ny - 1), ip
            base, H = 1.0 + c * c, Z.harmonics(c, phi)
            f_t = base.copy()
            f_o = base.copy()
            for i in use:
                f_t += tgt[label]["A"][ci, cj, i] * H[i]
                f_o += own[label]["A"][ci, cj, i] * H[i]
            ww = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
            ww = ww[(iy >= 0) & (mb >= 81.0) & (mb < 101.0)]
            w.append(ww[::100])
            del a, c, phi, H, base, f_t, f_o
        w = np.concatenate(w)
        h, e = np.histogram(w, bins=60, range=(0.6, 1.6), density=True)
        hist[label] = {"edges": e.tolist(), "density": h.tolist(), "n": int(w.size),
                       "mean": float(w.mean()), "q": [float(x) for x in np.percentile(w, [1, 5, 50, 95, 99])]}
        print("%-9s weight histogram: %d pairs, mean %.5f, 1/5/50/95/99 pct %.3f %.3f %.3f %.3f %.3f" % (
            label, w.size, w.mean(), *hist[label]["q"]), flush=True)
    out["hist"] = hist

    # ---- the per-bin closure on the held-out full files
    for label, key, use in Z.SETS:
        if key is None:
            continue
        counts = {label: 0}
        wf = Z.make_wfun(tgt, own, label, counts)
        got = Z.accum(ftest, tab[key], wf)
        rows = []
        for j in range(got["n"].shape[0]):
            for k in range(got["n"].shape[1]):
                if got["n"][j, k] < 2000 or tgt[label]["empty"][j][k]:
                    continue
                for i in use:
                    em, es = float(tgt[label]["error"][j][k]), float(got["E"][j, k, i])
                    d = float(got["A"][j, k, i]) - float(tgt[label]["A"][j, k, i])
                    rows.append({"y": j, "pt": k, "i": i, "target": float(tgt[label]["A"][j, k, i]),
                                 "got": float(got["A"][j, k, i]), "d": d, "em": em, "es": es,
                                 "z": abs(d) / max(1e-12, max(em, es))})
        out["closure"][label] = rows
        wr = max(rows, key=lambda r: r["z"])
        print("  %-9s %d rows, worst %.2f sigma (A%d, |y| bin %d, pT bin %d)" % (
            label, len(rows), wr["z"], wr["i"], wr["y"], wr["pt"]), flush=True)
        out["targets"][label] = {"A0_target": tgt[label]["A"].tolist(),
                                 "A0_own": own[label]["A"].tolist(),
                                 "n_own": own[label]["n"].tolist(), "empty": tgt[label]["empty"].tolist(),
                                 "pt_edges": [float(x) for x in tgt[label]["pt_edges"]],
                                 "y_bins": [[float(a), float(b)] for a, b in tgt[label]["y_bins"]]}
    json.dump(out, open(os.path.join(HERE, "zang_fig.json"), "w", encoding="utf-8"), indent=1)
    print("wrote zang_fig.json", flush=True)


if __name__ == "__main__":
    main()
