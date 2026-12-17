# -*- coding: utf-8 -*-
"""Counts in the psi(2S) window and its two control bands, above the trigger steps, to size the weight bins.

Nothing is fitted here.  The question: with 162,010 signal pairs in the window (twelve onia cells), which |y|
and pair-pT bins can carry the fifth version spectrum fit, whose rule is: a pair-pT bin enters only above 300
signal pairs, and a |y| bin needs five such bins.
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-27_jpsi_spectrum_from_data"))
import spectrum_fit as F  # noqa: E402
import spectrum_fit3 as H3  # noqa: E402

P1 = F.P1
DK = P1.DK
WIN = (3.5661, 3.8061)
LOW = (3.4461, 3.5661)
HIGH = (3.8061, 3.9261)
STEPS = (8.5, 13.5)
Y4 = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
Y7 = np.array([0.0, 0.3, 0.6, 0.9, 1.2, 1.6, 2.0, 2.4])


def load(folder):
    edge = lambda a: int(round((a - DK.JLO) / DK.JW))
    out = {}
    for p in sorted(glob.glob(os.path.join(os.path.dirname(DK.PAIRS), folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            bj = np.floor((m - DK.JLO) / DK.JW).astype(np.int64)
            reg = np.full(bj.size, 9)
            reg[(bj >= edge(WIN[0])) & (bj < edge(WIN[1]))] = 0
            reg[(bj >= edge(LOW[0])) & (bj < edge(LOW[1]))] = -1
            reg[(bj >= edge(HIGH[0])) & (bj < edge(HIGH[1]))] = 1
            pre = (reg != 9) & (np.asarray(d["nMuon"]) == 2)
            v = {}
            for key in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2"):
                v[key] = np.asarray(d[key][pre], dtype=np.float64)
            reg, m = reg[pre], m[pre]
        dv = P1.derived(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        for key, x in dv.items():
            out.setdefault(key, []).append(x[ok])
        out.setdefault("region", []).append(reg[ok])
        out.setdefault("m", []).append(m[ok])
    return {key: np.concatenate(x) for key, x in out.items()}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    res = {}
    for tag, folder in (("OS", "dimuon_pairs_v1"), ("SS", "dimuon_pairs_ss_v1")):
        X = load(folder)
        ab = (X["mu_lo"] >= STEPS[0]) & (X["mu_hi"] >= STEPS[1])
        r = {"regions": {}}
        for reg, name in ((0, "window"), (-1, "low"), (1, "high")):
            k = X["region"] == reg
            r["regions"][name] = {"all": int(k.sum()), "above": int((k & ab).sum())}
        k = (X["region"] == 0) & ab
        y = X["absy"][k]
        r["per_y"] = {}
        for Y, lab in ((Y4, "Y4"), (Y7, "Y7")):
            iy = np.clip(np.searchsorted(Y, y, side="right") - 1, 0, len(Y) - 2)
            r["per_y"][lab] = [int((iy == j).sum()) for j in range(len(Y) - 1)]
        r["outside_24"] = int((y >= 2.4).sum())
        E = H3.PT_EDGES
        ipt = np.clip(np.searchsorted(E, X["pt"][k], side="right") - 1, 0, len(E) - 2)
        r["per_pt"] = [int((ipt == j).sum()) for j in range(len(E) - 1)]
        r["below_first_pt_edge"] = int((X["pt"][k] < E[0]).sum())
        iy = np.clip(np.searchsorted(Y4, y, side="right") - 1, 0, len(Y4) - 2)
        G = np.zeros((len(Y4) - 1, len(E) - 1), dtype=int)
        np.add.at(G, (iy, ipt), 1)
        r["per_y_pt_Y4"] = G.tolist()
        e1, e2 = H3.E_LO, H3.E_HI
        ilo = np.clip(np.searchsorted(e1, X["mu_lo"][k], side="right") - 1, 0, len(e1) - 2)
        ihi = np.clip(np.searchsorted(e2, X["mu_hi"][k], side="right") - 1, 0, len(e2) - 2)
        r["mu_lo_above"] = int((X["mu_lo"][k] >= STEPS[0]).sum())
        H = np.zeros((len(e1) - 1, len(e2) - 1), dtype=int)
        np.add.at(H, (ilo, ihi), 1)
        r["t1_cells_nonzero"] = int((H > 0).sum())
        r["t1_cells_ge_200"] = int((H >= 200).sum())
        r["t1_cells_total"] = int(H.size)
        res[tag] = r
        print(tag, "regions", json.dumps(r["regions"]), "outside24", r["outside_24"])
        print("   per_y", json.dumps(r["per_y"]))
        print("   per_pt", json.dumps(r["per_pt"]), "below_first", r["below_first_pt_edge"])
        print("   t1 cells", r["t1_cells_nonzero"], "of", r["t1_cells_total"], ">=200:", r["t1_cells_ge_200"])
    print("per_y_pt Y4 rows = |y| 0-0.6, 0.6-1.2, 1.2-1.8, 1.8-2.4 :")
    for row in res["OS"]["per_y_pt_Y4"]:
        print("   ", row)
    with open(os.path.join(HERE, "psi2s_counts.json"), "w", encoding="utf-8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("wrote psi2s_counts.json")


if __name__ == "__main__":
    main()
