"""HDREV1 Part D: Upsilon and Z histograms (SPEC 5.4) + self-checks."""
import os
for _k, _v in (("CUDA_VISIBLE_DEVICES", "-1"), ("OMP_NUM_THREADS", "4"),
               ("NUMEXPR_NUM_THREADS", "4"), ("PYTHONIOENCODING", "utf-8")):
    os.environ[_k] = _v
import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from X_common import (ONIA_CELLS, Z_CELLS, cell_of, cell_sel, decay_point,
                      fill_hist, new_hist, ptpair, region_edges,
                      steps_mask)  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
TAGS = ("B", "C")


def load(tag, stem):
    return np.load(os.path.join(OUT, f"A_{stem}_{tag}.npz"))


def main():
    t0 = time.time()
    hists = {}
    for reg, keys in (("Ups", ("os_all", "os_glob", "ss_all", "ss_glob")),
                      ("Z", ("os_all", "os_glob", "ss_all", "ss_glob"))):
        for k in keys:
            hists[f"{reg}_{k}"] = new_hist(reg)
    direct = {k: 0 for k in hists}
    viol7 = 0
    for tag in TAGS:
        # ---- Upsilon ----
        for stem, sign in (("ups_os", "os"), ("ups_ss", "ss")):
            d = load(tag, stem)
            pt1 = d["pt1"].astype(np.float64)
            eta1 = d["eta1"].astype(np.float64)
            phi1 = d["phi1"].astype(np.float64)
            pt2 = d["pt2"].astype(np.float64)
            eta2 = d["eta2"].astype(np.float64)
            phi2 = d["phi2"].astype(np.float64)
            m = d["m"].astype(np.float64)
            cell = cell_of(pt1, eta1, pt2, eta2)
            steps = steps_mask(pt1, pt2)
            dp = decay_point(pt1, phi1, pt2, phi2, d["q1"].astype(np.float64),
                             d["dxy1"].astype(np.float64), d["dxy2"].astype(np.float64),
                             d["dxyErr1"].astype(np.float64),
                             d["dxyErr2"].astype(np.float64))
            gl = dp["valid"]
            miss = (d["dxy1"] == -999) | (d["dxy2"] == -999)
            viol7 += int((miss & gl).sum())
            pp = ptpair(pt1, phi1, pt2, phi2)
            hists[f"Ups_{sign}_all"] = fill_hist(hists[f"Ups_{sign}_all"], "Ups",
                                                 ONIA_CELLS, steps, cell, pp, m)
            hists[f"Ups_{sign}_glob"] = fill_hist(hists[f"Ups_{sign}_glob"], "Ups",
                                                  ONIA_CELLS, steps & gl, cell, pp, m)
            e = region_edges("Ups")[0]
            onia = cell_sel(cell, ONIA_CELLS)
            direct[f"Ups_{sign}_all"] += int((steps & onia & (m >= e[0])
                                             & (m < e[-1])).sum())
            direct[f"Ups_{sign}_glob"] += int((steps & gl & onia & (m >= e[0])
                                              & (m < e[-1])).sum())
        # ---- Z ----
        d = load(tag, "z")
        pt1 = d["pt1"].astype(np.float64)
        eta1 = d["eta1"].astype(np.float64)
        phi1 = d["phi1"].astype(np.float64)
        pt2 = d["pt2"].astype(np.float64)
        eta2 = d["eta2"].astype(np.float64)
        phi2 = d["phi2"].astype(np.float64)
        m = d["m"].astype(np.float64)
        os_ = d["os"]
        cell = cell_of(pt1, eta1, pt2, eta2)
        dp = decay_point(pt1, phi1, pt2, phi2, d["q1"].astype(np.float64),
                         d["dxy1"].astype(np.float64), d["dxy2"].astype(np.float64),
                         d["dxyErr1"].astype(np.float64),
                         d["dxyErr2"].astype(np.float64))
        gl = dp["valid"]
        miss = (d["dxy1"] == -999) | (d["dxy2"] == -999)
        viol7 += int((miss & gl).sum())
        pp = ptpair(pt1, phi1, pt2, phi2)
        zc = cell_sel(cell, Z_CELLS)
        e = region_edges("Z")[0]
        for sign, sel_sign in (("os", os_), ("ss", ~os_)):
            hists[f"Z_{sign}_all"] = fill_hist(hists[f"Z_{sign}_all"], "Z",
                                               Z_CELLS, sel_sign, cell, pp, m)
            hists[f"Z_{sign}_glob"] = fill_hist(hists[f"Z_{sign}_glob"], "Z",
                                                Z_CELLS, sel_sign & gl, cell, pp, m)
            direct[f"Z_{sign}_all"] += int((sel_sign & zc & (m >= e[0])
                                            & (m < e[-1])).sum())
            direct[f"Z_{sign}_glob"] += int((sel_sign & gl & zc & (m >= e[0])
                                             & (m < e[-1])).sum())
        print(f"  file {tag} done {time.time()-t0:.1f}s", flush=True)

    np.savez(os.path.join(OUT, "D_ups_z.npz"), **hists)

    res = {"part": "D"}
    c1 = {}
    cells_of = {"Ups": ONIA_CELLS, "Z": Z_CELLS}
    for k, h in hists.items():
        reg = k.split("_")[0]
        zero_out = sum(int(np.count_nonzero(h[c])) for c in range(20)
                       if c not in cells_of[reg])
        c1[k] = {"shape": list(h.shape), "sum": float(h.sum()),
                 "all_nonneg_int": bool(np.all(h >= 0) and np.all(h == np.round(h))),
                 "nonzero_outside_cell_set": zero_out}
    res["check1"] = c1
    c2 = {}
    for reg in ("Ups", "Z"):
        for sign in ("os", "ss"):
            a = hists[f"{reg}_{sign}_all"]
            g = hists[f"{reg}_{sign}_glob"]
            c2[f"{reg}_{sign}"] = {"glob_le_all": bool(np.all(g <= a)),
                                   "max_glob_minus_all": float((g - a).max())}
    res["check2"] = c2
    res["check2_pass"] = all(v["glob_le_all"] for v in c2.values())
    res["check3_direct_counts"] = {k: {"hist_sum": float(hists[k].sum()),
                                       "mask_count": int(direct[k]),
                                       "match": float(hists[k].sum()) == direct[k]}
                                   for k in hists}
    res["check3_all_match"] = all(v["match"] for v in res["check3_direct_counts"].values())
    res["check7_violations"] = viol7
    res["wall_seconds"] = round(time.time() - t0, 1)
    with open(os.path.join(OUT, "X_selfchecks_D.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in ("check2", "check2_pass",
                                          "check3_all_match",
                                          "check7_violations")}, indent=1), flush=True)
    print(json.dumps({k: v["sum"] for k, v in c1.items()}, indent=1), flush=True)
    print(f"[D] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
