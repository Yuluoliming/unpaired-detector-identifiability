"""HDREV1 Part C: charmonium histograms (SPEC 5.3) + Part C/D self-checks."""
import os
for _k, _v in (("CUDA_VISIBLE_DEVICES", "-1"), ("OMP_NUM_THREADS", "4"),
               ("NUMEXPR_NUM_THREADS", "4"), ("PYTHONIOENCODING", "utf-8")):
    os.environ[_k] = _v
import json
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from X_common import (ONIA_CELLS, cell_of, cell_sel, decay_point,
                      fill_hist, mass_form2, new_hist, ptpair, region_edges,
                      steps_mask, wrap)  # noqa: E402

OUT = os.path.dirname(os.path.abspath(__file__))
TAGS = ("B", "C")


def load(tag, stem):
    return np.load(os.path.join(OUT, f"A_{stem}_{tag}.npz"))


def promote(d):
    return {k: d[k].astype(np.float64)
            for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2")}


def main():
    t0 = time.time()
    hists = {}
    for reg in ("Jpsi", "psi2S"):
        for k in ("os", "ss", "os_all", "ss_all"):
            hists[f"{reg}_{k}"] = new_hist(reg)

    hcounts = {}
    direct = {}          # direct boolean-mask counts for check 3
    for reg in ("Jpsi", "psi2S"):
        for k in ("os", "ss", "os_all", "ss_all"):
            direct[f"{reg}_{k}"] = 0
    chk = {"dxy_missing_not_valid_violations": 0}
    sign = {"n_ok_steps": 0, "n_L_gt_0p5": 0, "n_L_lt_m0p5": 0}
    ang = {"n_ok": 0, "n_out_of_range": 0, "n_small_move": 0}
    n_side_diff = {"B": 0, "C": 0}

    for tag in TAGS:
        hcounts[tag] = {}
        for stem in ("charm_os", "charm_ss"):
            d = load(tag, stem)
            p = promote(d)
            pt1, eta1, phi1 = p["pt1"], p["eta1"], p["phi1"]
            pt2, eta2, phi2 = p["pt2"], p["eta2"], p["phi2"]
            m = d["m"].astype(np.float64)
            cell = cell_of(pt1, eta1, pt2, eta2)
            steps = steps_mask(pt1, pt2)
            in_onia = cell_sel(cell, ONIA_CELLS)
            dp = decay_point(pt1, phi1, pt2, phi2, d["q1"].astype(np.float64),
                             d["dxy1"].astype(np.float64), d["dxy2"].astype(np.float64),
                             d["dxyErr1"].astype(np.float64),
                             d["dxyErr2"].astype(np.float64))
            valid, ok = dp["valid"], dp["ok"]

            # check 7: dxy == -999 => pair not valid  (assert)
            dxy1 = d["dxy1"]
            dxy2 = d["dxy2"]
            miss = (dxy1 == -999) | (dxy2 == -999)
            nv = int((miss & valid).sum())
            chk["dxy_missing_not_valid_violations"] += nv
            assert nv == 0, f"{tag} {stem}: dxy -999 but valid"

            base = steps & in_onia
            hc = {"steps_in_onia_cell": int(base.sum())}
            if stem == "charm_os":
                hc["valid"] = int((base & valid).sum())
                hc["ok"] = int((base & valid & ok).sum())
            else:
                hc["valid"] = int((base & valid).sum())
            hcounts[tag][stem] = hc

            if stem == "charm_os":
                pp_stored = ptpair(pt1, phi1, pt2, phi2)
                mc = np.where(ok,
                              mass_form2(pt1, eta1, dp["phi1v"], pt2, eta2,
                                         dp["phi2v"]),
                              m)
                ptv = ptpair(pt1, dp["phi1v"], pt2, dp["phi2v"])
                for reg in ("Jpsi", "psi2S"):
                    hists[f"{reg}_os"] = fill_hist(hists[f"{reg}_os"], reg,
                                                   ONIA_CELLS, steps & valid,
                                                   cell, ptv, mc)
                    hists[f"{reg}_os_all"] = fill_hist(hists[f"{reg}_os_all"], reg,
                                                       ONIA_CELLS, steps, cell,
                                                       pp_stored, m)
                    e = region_edges(reg)[0]
                    direct[f"{reg}_os"] += int((steps & valid & in_onia
                                                & (mc >= e[0]) & (mc < e[-1])).sum())
                    direct[f"{reg}_os_all"] += int((steps & in_onia
                                                    & (m >= e[0]) & (m < e[-1])).sum())
                # check 4: side of 2.70 and 3.50 differs between m and mc
                sel = steps & valid & ok
                sd = (((m[sel] < 2.70) != (mc[sel] < 2.70))
                      | ((m[sel] < 3.50) != (mc[sel] < 3.50)))
                n_side_diff[tag] = int(sd.sum())
                # check 5: decay-point sign convention
                sel5 = steps & ok
                ux = dp["px"][sel5] / dp["ptp"][sel5]
                uy = dp["py"][sel5] / dp["ptp"][sel5]
                L = dp["vx"][sel5] * ux + dp["vy"][sel5] * uy
                sign["n_ok_steps"] += int(sel5.sum())
                sign["n_L_gt_0p5"] += int((L > 0.5).sum())
                sign["n_L_lt_m0p5"] += int((L < -0.5).sum())
                # check 6: moved angles
                okk = sel5
                a1 = dp["phi1v"][okk]
                a2 = dp["phi2v"][okk]
                rng = (a1 >= -np.pi) & (a1 < np.pi) & (a2 >= -np.pi) & (a2 < np.pi)
                d1 = np.abs(wrap(a1 - phi1[okk]))
                d2 = np.abs(wrap(a2 - phi2[okk]))
                ang["n_ok"] += int(okk.sum())
                ang["n_out_of_range"] += int((~rng).sum())
                ang["n_small_move"] += int(((d1 < 0.5) & (d2 < 0.5)).sum())
            else:
                pp_stored = ptpair(pt1, phi1, pt2, phi2)
                for reg in ("Jpsi", "psi2S"):
                    hists[f"{reg}_ss"] = fill_hist(hists[f"{reg}_ss"], reg,
                                                   ONIA_CELLS, steps & valid,
                                                   cell, pp_stored, m)
                    hists[f"{reg}_ss_all"] = fill_hist(hists[f"{reg}_ss_all"], reg,
                                                       ONIA_CELLS, steps, cell,
                                                       pp_stored, m)
                    e = region_edges(reg)[0]
                    direct[f"{reg}_ss"] += int((steps & valid & in_onia
                                                & (m >= e[0]) & (m < e[-1])).sum())
                    direct[f"{reg}_ss_all"] += int((steps & in_onia
                                                    & (m >= e[0]) & (m < e[-1])).sum())
        print(f"  file {tag} done {time.time()-t0:.1f}s", flush=True)

    np.savez(os.path.join(OUT, "C_charm.npz"),
             **{k: v for k, v in hists.items()})
    with open(os.path.join(OUT, "H_counts.json"), "w", encoding="utf-8") as fh:
        json.dump(hcounts, fh, indent=1)

    # ---------------- self-checks 1, 3, 4, 5, 6 ----------------
    res = {"part": "C"}
    c1 = {}
    for k, h in hists.items():
        reg = k.split("_")[0]
        cs = ONIA_CELLS
        zero_out = 0
        for c in range(20):
            if c not in cs:
                zero_out += int(np.count_nonzero(h[c]))
        c1[k] = {"shape": list(h.shape), "sum": float(h.sum()),
                 "all_nonneg_int": bool(np.all(h >= 0) and np.all(h == np.round(h))),
                 "nonzero_outside_cell_set": zero_out}
    res["check1"] = c1
    res["check3_direct_counts"] = {k: {"hist_sum": float(hists[k].sum()),
                                       "mask_count": int(direct[k]),
                                       "match": float(hists[k].sum()) == direct[k]}
                                   for k in hists}
    res["check3_all_match"] = all(v["match"] for v in res["check3_direct_counts"].values())
    res["check4_sums"] = {"Jpsi_os": float(hists["Jpsi_os"].sum()),
                          "Jpsi_os_all": float(hists["Jpsi_os_all"].sum()),
                          "psi2S_os": float(hists["psi2S_os"].sum()),
                          "psi2S_os_all": float(hists["psi2S_os_all"].sum()),
                          "side_diff_per_file": n_side_diff,
                          "side_diff_total": int(sum(n_side_diff.values()))}
    res["check5"] = dict(sign)
    res["check5_ratio"] = (sign["n_L_gt_0p5"] / sign["n_L_lt_m0p5"]
                           if sign["n_L_lt_m0p5"] else None)
    res["check5_pass"] = bool(sign["n_L_lt_m0p5"] == 0
                              or sign["n_L_gt_0p5"] / sign["n_L_lt_m0p5"] >= 5.0)
    res["check6"] = dict(ang)
    res["check6_fraction_small_move"] = (ang["n_small_move"] / ang["n_ok"]
                                         if ang["n_ok"] else None)
    res["check6_pass"] = bool(ang["n_out_of_range"] == 0
                              and ang["n_ok"] > 0
                              and ang["n_small_move"] / ang["n_ok"] >= 0.999)
    res["check7_violations"] = chk["dxy_missing_not_valid_violations"]
    res["wall_seconds"] = round(time.time() - t0, 1)
    res["H_counts"] = hcounts
    with open(os.path.join(OUT, "X_selfchecks_C.json"), "w", encoding="utf-8") as fh:
        json.dump(res, fh, indent=1)
    print(json.dumps({k: res[k] for k in
                      ("check3_all_match", "check4_sums", "check5", "check5_pass",
                       "check6", "check6_fraction_small_move", "check6_pass",
                       "check7_violations")}, indent=1), flush=True)
    print(f"[C] done in {time.time()-t0:.1f}s", flush=True)


if __name__ == "__main__":
    main()
