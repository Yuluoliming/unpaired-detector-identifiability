# -*- coding: utf-8 -*-
"""Is the Z's excess at 97-101 GeV spread over the data taking or does it sit in a few runs?  (probe; CPU, data only)

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: rn_z_regions_network.py and rn_z_wing_in_variance.py: about 2,000 pairs too many at 97-101 GeV in the cells
4 + 9, the same with nine response models, in the four 1 GeV bins 97..100 (+678 +560 +437 +382 pairs) and nothing in
101..104.  That profile is what a copy of the Z peak displaced by about +7 % in mass looks like.  One cause that
would give such a copy: a small part of the data reconstructed with a momentum scale off by a fixed factor (a
magnetic field value, a reconstruction condition), which would sit in particular runs.  The pair files of
2026-12-03 (D:/otus_program_data/dimuon_dxy_v1/z_B.npz, z_C.npz; read from the open-data records 12365, 12366) carry
the run number.

What is done: pairs of the two files, cells from the reconstructed pT and eta (otus_fastsim.anchors.cells.assign,
as the data side of the fit), cells 4 + 9.  Per run: pairs in the peak [89, 93), in the wing [97, 101) and beyond
[101, 106).  The share wing / peak of all runs together is the reference; a run's excess is wing - share * peak.
Read: (1) the per-run chi2 of wing against share * peak (runs with at least 50 expected wing pairs; runs below that
pooled in order of run number until 50 are expected); (2) how many runs carry half of the excess over the model
(2,057 pairs, rn_z_regions.json); (3) the same split by the two data-taking periods (files B and C).

Known answer KB1 (reported, not gating): the pairs of the two files with 60 <= m < 120 in the five cells equal the
layer's counts (824,963  1,525,381  949,840  1,043,037  783,948 for cells 4, 8, 9, 13, 14) if the files hold the same
selection (opposite sign, exactly two muons).  If they do not, the difference is reported and read before going on.
Predictions, written before the run (2026-12-04; probabilities mine):
  PR1 (0.3)  concentrated: there are runs or pooled groups whose wing count exceeds share * peak by more than 5 of its
             errors, and those above 3 errors carry together more than 1,000 pairs of excess.
  PR2 (0.6)  spread: the chi2 of the per-run comparison per degree of freedom is below 1.3 and no run is above 5 errors.
  PR3 (0.6)  the share wing / peak of period B and of period C agree within 2 combined errors.
usage: python -B rn_z_wing_by_run.py -> rn_z_wing_by_run.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
SRC = "D:/otus_program_data/dimuon_dxy_v1"
CELLS = (4, 8, 9, 13, 14)
LAYER = {4: 824963, 8: 1525381, 9: 949840, 13: 1043037, 14: 783948}


def load():
    from otus_fastsim.anchors import cells as grid
    out = []
    for per in ("B", "C"):
        with np.load(os.path.join(SRC, "z_%s.npz" % per)) as d:
            v = {k: np.asarray(d[k]) for k in ("m", "pt1", "eta1", "pt2", "eta2", "run")}
        a = grid.assign(v["pt1"].astype(np.float64), v["eta1"].astype(np.float64), v["pt2"].astype(np.float64), v["eta2"].astype(np.float64))
        out.append({"per": per, "m": v["m"], "run": v["run"], "cell": np.asarray(a["cell"])})
    return out


def per_run(m, run, lo, hi):
    sel = (m >= lo) & (m < hi)
    r, n = np.unique(run[sel], return_counts=True)
    return dict(zip(r.tolist(), n.tolist()))


def main():
    parts = load()
    res = {"label": "probe; the Z's 97-101 GeV excess by run, cells 4 + 9, data only"}
    # KB1
    mine = {c: int(sum(((p["cell"] == c) & (p["m"] >= 60) & (p["m"] < 120)).sum() for p in parts)) for c in CELLS}
    res["KB1"] = {"mine": mine, "layer": LAYER, "pass": bool(all(mine[c] == LAYER[c] for c in CELLS))}
    print("KB1", json.dumps(res["KB1"]), flush=True)
    rows = []
    for p in parts:
        k = np.isin(p["cell"], (4, 9))
        m, run = p["m"][k], p["run"][k]
        pk, wg, bd = per_run(m, run, 89, 93), per_run(m, run, 97, 101), per_run(m, run, 101, 106)
        for r in sorted(pk):
            rows.append((p["per"], r, pk[r], wg.get(r, 0), bd.get(r, 0)))
    per = np.array([0 if x[0] == "B" else 1 for x in rows])
    run = np.array([x[1] for x in rows])
    pk, wg, bd = (np.array([x[i] for x in rows], float) for i in (2, 3, 4))
    share = wg.sum() / pk.sum()
    res["totals"] = {"runs": int(run.size), "peak": float(pk.sum()), "wing": float(wg.sum()), "beyond": float(bd.sum()), "share_wing_over_peak": float(share)}
    print("runs %d  peak %.0f  wing %.0f  beyond %.0f  share %.5f" % (run.size, pk.sum(), wg.sum(), bd.sum(), share), flush=True)
    # groups: single runs with >= 50 expected wing pairs, the others pooled in run order
    groups, cur = [], []
    for i in np.argsort(run, kind="stable"):
        if share * pk[i] >= 50:
            groups.append([i])
        else:
            cur.append(i)
            if share * pk[cur].sum() >= 50:
                groups.append(cur)
                cur = []
    if cur:
        groups.append(cur)
    g_pk = np.array([pk[g].sum() for g in groups])
    g_wg = np.array([wg[g].sum() for g in groups])
    exp = share * g_pk
    err = np.sqrt(exp * (1 + share))                               # wing Poisson plus the peak's own fluctuation
    pull = (g_wg - exp) / err
    res["per_group"] = {"groups": len(groups), "chi2": float(pull @ pull), "ndf": len(groups) - 1, "largest_pull": float(pull.max()), "smallest_pull": float(pull.min()),
                        "above_3": int((pull > 3).sum()), "below_minus_3": int((pull < -3).sum()), "excess_pairs_in_groups_above_3": float((g_wg - exp)[pull > 3].sum())}
    print("groups %d  chi2 %.1f / %d  largest pull %+.2f  smallest %+.2f  above 3: %d (excess %.0f pairs)  below -3: %d"
          % (len(groups), pull @ pull, len(groups) - 1, pull.max(), pull.min(), (pull > 3).sum(), (g_wg - exp)[pull > 3].sum(), (pull < -3).sum()), flush=True)
    top = np.argsort(-pull)[:12]
    res["top_groups"] = [{"runs": [int(run[i]) for i in groups[j]][:6], "n_runs": len(groups[j]), "peak": float(g_pk[j]), "wing": float(g_wg[j]), "expected": float(exp[j]), "pull": float(pull[j])} for j in top]
    for t in res["top_groups"]:
        print("   runs %s%s  peak %6.0f  wing %5.0f  expected %6.1f  pull %+.2f" % (t["runs"], " ..." if t["n_runs"] > 6 else "", t["peak"], t["wing"], t["expected"], t["pull"]))
    # periods
    sh = {}
    for j, name in enumerate(("B", "C")):
        a, b = wg[per == j].sum(), pk[per == j].sum()
        sh[name] = [float(a / b), float(np.sqrt(a) / b), float(b), float(a)]
    d = (sh["B"][0] - sh["C"][0]) / np.hypot(sh["B"][1], sh["C"][1])
    res["periods"] = {"share_and_error_peak_wing": sh, "difference_in_errors": float(d)}
    print("periods: B %.5f+-%.5f  C %.5f+-%.5f  difference %+.2f errors" % (sh["B"][0], sh["B"][1], sh["C"][0], sh["C"][1], d))
    # thirds of the run range, to see a drift
    order = np.argsort(run, kind="stable")
    cum = np.cumsum(pk[order])
    cuts = np.searchsorted(cum, cum[-1] * np.arange(1, 10) / 10.0)
    tenths = []
    for a, b in zip(np.r_[0, cuts], np.r_[cuts, run.size]):
        ii = order[a:b]
        tenths.append([int(run[ii].min()), int(run[ii].max()), float(wg[ii].sum() / pk[ii].sum()), float(np.sqrt(wg[ii].sum()) / pk[ii].sum())])
    res["tenths_of_the_data_in_run_order"] = tenths
    print("tenths in run order (first run, last run, share, error):")
    for t in tenths:
        print("   %d-%d  %.5f+-%.5f  (%+.2f errors from all)" % (t[0], t[1], t[2], t[3], (t[2] - share) / t[3]))
    pg = res["per_group"]
    res["PR1"] = {"hit": bool(pg["largest_pull"] > 5 and pg["excess_pairs_in_groups_above_3"] > 1000)}
    res["PR2"] = {"chi2_per_ndf": pg["chi2"] / pg["ndf"], "hit": bool(pg["chi2"] / pg["ndf"] < 1.3 and pg["largest_pull"] <= 5)}
    res["PR3"] = {"difference_in_errors": float(d), "hit": bool(abs(d) < 2)}
    for k in ("PR1", "PR2", "PR3"):
        print(k, json.dumps(res[k]))
    json.dump(res, open(os.path.join(HERE, "rn_z_wing_by_run.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
