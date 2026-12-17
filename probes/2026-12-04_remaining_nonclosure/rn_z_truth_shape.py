# -*- coding: utf-8 -*-
"""Is the Z's wing excess in the truth line shape?  Our truth sample against the full simulation's, at generator level
(probe; CPU).

Label: probe; my implementation (Fable), no second implementation.  Sandbox numbers, not results.
Why: rn_z_shape.py found, with the model of the twelve-parameter fit (c = s = 0), data over model 1.019 +- 0.003 in
97-101 GeV and 1.005 +- 0.002 in 81-85, with the peak at 1.003 and the two shoulders at 0.993.  Two readings: the
resolution has tails that the kernel lacks, or the truth line shape of our sample (ZTG1-r: PYTHIA 8 alone, leading
order, weights A x T x U) differs from nature's in the wings.  The second is tested here without any detector: the
CMS full-simulation sample (open data record 12353, DYJetsToLL, MadGraph + PYTHIA 6) keeps the generated muons that
were matched to reconstructed ones.  Its generated dimuon mass is compared with ours, cell by cell.

Selections (written down because they differ)
  ours       the pool of the fit (zt_build_ref.build_pool: 24 part files): both muons after radiation with
             pT > 3.5 and |eta| < 2.4; weights A x T x U (also shown: no weight).
  full sim   shards of sim12353_muons_v1: matched muons of caliber B', reco pT > 3.5, |reco eta| < 2.4, exactly two
             such muons in the event, nMuon == 2, opposite reconstructed and opposite generated charge
             (g3fit3.build_pool_z without its cap).  Two samples: the val and test splits (as G3 used), and all
             three splits.  The train split was never read by G3 because the kernel was trained on it; here only
             GENERATED quantities of the pairs are used and no kernel is involved, so that reason does not apply,
             and the train split brings the statistical error of the 97-101 GeV region from about 0.8 % to 0.3 %.
             The predictions are judged on val + test (as first written); all three splits are the precise reading,
             and the two must agree within their errors.
  both       cell = 5 * (class of the mean |eta|) + (class of the mean pT), from the GENERATED muons; mass from the
             generated muons (after radiation); 1 GeV bins from 60 to 120.
The full simulation carries its reconstruction efficiency; within a cell that changes the mass shape only through
the kinematics.  Not removed.

A known difference, written before the run: MadGraph's default model has a fixed-width Z with M = 91.188, PYTHIA 8 a
running width; on 2026-11-28 the two peaks before radiation were measured 31 +- 5 MeV apart (probe).  If the CMS
sample has that offset, it alone gives R(97-101) about 1.008 and R(81-85) about 0.992 (d ln f / dm = -+0.25 per GeV
at 8 GeV from the peak).  Nature follows the running-width convention, so that part is the full simulation's own.
The offset is therefore MEASURED here (the shift s of the full simulation's masses that minimises the chi2 between
the two shapes in 0.25 GeV bins of 88-94 GeV, parabola over a grid of 5 MeV), and R is also given with the full
simulation's masses moved by the measured offset.

First run (kept as log_z_truth_shape_first_run_unpack_error.txt): stopped at the first line of main() on my own
half-finished edit (fullsim returned three values, main unpacked two); no number was printed or stored.

Known answer KT1 (gates): the number of full-simulation pairs of the val and of the test split, before the cell
selection, equals studies/G3-r/S2_pool.json's n_pairs_all (488,819 and 490,878).
Predictions, written before the run (2026-12-04; probabilities mine).  R = (full simulation's share) / (ours, weighted)
per region, both normalised inside 81-101, the five cells of the fit summed.
  PT1 (0.5)  R(97-101) > 1.010 (val + test, no shift).
  PT2 (0.6)  the core is the same: |R - 1| < 0.003 in each of 85-89, 89-93, 93-97 (val + test, no shift).
  PT3 (0.6)  R(81-85) is within 0.006 of 1 (val + test, no shift).
  PT4 (0.6)  the measured offset (full simulation's peak minus ours) is between +15 and +50 MeV.
  PT5 (0.6)  with the offset removed and all three splits, |R(97-101) - 1| < 0.006: the truth line shape does not
             account for the data's +1.9 %.
usage: python -B rn_z_truth_shape.py -> rn_z_truth_shape.json
"""
import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
sys.path.insert(0, os.path.join(ROOT, "src"))
os.environ.setdefault("TP_MODE", "real")
M_MU = 0.1056583745
P_SIM = os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\datasets", "sim12353_muons_v1")
CELLS = (4, 8, 9, 13, 14)
REGIONS = ((60, 76), (76, 81), (81, 85), (85, 89), (89, 93), (93, 97), (97, 101), (101, 106), (106, 120))
EDGES = np.arange(60.0, 120.5, 1.0)
FINE = np.arange(88.0, 94.0001, 0.25)
GRID = np.arange(-0.100, 0.1001, 0.005)


def mass(pt1, eta1, phi1, pt2, eta2, phi2):
    e1 = np.sqrt(pt1 * pt1 * np.cosh(eta1) ** 2 + M_MU * M_MU)
    e2 = np.sqrt(pt2 * pt2 * np.cosh(eta2) ** 2 + M_MU * M_MU)
    return np.sqrt(np.clip(2 * M_MU * M_MU + 2 * (e1 * e2 - pt1 * pt2 * (np.cos(phi1 - phi2) + np.sinh(eta1) * np.sinh(eta2))), 0, None))


def cell_of(pt1, eta1, pt2, eta2):
    ie = np.searchsorted(np.array([0.6, 1.2, 1.8, 2.4]), 0.5 * (np.abs(eta1) + np.abs(eta2)), side="right")
    ip = np.searchsorted(np.array([5.0, 8.0, 15.0, 40.0, 200.0]), 0.5 * (pt1 + pt2), side="right")
    ok = (ie < 4) & (ip < 5) & (0.5 * (pt1 + pt2) >= 3.5)
    return np.where(ok, 5 * ie + ip, -1)


def hists(m, cell, w, edges=EDGES):
    return np.stack([np.histogram(m[cell == c], bins=edges, weights=None if w is None else w[cell == c])[0].astype(float) for c in CELLS])


def fullsim():
    from otus_fastsim import caliber
    cols = ("event_index", "muon_index", "split", "nMuon", "gen_pt", "gen_eta", "gen_phi", "gen_charge", "reco_pt", "reco_eta", "reco_charge")
    acc = {k: [] for k in cols}
    for p in sorted(glob.glob(os.path.join(P_SIM, "part-*.npz"))):
        with np.load(p) as z:
            rows = {k: z[k] for k in cols + ("dR", "pass_dxy")}
        g = caliber.mask_from_mapping(rows, "Bprime") & (rows["reco_pt"] > 3.5) & (np.abs(rows["reco_eta"]) < 2.4) & (rows["reco_charge"] != 0)
        for k in cols:
            acc[k].append(rows[k][g])
    good = {k: np.concatenate(v) for k, v in acc.items()}
    out, counts = {}, {}
    for code, name in ((0, "train"), (1, "val"), (2, "test")):
        mk = good["split"] == code
        rows = {k: v[mk] for k, v in good.items()}
        ev = rows["event_index"].astype(np.int64)
        order = np.lexsort((rows["muon_index"].astype(np.int64), ev))
        ev_s = ev[order]
        first = np.flatnonzero(np.r_[True, ev_s[1:] != ev_s[:-1]])
        count = np.diff(np.r_[first, ev_s.size])
        a, b = order[first[count == 2]], order[first[count == 2] + 1]
        opp = rows["reco_charge"][a].astype(np.int64) * rows["reco_charge"][b].astype(np.int64) < 0
        a, b = a[opp], b[opp]
        counts[name] = int(a.size)
        keep = (rows["nMuon"][a] == 2) & (rows["gen_charge"][a].astype(np.int64) * rows["gen_charge"][b].astype(np.int64) < 0)
        a, b = a[keep], b[keep]
        g = lambda k, i: rows[k][i].astype(np.float64)
        out[name] = (g("gen_pt", a), g("gen_eta", a), g("gen_phi", a), g("gen_pt", b), g("gen_eta", b), g("gen_phi", b))
    cat = lambda names: [np.concatenate([out[n][i] for n in names]) for i in range(6)]
    return cat(("val", "test")), cat(("train", "val", "test")), counts


def main():
    t0 = time.time()
    fs, fs_all, counts = fullsim()
    s2 = json.load(open(os.path.join(ROOT, "studies", "G3-r", "S2_pool.json"), encoding="utf-8"))
    ref = {k: int(s2[k]["n_pairs_all"]) for k in ("val", "test")}
    kt1 = bool(all(ref[k] == counts[k] for k in ref))
    print("KT1 full-simulation pairs: mine %s, G3-r's record %s  (%s)" % (counts, ref, "pass" if kt1 else "FAIL"), flush=True)
    out = {"label": "probe; the generated dimuon mass of our truth sample against the full simulation's", "KT1": {"mine": counts, "record": ref, "pass": kt1},
           "pairs_fullsim": counts}
    if not kt1:
        json.dump(out, open(os.path.join(HERE, "rn_z_truth_shape.json"), "w", encoding="utf-8"), indent=1)
        raise SystemExit("KNOWN ANSWER FAILED: stop.")
    mf, cf = mass(*fs), cell_of(fs[0], fs[1], fs[3], fs[4])
    ma, ca = mass(*fs_all), cell_of(fs_all[0], fs_all[1], fs_all[3], fs_all[4])
    hf, ha = hists(mf, cf, None), hists(ma, ca, None)
    print("full simulation: val + test %d pairs (%d in the five cells, 60-120 GeV); all splits %d (%d); %.0f s"
          % (mf.size, int(hf.sum()), ma.size, int(ha.sum()), time.time() - t0), flush=True)
    import tp_build as B  # noqa: F401  (paths of the builders)
    import zt_build_ref as ZB
    pool, W, nf = ZB.build_pool()
    n = int(pool["n"])
    g = lambda k, sl: np.asarray(pool[k][sl], dtype=np.float64)
    a, b = slice(0, n), slice(n, 2 * n)
    mo = mass(g("gpt", a), g("eta", a), g("phi", a), g("gpt", b), g("eta", b), g("phi", b))
    co = cell_of(g("gpt", a), g("eta", a), g("gpt", b), g("eta", b))
    w = np.asarray(W["ATU"], dtype=np.float64)
    ho, ho2, hu = hists(mo, co, w), hists(mo, co, w * w), hists(mo, co, None)
    print("ours: %d pairs, %d in the five cells and 60-120 GeV (sum of weights %.0f); %.0f s" % (n, int(hu.sum()), ho.sum(), time.time() - t0), flush=True)
    cen = 0.5 * (EDGES[1:] + EDGES[:-1])
    win = (cen > 81) & (cen < 101)

    def region_ratios(num, den, vnum, vden):
        res = {}
        nn, dd = num[win].sum(), den[win].sum()
        for lo, hi in REGIONS:
            mk = (cen > lo) & (cen < hi)
            r = (num[mk].sum() / nn) / (den[mk].sum() / dd)
            e = r * np.sqrt(vnum[mk].sum() / num[mk].sum() ** 2 + vden[mk].sum() / den[mk].sum() ** 2)
            res["%d-%d" % (lo, hi)] = [float(r), float(e)]
        return res

    # the peak offset, measured: chi2 between the two core shapes (0.25 GeV bins of 88-94, five cells summed, each
    # normalised in that range) as a function of the shift applied to the full simulation's masses
    in5, on5 = np.isin(ca, CELLS), np.isin(co, CELLS)
    o_f = np.histogram(mo[on5], bins=FINE, weights=w[on5])[0]
    o_f2 = np.histogram(mo[on5], bins=FINE, weights=w[on5] ** 2)[0]
    chi = []
    for s in GRID:
        f_f = np.histogram(ma[in5] - s, bins=FINE)[0].astype(float)
        pf, po = f_f / f_f.sum(), o_f / o_f.sum()
        var = f_f / f_f.sum() ** 2 + o_f2 / o_f.sum() ** 2
        chi.append(float(np.sum((pf - po) ** 2 / var)))
    chi = np.array(chi)
    k = int(np.argmin(chi))
    sl = slice(max(k - 4, 0), min(k + 5, GRID.size))
    c2, c1, c0 = np.polyfit(GRID[sl], chi[sl], 2)
    s_min, s_err = float(-c1 / (2 * c2)), float(1.0 / np.sqrt(c2))
    out["offset_GeV"] = {"full_simulation_minus_ours": s_min, "error": s_err, "chi2_at_minimum": float(c0 - c1 * c1 / (4 * c2)), "bins": int(FINE.size - 1),
                         "chi2_without_shift": float(chi[np.argmin(np.abs(GRID))]), "grid": GRID.tolist(), "chi2": chi.tolist()}
    print("offset (full simulation's peak minus ours): %+.1f +- %.1f MeV; chi2 %.1f at the minimum, %.1f without shift (%d bins)"
          % (1e3 * s_min, 1e3 * s_err, out["offset_GeV"]["chi2_at_minimum"], out["offset_GeV"]["chi2_without_shift"], FINE.size - 1), flush=True)
    hs = hists(ma - s_min, ca, None)

    out["cells"] = {}
    for i, c in enumerate(CELLS):
        out["cells"][str(c)] = {"fullsim_pairs_val_test": float(hf[i].sum()), "fullsim_pairs_all": float(ha[i].sum()), "ours_weight": float(ho[i].sum()),
                                "val_test_over_ours_weighted": region_ratios(hf[i], ho[i], hf[i], ho2[i]),
                                "all_over_ours_weighted": region_ratios(ha[i], ho[i], ha[i], ho2[i]),
                                "all_shifted_over_ours_weighted": region_ratios(hs[i], ho[i], hs[i], ho2[i]),
                                "all_over_ours_unweighted": region_ratios(ha[i], hu[i], ha[i], hu[i])}
        print("cell %2d shifted  " % c + "  ".join("%s %.4f+-%.4f" % (kk, v[0], v[1]) for kk, v in out["cells"][str(c)]["all_shifted_over_ours_weighted"].items()), flush=True)
    F, A, S, O, O2, U = hf.sum(0), ha.sum(0), hs.sum(0), ho.sum(0), ho2.sum(0), hu.sum(0)
    out["five_cells"] = {"val_test_over_ours_weighted": region_ratios(F, O, F, O2), "all_over_ours_weighted": region_ratios(A, O, A, O2),
                         "all_shifted_over_ours_weighted": region_ratios(S, O, S, O2), "all_over_ours_unweighted": region_ratios(A, U, A, U),
                         "ours_weighted_over_unweighted": region_ratios(O, U, O2, U)}
    for kk, v in out["five_cells"].items():
        print("five cells, %s: " % kk + "  ".join("%s %.4f+-%.4f" % (k2, vv[0], vv[1]) for k2, vv in v.items()), flush=True)
    out["per_bin_five_cells"] = {"centres": cen.tolist(), "fullsim_val_test": F.tolist(), "fullsim_all": A.tolist(), "fullsim_all_shifted": S.tolist(),
                                 "ours_weighted": O.tolist(), "ours_weighted_w2": O2.tolist(), "ours_unweighted": U.tolist()}
    out["per_bin_cells"] = {"fullsim_all_shifted": hs.tolist(), "fullsim_all": ha.tolist(), "ours_weighted": ho.tolist(), "ours_weighted_w2": ho2.tolist()}
    r, rs = out["five_cells"]["val_test_over_ours_weighted"], out["five_cells"]["all_shifted_over_ours_weighted"]
    out["PT1"] = {"R_97_101": r["97-101"], "hit": bool(r["97-101"][0] > 1.010)}
    out["PT2"] = {"R": [r[kk] for kk in ("85-89", "89-93", "93-97")], "hit": bool(all(abs(r[kk][0] - 1) < 0.003 for kk in ("85-89", "89-93", "93-97")))}
    out["PT3"] = {"R_81_85": r["81-85"], "hit": bool(abs(r["81-85"][0] - 1) < 0.006)}
    out["PT4"] = {"offset_MeV": 1e3 * s_min, "hit": bool(0.015 <= s_min <= 0.050)}
    out["PT5"] = {"R_97_101_shifted_all": rs["97-101"], "hit": bool(abs(rs["97-101"][0] - 1) < 0.006)}
    out["wall_s"] = time.time() - t0
    for kk in ("PT1", "PT2", "PT3", "PT4", "PT5"):
        print(kk, json.dumps(out[kk]))
    json.dump(out, open(os.path.join(HERE, "rn_z_truth_shape.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
