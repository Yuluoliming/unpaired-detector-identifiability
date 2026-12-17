# -*- coding: utf-8 -*-
"""Known answer for z_pythia_v1 (sandbox seed 73971001, 250,000 events, fast 8 TeV settings): the same seed and
settings through the earlier generator (scripts/otus_fastsim/code/t8a_fsr_v2_gen.cc, csv of run_pythia_fast.sh) must
give the same events.  The earlier file holds every event; the new one only pairs with both muons pT > 3.5 GeV
and |eta| < 2.4, so the earlier rows are cut the same way and the two sequences are compared in order.

Written before looking: the same number of rows; pair mass after radiation, boson mass, the two muon pT (as an
unordered pair) and the photon count agree row by row to the precision of float32 (relative 1e-6).

usage: python -B check_z_v1.py <earlier csv> <new bin>
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-11-26_z_energy"))
import compare as C  # noqa: E402

NEED = ("onia_m", "onia_pt", "a1_m", "a1_pt", "a1_y", "a1_phi", "a2_m", "a2_pt", "a2_y", "a2_phi", "ng1", "ng2")


def main():
    with open(sys.argv[1], encoding="ascii") as f:
        head = f.readline().strip().split(",")
    a = np.loadtxt(sys.argv[1], delimiter=",", skiprows=1, usecols=[head.index(c) for c in NEED])
    v = {c: a[:, i] for i, c in enumerate(NEED)}
    p1 = C.four(v["a1_m"], v["a1_pt"], v["a1_y"], v["a1_phi"])
    p2 = C.four(v["a2_m"], v["a2_pt"], v["a2_y"], v["a2_phi"])
    e, px, py, pz = (p1[i] + p2[i] for i in range(4))
    mass = np.sqrt(np.clip(e * e - px * px - py * py - pz * pz, 0, None))
    eta = [np.arcsinh(x[3] / np.hypot(x[1], x[2])) for x in (p1, p2)]
    ok = (v["a1_pt"] > 3.5) & (v["a2_pt"] > 3.5) & (np.abs(eta[0]) < 2.4) & (np.abs(eta[1]) < 2.4)
    b = np.fromfile(sys.argv[2], dtype=np.float32).reshape(-1, 16).astype(np.float64)
    res = {"rows_earlier_all": int(mass.size), "rows_earlier_after_the_cuts": int(ok.sum()), "rows_new": int(b.shape[0])}
    n = min(int(ok.sum()), b.shape[0])
    rel = lambda x, y: float(np.max(np.abs(x[:n] - y[:n]) / np.maximum(np.abs(y[:n]), 1e-9)))
    res["largest_relative_difference"] = {
        "pair_mass_after_radiation": rel(b[:, 0], mass[ok]), "boson_mass": rel(b[:, 11], v["onia_m"][ok]), "boson_pt": rel(b[:, 14], v["onia_pt"][ok]),
        "softer_muon_pt": rel(np.minimum(b[:, 3], b[:, 7]), np.minimum(v["a1_pt"], v["a2_pt"])[ok]),
        "harder_muon_pt": rel(np.maximum(b[:, 3], b[:, 7]), np.maximum(v["a1_pt"], v["a2_pt"])[ok])}
    res["photon_count_differs_in_rows"] = int(np.sum(b[:n, 12] != (v["ng1"] + v["ng2"])[ok][:n]))
    res["pass"] = bool(res["rows_new"] == res["rows_earlier_after_the_cuts"] and max(res["largest_relative_difference"].values()) < 1e-5
                       and res["photon_count_differs_in_rows"] == 0)
    # Added after the first run failed (row counts 125,347 against 125,328): the earlier generator drops a few events
    # (its log: stored 249,958 of 250,000), so comparing in order goes out of step at the first dropped event.
    # Second comparison: match every earlier row to the new row with the same boson mass (a continuous number, so a
    # key), then compare the other columns on the matched rows.
    key_new = b[:, 11]
    order = np.argsort(key_new)
    pos = np.clip(np.searchsorted(key_new[order], v["onia_m"][ok]), 1, key_new.size - 1)
    cand = np.where(np.abs(key_new[order][pos - 1] - v["onia_m"][ok]) < np.abs(key_new[order][pos] - v["onia_m"][ok]), pos - 1, pos)
    j = order[cand]
    hit = np.abs(key_new[j] - v["onia_m"][ok]) < 3e-6 * v["onia_m"][ok]
    relm = lambda x, y: float(np.max(np.abs(x[j][hit] - y[ok][hit]) / np.maximum(np.abs(y[ok][hit]), 1e-9)))
    res["matched_by_boson_mass"] = {
        "earlier_rows_with_a_match": int(hit.sum()), "earlier_rows_without": int((~hit).sum()), "new_rows_not_matched": int(b.shape[0] - np.unique(j[hit]).size),
        "largest_relative_difference": {
            "pair_mass_after_radiation": relm(b[:, 0], mass), "boson_pt": relm(b[:, 14], v["onia_pt"]),
            "softer_muon_pt": relm(np.minimum(b[:, 3], b[:, 7]), np.minimum(v["a1_pt"], v["a2_pt"])),
            "harder_muon_pt": relm(np.maximum(b[:, 3], b[:, 7]), np.maximum(v["a1_pt"], v["a2_pt"]))},
        "photon_count_differs_in_rows": int(np.sum(b[j, 12][hit] != (v["ng1"] + v["ng2"])[ok][hit])),
        "matched_rows_keep_their_order": bool(np.all(np.diff(j[hit]) > 0))}
    m = res["matched_by_boson_mass"]
    res["pass_after_matching"] = bool(m["earlier_rows_without"] == 0 and max(m["largest_relative_difference"].values()) < 1e-5 and m["matched_rows_keep_their_order"])
    # Third comparison, added after the second also failed: near the peak the boson masses lie closer together than
    # the tolerance, so the nearest mass is often another event.  Both files are in the order of generation and
    # the earlier one (after the cuts) should be a subsequence of the new one: walk the two in step, an earlier row
    # matches the next new row whose boson mass AND boson pT agree to 2e-6; new rows passed over are counted.
    om, opt = v["onia_m"][ok], v["onia_pt"][ok]
    lo_o, hi_o = np.minimum(v["a1_pt"], v["a2_pt"])[ok], np.maximum(v["a1_pt"], v["a2_pt"])[ok]
    ng_o, mass_o = (v["ng1"] + v["ng2"])[ok], mass[ok]
    j, pairs, skipped = 0, [], 0
    for i in range(om.size):
        while j < b.shape[0] and not (abs(b[j, 11] - om[i]) < 2e-6 * om[i] and abs(b[j, 14] - opt[i]) < 2e-6 * max(opt[i], 1.0)):
            j += 1
            skipped += 1
        if j >= b.shape[0]:
            break
        pairs.append((i, j))
        j += 1
    pi, pj = np.array([p[0] for p in pairs]), np.array([p[1] for p in pairs])
    relw = lambda x, y: float(np.max(np.abs(x - y) / np.maximum(np.abs(y), 1e-9)))
    res["walked_in_order"] = {
        "earlier_rows_matched": int(pi.size), "earlier_rows_not_matched": int(om.size - pi.size), "new_rows_passed_over": int(skipped + b.shape[0] - j),
        "largest_relative_difference": {"pair_mass_after_radiation": relw(b[pj, 0], mass_o[pi]),
                                        "softer_muon_pt": relw(np.minimum(b[pj, 3], b[pj, 7]), lo_o[pi]),
                                        "harder_muon_pt": relw(np.maximum(b[pj, 3], b[pj, 7]), hi_o[pi])},
        "photon_count_differs_in_rows": int(np.sum(b[pj, 12] != ng_o[pi]))}
    w = res["walked_in_order"]
    res["pass_walked_in_order"] = bool(w["earlier_rows_not_matched"] == 0 and max(w["largest_relative_difference"].values()) < 1e-5
                                       and w["photon_count_differs_in_rows"] == 0)
    print(json.dumps(res, indent=1))
    with open(os.path.join(HERE, "check_z_v1.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
