# -*- coding: utf-8 -*-
"""Probe (sandbox numbers, not to be quoted): how much does the pT spectrum given to the J/psi gun change the mass
of the muon pair, once every sample has been weighted to the same distribution of the pair AFTER radiation?

Samples: three gun samples with dN/dpT ~ pT^-n, n = 1.5, 4.7, 6.7 (pT from 18 GeV; 4.7 is the index read from the
data signal above 26 GeV, 6.7 that of the full PYTHIA sample with its physical weights, 1.5 is near the index of
the full sample's rows), and the rows of the full sample (generator weights dropped, as decided on 2026-11-27).
Selection as in compare_gun.py, plus pair pT after radiation >= 22 GeV (radiation only lowers pT, so nothing
below the gun's 18 GeV can reach it).  Each sample is weighted bin by bin to the data signal (sideband-subtracted
with the straight line) in two ways: (pair pT, |y|, cos theta) and (softer muon pT, harder muon pT, |y|).

Written before looking (2026-11-27):
 M1  the mean mass in the window rises with n: n = 6.7 minus n = 1.5 between +0.2 and +0.6 MeV.
 M2  n = 6.7 minus n = 4.7 between +0.05 and +0.25 MeV.
 M3  the rows of the full sample are within 0.1 MeV of n = 1.5.
 M4  the two ways of weighting give the same differences within 0.03 MeV.

usage: python -B spectrum_effect.py <folder with the gun's csv files>
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import compare_gun as C  # noqa: E402

P1, P2 = C.P1, C.P2
PT_MIN = 22.0
SCHEMES = {"pair_pt_absy_cos": P2.SCHEMES["S1_pt_absy_cos"], "muon_pts_absy": P2.SCHEMES["S3_mulo_muhi_absy"]}


def q(v, d=5):
    return float("{:.{}g}".format(float(v), d))


def gun(folder, tag):
    files = sorted(glob.glob(os.path.join(folder, tag + "_*.csv")))
    out = {}
    for p in files:
        arr = np.loadtxt(p, delimiter=",", skiprows=1, usecols=range(1, 16), ndmin=2)
        v = {k: arr[:, i] for i, k in enumerate(C.COLS) if k not in ("pt", "y", "weight")}
        d = C.select(v)
        keep = d["pt"] >= PT_MIN
        for k, x in d.items():
            out.setdefault(k, []).append(x[keep])
    return {k: np.concatenate(x) for k, x in out.items()}, len(files)


def readings(d, w):
    win = (d["mass"] >= 2.95) & (d["mass"] < 3.25)
    r = {}
    for label, x, sel in (("mean_mass_in_the_window_MeV", 1000 * d["mass"], win), ("share_below_the_window", (d["mass"] < 2.95) * 1.0, np.ones(win.size, bool)),
                          ("share_with_a_photon", d["fsr"], np.ones(win.size, bool))):
        r[label] = C.moment(x[sel], w[sel])
    mean = r["mean_mass_in_the_window_MeV"][0]
    ww, xx = w[win], 1000 * d["mass"][win]
    var = np.sum(ww * (xx - mean) ** 2) / ww.sum()
    evar = np.sqrt(np.sum(ww ** 2 * ((xx - mean) ** 2 - var) ** 2)) / ww.sum()
    r["variance_of_mass_in_the_window_MeV2"] = (var, evar)
    return r


def main():
    folder = sys.argv[1]
    D = P2.load_data()
    D = {k: x[D["pt"] >= PT_MIN] for k, x in D.items()}
    samples = {}
    for tag in ("n1p5", "n4p7", "n6p7"):
        samples["gun_" + tag], nf = gun(folder, tag)
        print("loaded", tag, nf, "files,", samples["gun_" + tag]["mass"].size, "rows selected")
    F = C.load_full()
    samples["full_sample_rows"] = {k: x[F["pt"] >= PT_MIN] for k, x in F.items()}
    res = {"pair_pt_after_radiation_at_least": PT_MIN, "data_signal": q(D["w"].sum(), 8), "schemes": {}}
    for sname, scheme in SCHEMES.items():
        idx_d, nb = P2.index_nd(D, scheme)
        tgt = np.clip(np.bincount(idx_d, weights=D["w"], minlength=nb), 0, None)
        out, ref = {}, None
        for name, d in samples.items():
            idx, _ = P2.index_nd(d, scheme)
            rows = np.bincount(idx, minlength=nb).astype(np.float64)
            w = np.divide(tgt, rows, out=np.zeros(nb), where=rows > 0)[idx]
            r = readings(d, w)
            out[name] = {"rows": int(d["mass"].size), "effective_rows": q(w.sum() ** 2 / np.sum(w ** 2), 7),
                         "share_of_data_in_bins_without_rows": q(tgt[rows == 0].sum() / tgt.sum(), 3),
                         "readings": {k: [q(v[0], 9), q(v[1], 3)] for k, v in r.items()}, "_r": r}
        ref = out["gun_n4p7"]["_r"]
        for name in out:
            r = out[name].pop("_r")
            out[name]["minus_n4p7"] = {k: [q(r[k][0] - ref[k][0], 3), q(np.hypot(r[k][1], ref[k][1]), 3)] for k in r} if name != "gun_n4p7" else None
        res["schemes"][sname] = out
        print("\n== weighted to the data in", sname, "==")
        for name, x in out.items():
            print("  %-17s rows %8d eff %9.0f  mean mass %.4f +- %.4f  variance %.3f  tail %.5f  photon %.5f" % (
                name, x["rows"], x["effective_rows"], x["readings"]["mean_mass_in_the_window_MeV"][0], x["readings"]["mean_mass_in_the_window_MeV"][1],
                x["readings"]["variance_of_mass_in_the_window_MeV2"][0], x["readings"]["share_below_the_window"][0], x["readings"]["share_with_a_photon"][0]))
            if x["minus_n4p7"]:
                print("      minus n = 4.7:", json.dumps(x["minus_n4p7"]))
    with open(os.path.join(HERE, "spectrum_effect.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
