# -*- coding: utf-8 -*-
"""Probe (numbers not to be quoted): do the trigger steps seen in the J/psi data change with the run number?

Input: CMS open data records 12365 and 12366 (Run2012B and Run2012C DoubleMuParked, reduced NanoAOD), which hold
the same events as record 12341 (the source of dimuon_pairs_v1) plus run, luminosityBlock and event.
Why: on 2026-11-28 the data showed a harder-muon efficiency of about 0.86 between 13.5 and 17 GeV relative to
above 17 GeV, and pairs below the steps at 8 and 13 GeV that no product of per-muon efficiencies describes.
A trigger path that is prescaled or switched off in part of the year would make these shares depend on the run;
an efficiency that belongs to the detector or to an always-on path would not.

Pairs: events with exactly two muons of opposite charge, both pT > 3.5 GeV and |eta| < 2.4, in the twelve cells;
signal = window [2.95, 3.25) minus 0.75 x sidebands [2.70, 2.90) and [3.30, 3.50), as everywhere in these probes.

Known answer for the reader: the total signal should reproduce the 1,935,573 of dimuon_pairs_v1.
Written before looking (2026-11-28, 00:45):
 T0  total signal within 0.5% of 1,935,573.
 T1  R1 = signal(softer >= 8.5, harder 13.5-17) / signal(softer >= 8.5, harder >= 17.5) is NOT constant over the
     run bins: chi2/ndf above 5.  My probability for this: 0.6 (it rests on a recollection that the path with a
     13 GeV leg was prescaled for part of 2012, which the documentation search has not yet confirmed).
 T2  R2 = signal(softer < 7.5 or harder < 12.5) / signal(softer >= 8.5, harder >= 17.5) is not constant:
     chi2/ndf above 5.  Probability 0.7.
 T3  R3 = signal(softer >= 17.5) / signal(softer 8.5-17, harder >= 17.5) is constant: chi2/ndf below 3.
     Probability 0.7 (it should be combinatorics of one path, not a second path).

usage: python -B run_dependence.py <Run2012B file> <Run2012C file>
"""
import json
import os
import sys

import numpy as np
import awkward as ak
import uproot

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(HERE)), "probes", "2026-11-27_jpsi_weighting"))
import weight_probe2 as P2  # noqa: E402

P1 = P2.P1
MMU = 0.1056583745
NBIN = 16


def read(path):
    out = {k: [] for k in ("run", "m", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
    n_events = 0
    with uproot.open(path) as f:
        tree = f["Events"]
        for a in tree.iterate(["run", "nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge"], step_size="300 MB"):
            n_events += len(a)
            a = a[a["nMuon"] == 2]
            pt, eta, phi, ch = (ak.to_numpy(a[k]) for k in ("Muon_pt", "Muon_eta", "Muon_phi", "Muon_charge"))
            pt, eta, phi = pt.astype(np.float64), eta.astype(np.float64), phi.astype(np.float64)
            run = ak.to_numpy(a["run"])
            p = pt * np.cosh(eta)
            e = np.sqrt(p * p + MMU * MMU)
            px, py, pz = pt * np.cos(phi), pt * np.sin(phi), pt * np.sinh(eta)
            m2 = e.sum(1) ** 2 - px.sum(1) ** 2 - py.sum(1) ** 2 - pz.sum(1) ** 2
            m = np.sqrt(np.clip(m2, 0, None))
            ok = (ch[:, 0] * ch[:, 1] < 0) & (m >= 2.70) & (m < 3.50) & (pt.min(1) > 3.5) & (np.abs(eta).max(1) < 2.4)
            out["run"].append(run[ok])
            out["m"].append(m[ok])
            for i in (0, 1):
                out["pt%d" % (i + 1)].append(pt[ok, i])
                out["eta%d" % (i + 1)].append(eta[ok, i])
                out["phi%d" % (i + 1)].append(phi[ok, i])
                out["q%d" % (i + 1)].append(ch[ok, i].astype(np.float64))
    return {k: np.concatenate(v) for k, v in out.items()}, n_events


def main():
    parts, n_ev = [], []
    for p in sys.argv[1:3]:
        d, n = read(p)
        parts.append(d)
        n_ev.append(n)
        print("read %s: %d events, %d pairs kept" % (os.path.basename(p), n, d["m"].size))
    v = {k: np.concatenate([d[k] for d in parts]) for k in parts[0]}
    m = v["m"]
    w = np.where((m >= 2.95) & (m < 3.25), 1.0, np.where(((m >= 2.70) & (m < 2.90)) | ((m >= 3.30) & (m < 3.50)), -0.75, 0.0))
    d = P1.derived(v)
    ok = np.isin(d["cell"], P1.ONIA) & (w != 0)
    run, w, lo, hi = v["run"][ok], w[ok], d["mu_lo"][ok], d["mu_hi"][ok]
    tot = w.sum()
    res = {"events_read": n_ev, "signal": float(tot), "signal_of_dimuon_pairs_v1": 1935573.0, "ratio": float(tot / 1935573.0),
           "run_range": [int(run.min()), int(run.max())]}
    print("signal %.0f ; ratio to dimuon_pairs_v1 %.4f ; runs %d to %d" % (tot, tot / 1935573.0, run.min(), run.max()))
    ref = (lo >= 8.5) & (hi >= 17.5)
    sels = {"R1_harder_13p5_to_17_over_reference": ((lo >= 8.5) & (hi >= 13.5) & (hi < 17.0), ref),
            "R2_below_the_steps_over_reference": ((lo < 7.5) | (hi < 12.5), ref),
            "R3_softer_above_17p5_over_softer_8p5_to_17": ((lo >= 17.5), (lo >= 8.5) & (lo < 17.0) & (hi >= 17.5)),
            "R2a_softer_below_7p5_harder_above_13p5_over_reference": ((lo < 7.5) & (hi >= 13.5), ref),
            "R2b_both_below_over_reference": ((lo < 7.5) & (hi < 12.5), ref)}
    order = np.argsort(run, kind="stable")
    cum = np.cumsum(np.where(ref, w, 0.0)[order])
    cuts = np.searchsorted(cum, cum[-1] * np.arange(1, NBIN) / NBIN)
    edges_run = [int(run.min())] + [int(run[order][c]) for c in cuts] + [int(run.max()) + 1]
    edges_run = sorted(set(edges_run))
    ib = np.searchsorted(np.array(edges_run), run, side="right") - 1
    nb = len(edges_run) - 1
    print("run bins (lower edges): " + " ".join(str(x) for x in edges_run[:-1]))
    res["run_bin_edges"] = edges_run
    for name, (num, den) in sels.items():
        a = np.bincount(ib[num], weights=w[num], minlength=nb)
        va = np.bincount(ib[num], weights=w[num] ** 2, minlength=nb)
        b = np.bincount(ib[den], weights=w[den], minlength=nb)
        vb = np.bincount(ib[den], weights=w[den] ** 2, minlength=nb)
        r = a / b
        er = r * np.sqrt(va / a ** 2 + vb / b ** 2)
        mean = w[num].sum() / w[den].sum()
        chi2 = float(np.sum(((r - mean) / er) ** 2))
        print("\n%s: overall %.4f ; chi2 %.1f / %d = %.2f" % (name, mean, chi2, nb - 1, chi2 / (nb - 1)))
        print("   ratio / overall: " + " ".join("%.3f" % x for x in r / mean))
        print("   error          : " + " ".join("%.3f" % x for x in er / mean))
        res[name] = {"overall": float(mean), "chi2": chi2, "ndf": nb - 1, "ratio_over_overall": [float("%.4g" % x) for x in r / mean],
                     "relative_error": [float("%.2g" % x) for x in er / mean]}
    with open(os.path.join(HERE, "run_dependence.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
