# -*- coding: utf-8 -*-
"""Probe (2026-11-21): how large a difference between the efficiencies of positive and negative muons has to be
before it moves the charge statistic by as much as a curvature offset d = 1e-3.

A probe: its numbers are for orientation only and are not to be quoted (see docs, refactor plan, rule 6).

The charge statistic of a class of Z pairs is Q = mean(u), u = 1/pT(mu+) - 1/pT(mu-).
A curvature offset d moves it by 2 d / 45 GeV when both muons are in the same group.
If eps+ / eps- = 1 + delta(pT, eta), a pair gets the weight 1 + [delta(mu+) - delta(mu-)] / 2 to first order, and
Q moves by Cov(u, [delta(mu+) - delta(mu-)] / 2).  The read-out is that shift written in units of d.

Run: "<PY>" -B sizing.py
"""
import glob
import json
import math
import os
import sys

import numpy as np

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
PAIRS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
MASS = (70.0, 110.0)          # GeV, the Z range used for the pair counts
PEAK = (81.0, 101.0)          # GeV, the peak window of the mass read-out
BARREL = 1.2                  # |eta| below this is group 0 (barrel), above it group 1 (endcap)
PT_REF = 45.0                 # GeV, the reference pT in the definition of d
D_LINE = 1.0e-3               # the size of a systematic error on d that starts to matter (FSH2, 4.3)


def load():
    """Z pairs of the data with exactly two muons: pT and eta of the positive and of the negative muon."""
    cols = {k: [] for k in ("pt1", "eta1", "q1", "pt2", "eta2", "m")}
    for p in sorted(glob.glob(os.path.join(PAIRS, "part-*.npz"))):
        with np.load(p) as z:
            sel = (z["m"] > MASS[0]) & (z["m"] < MASS[1]) & (z["nMuon"] == 2)
            for k in cols:
                cols[k].append(z[k][sel])
    c = {k: np.concatenate(v).astype(np.float64) for k, v in cols.items()}
    first = c["q1"] > 0
    return {"m": c["m"],
            "pt_pos": np.where(first, c["pt1"], c["pt2"]), "eta_pos": np.where(first, c["eta1"], c["eta2"]),
            "pt_neg": np.where(first, c["pt2"], c["pt1"]), "eta_neg": np.where(first, c["eta2"], c["eta1"])}


def mills(z):
    """phi(z) / Phi(z) for a standard normal: the logarithmic derivative of a Gaussian turn-on curve.
    Below z = -6 the asymptote -z is used (Phi underflows)."""
    z = np.asarray(z, dtype=np.float64)
    zc = np.maximum(z, -6.0)
    cdf = 0.5 * (1.0 + np.vectorize(math.erf)(zc / math.sqrt(2.0)))
    return np.where(z < -6.0, -z, np.exp(-0.5 * zc * zc) / math.sqrt(2.0 * math.pi) / cdf)


def threshold(t_lead, t_trail, res):
    """The form that follows from a threshold on a measured curvature.

    A trigger or selection stage measures the curvature q / pT + b, where b is a curvature offset of that stage,
    and accepts |measured curvature| < 1 / T.  With a Gaussian resolution sigma = res / T on the curvature the
    efficiency of charge q is Phi((1/T - 1/pT - q b) / sigma), so to first order in b
        eps+ / eps- - 1 = -(2 b / sigma) * mills(z),      z = (1 - T / pT) / res.
    The form is written as mills(z) / mills(0): its size is the difference of the efficiencies at pT = T.
    The muon with the higher pT of the pair is given the threshold t_lead, the other one t_trail
    (t_trail = None: no threshold on that muon)."""
    def form(pt, eta, lead):
        out = np.zeros_like(pt)
        for t, who in ((t_lead, lead), (t_trail, ~lead)):
            if t is not None:
                out = np.where(who, mills((1.0 - t / pt) / res) / mills(0.0), out)
        return out
    return form


def forward(form):
    """The same form, acting only on muons with |eta| > 2.1."""
    return lambda pt, eta, lead: np.where(np.abs(eta) > 2.1, form(pt, eta, lead), 0.0)


def shapes():
    """Candidate forms of delta(pT, eta) = eps+ / eps- - 1, each a function (pt, eta, lead) written with size 1.
    The read-out is linear in delta: a form of size A gives A times the printed number.

    Two forms can be derived.  (1) A threshold on a measured curvature: see threshold().  (2) Geometry: the
    place where a muon crosses the chambers is shifted by its bending, which is q k / pT, so a charge
    difference that survives the average over phi starts with a term proportional to 1 / pT.
    The thresholds and resolutions below are recollections of the 2012 double-muon trigger, not checked."""
    bend = lambda pt, eta, lead: PT_REF / pt - 1.0
    hardware = threshold(10.0, None, 0.25)
    return {
        "linear in pT, all eta (worst case, not derived)": lambda pt, eta, lead: (pt - PT_REF) / PT_REF,
        "bending 1/pT, all eta": bend,
        "bending 1/pT, |eta| > 2.1": forward(bend),
        "threshold 10 GeV on the leading muon, resolution 25% (hardware stage)": hardware,
        "the same, |eta| > 2.1": forward(hardware),
        "threshold 17 / 8 GeV, resolution 10% (muon chambers only)": threshold(17.0, 8.0, 0.10),
        "threshold 17 / 8 GeV, resolution 2% (with the tracker)": threshold(17.0, 8.0, 0.02),
    }


def pt_summary(d):
    """Where the muons of the sample sit relative to the thresholds."""
    lo, hi = np.minimum(d["pt_pos"], d["pt_neg"]), np.maximum(d["pt_pos"], d["pt_neg"])
    return {"min_pt": float(lo.min()), "quantiles_of_the_lower_pt_1_10_50": np.percentile(lo, (1, 10, 50)).tolist(),
            "quantiles_of_the_higher_pt_1_10_50": np.percentile(hi, (1, 10, 50)).tolist(),
            "fraction_lower_pt_below_10_17_25": [float((lo < x).mean()) for x in (10.0, 17.0, 25.0)],
            "fraction_higher_pt_below_17_25": [float((hi < x).mean()) for x in (17.0, 25.0)]}


def read_out(d, form):
    """Shift of the charge statistic caused by one form of delta, in units of d, for the classes where both
    muons are in the barrel (BB) and both in the endcap (EE)."""
    u = 1.0 / d["pt_pos"] - 1.0 / d["pt_neg"]
    lead = d["pt_pos"] > d["pt_neg"]
    g = 0.5 * (form(d["pt_pos"], d["eta_pos"], lead) - form(d["pt_neg"], d["eta_neg"], ~lead))
    pos_b, neg_b = np.abs(d["eta_pos"]) < BARREL, np.abs(d["eta_neg"]) < BARREL
    out = {}
    for name, sel in (("BB", pos_b & neg_b), ("EE", ~pos_b & ~neg_b)):
        uu, gg, n = u[sel], g[sel], int(np.count_nonzero(sel))
        prod = (uu - uu.mean()) * (gg - gg.mean())
        to_d = PT_REF / 2.0
        shift = prod.mean() * to_d
        out[name] = {"n_pairs": n, "shift_in_d_per_unit_size": shift,
                     "its_error": prod.std() / np.sqrt(n) * to_d,
                     "size_that_reaches_the_line": D_LINE / abs(shift) if shift else None,
                     "stat_error_of_q_in_d": uu.std() / np.sqrt(n) * to_d,
                     "mass_by_order": mass_by_order(d, g, sel)}
    return out


def mass_by_order(d, g, sel):
    """A second read-out of d that uses the mass only: R = mean(m | pT+ > pT-) - mean(m | pT+ < pT-) in the peak
    window.  A curvature offset moves the mass of a pair by m d (pT+ - pT-) / 90, so R moves by
    d [mean(m |dpT| / 90 | first kind) + mean(m |dpT| / 90 | second kind)].  The value of R itself is NOT
    computed here: only its sensitivity, its statistical error and its shift under the form of delta, in units
    of d.  Pairs that cross the edge of the window are ignored (the true sensitivity is somewhat different)."""
    w = sel & (d["m"] > PEAK[0]) & (d["m"] < PEAK[1])
    m, dpt, gg = d["m"][w], (d["pt_pos"] - d["pt_neg"])[w], g[w]
    up, down = dpt > 0, dpt < 0
    sens = (m[up] * dpt[up]).mean() / 90.0 - (m[down] * dpt[down]).mean() / 90.0
    err = np.sqrt(m[up].var() / up.sum() + m[down].var() / down.sum())
    cov = [((m[k] - m[k].mean()) * (gg[k] - gg[k].mean())).mean() for k in (up, down)]
    return {"n_pairs_in_window": int(w.sum()), "mean_abs_dpt": float(np.abs(dpt).mean()),
            "stat_error_in_d": err / sens, "shift_in_d_per_unit_size": (cov[0] - cov[1]) / sens}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    data = load()
    print(json.dumps(pt_summary(data), indent=1))
    # The sample has muons below the trigger thresholds (it is the union of several triggers), where the
    # first-order threshold form is not valid.  The read-out is repeated with a cut on both muons.
    for cut in (0.0, 20.0, 25.0):
        keep = np.minimum(data["pt_pos"], data["pt_neg"]) > cut
        part = {k: v[keep] for k, v in data.items()}
        print("\nboth muons above %g GeV" % cut)
        print("form | class | pairs | stat error of Q in d | shift of Q in d per unit size | size that reaches "
              "d = 1e-3 | shift of the mass read-out")
        for name, form in shapes().items():
            for cls, r in read_out(part, form).items():
                size = r["size_that_reaches_the_line"]
                print("%s | %s | %d | %.2e | %+.3e +- %.1e | %s | %+.3e" % (
                    name, cls, r["n_pairs"], r["stat_error_of_q_in_d"], r["shift_in_d_per_unit_size"],
                    r["its_error"], "%.3g" % size if size else "-", r["mass_by_order"]["shift_in_d_per_unit_size"]))
