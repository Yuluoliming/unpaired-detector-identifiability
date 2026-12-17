# -*- coding: utf-8 -*-
"""Probe by the author (Ziqing, 2026-11-27: "do the measurement first; you do it now").  Not a formal run and
not checked by a second session: its numbers cannot be quoted.

Two measurements on the 2012 data that the choice of a background treatment waits for.  Neither looks at the
shape of a peak: of the J/psi window only the number of pairs is read (FND5p read it before), of the Z window
only numbers of pairs.

J  Counts in four sideband segments of the J/psi, per cell: A [2.70, 2.80), B [2.80, 2.90), C [3.30, 3.40),
   D [3.40, 3.50); window W [2.95, 3.25).  Selection of FND5p and of the frozen section 2: both muons
   pT > 3.5, |eta| < 2.4, opposite charge, exactly two muons in the event, the twelve onia cells.
   Read-outs: the ratio R of the background density right over left; whether four segments are compatible
   with a straight line (2 degrees of freedom); the background in the window under a straight line, an
   exponential and a parabola.  The signal that leaks into the segments is subtracted with a leak fraction
   from the kernel (old J/psi pool) and, as a cross-check, with the radiative tail of the new generator sample.
   The same-sign pairs have no peak: for them the window itself is compared with what the sidebands predict
   (a closure test of the interpolation, on the combinatorial part of the background only).
Z  Same-sign and opposite-sign pairs in the Z window [81, 101) and in two bands on each side, the six Z cells,
   exactly two muons.

Modes: ka | leak | data | report
"""
import glob
import json
import os
import sys

import numpy as np
from scipy.optimize import least_squares

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"))
from otus_fastsim.anchors import cells as grid  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
SEED = 73970000
OS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_v1")
SS = os.path.join(ROOT, r"D:\otus_program_data\dimuon_anchor\datasets", "dimuon_pairs_ss_v1")
S3 = os.path.join(ROOT, "_audit", "FND5p", "S3_jpsi.json")
MANIFEST = os.path.join(ROOT, "studies", "JPG1M-r", "S3_manifest.json")
ONIA = (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18)
ZCELLS = (4, 8, 9, 13, 14, 19)
JLO, JW = 2.60, 0.0005                        # the mass binning of FND5p (integer bins of 0.5 MeV from 2.60)
SEGS = (("A", 2.70, 2.80), ("B", 2.80, 2.90), ("W", 2.95, 3.25), ("C", 3.30, 3.40), ("D", 3.40, 3.50))
SIDE = ("A", "B", "C", "D")
M0 = 3.10
ZSEGS = (("L2", 61.0, 71.0), ("L1", 71.0, 81.0), ("W", 81.0, 101.0), ("R1", 101.0, 111.0), ("R2", 111.0, 121.0))
KAPPA_PER_PERCENT = 0.22                      # sandbox of 2026-11-27: errors of kappa per percent of background in the window

EXPECT = """Written before the data were read (2026-11-27).
P1  Known answer: window minus 0.75 x (left + right) per cell equals FND5p's signal exactly.
P2  R (background density right over left, opposite sign, leak subtracted) lies between 0.7 and 1.1 in at
    least ten of the twelve cells.
P3  With all twelve cells together the four segments reject a straight line (chi2 above 20 for 2 degrees of
    freedom): the counts are large enough to see any curvature.  In the cells with fewer than 20,000 signal
    pairs the straight line is not rejected (chi2 below 9.2, the 99 percent point).
P4  Straight line against exponential: the background in the window differs by less than 2 percent in at
    least ten of the twelve cells.
P5  Same-sign pairs: the window count is within 3 percent of what the straight line through the same-sign
    sidebands predicts, cells together.
P6  Z window, exactly two muons: same-sign over opposite-sign between 0.0005 and 0.005.
"""


def ibin(m):
    return int(round((m - JLO) / JW))


# ----------------------------------------------------------------------------- the three shapes
def seg_integrals(lo, hi):
    a, b = lo - M0, hi - M0
    return np.array([b - a, 0.5 * (b * b - a * a), (b ** 3 - a ** 3) / 3.0])


def exp_integral(k, lo, hi):
    a, b = lo - M0, hi - M0
    if abs(k) < 1e-9:
        return (b - a) - 0.5 * k * (b * b - a * a)
    return (np.exp(-k * a) - np.exp(-k * b)) / k


X = np.array([seg_integrals(lo, hi) for name, lo, hi in SEGS if name != "W"])
XW = seg_integrals(2.95, 3.25)


def fit_poly(y, v, order):
    """Weighted least squares of the four segment counts with a polynomial density of the given order in
    (m - 3.10): chi2, the background in the window and its error."""
    A = X[:, :order + 1]
    W = np.diag(1.0 / v)
    cov = np.linalg.inv(A.T @ W @ A)
    th = cov @ A.T @ W @ y
    r = y - A @ th
    c = XW[:order + 1]
    return {"chi2": float(r @ W @ r), "nb": float(c @ th), "nb_err": float(np.sqrt(c @ cov @ c)), "theta": th}


def fit_exp(y, v, start):
    lohi = [(lo, hi) for name, lo, hi in SEGS if name != "W"]

    def res(p):
        return (y - p[0] * np.array([exp_integral(p[1], lo, hi) for lo, hi in lohi])) / np.sqrt(v)

    s = least_squares(res, start, x_scale=[abs(start[0]) + 1.0, 1.0])
    return {"chi2": float(np.sum(s.fun ** 2)), "nb": float(s.x[0] * exp_integral(s.x[1], 2.95, 3.25)), "rate": float(s.x[1])}


def analyse(n, lam):
    """n: counts {A, B, W, C, D}; lam: leak fractions {A, B, C, D} (signal in the segment over signal in the
    window).  The signal S = W - background is found together with each shape (four passes)."""
    raw = np.array([n[k] for k in SIDE], dtype=np.float64)
    lm = np.array([lam[k] for k in SIDE], dtype=np.float64)
    v = np.maximum(raw, 1.0)
    out = {"counts": {k: float(n[k]) for k in n}}
    for name in ("line", "exp", "quad"):
        nb = 0.75 * raw.sum()
        for _ in range(4):
            y = raw - lm * (n["W"] - nb)
            if name == "exp":
                l0 = fit_poly(y, v, 1)
                f = fit_exp(y, v, [l0["theta"][0], -l0["theta"][1] / l0["theta"][0]])
            else:
                f = fit_poly(y, v, 1 if name == "line" else 2)
            nb = f["nb"]
        out[name] = {k: x for k, x in f.items() if k != "theta"}
        out[name]["signal"] = float(n["W"] - nb)
        out[name]["b_over_s"] = float(nb / (n["W"] - nb))
    y = raw - lm * (n["W"] - out["line"]["nb"])
    left, right = y[0] + y[1], y[2] + y[3]
    out["R"] = float(right / left)
    out["R_err"] = float(out["R"] * np.sqrt(v[2:].sum() / right ** 2 + v[:2].sum() / left ** 2))
    out["leak_share_of_left"] = float((lm[0] + lm[1]) * out["line"]["signal"] / (raw[0] + raw[1]))
    for name in ("exp", "quad"):
        out[name]["percent_from_line"] = float(100.0 * (out[name]["nb"] / out["line"]["nb"] - 1.0))
        out[name]["kappa_shift_in_errors"] = float(-KAPPA_PER_PERCENT * out[name]["percent_from_line"])
    out["quad"]["difference_from_line_in_its_errors"] = float((out["quad"]["nb"] - out["line"]["nb"]) / out["quad"]["nb_err"])
    return out


# ----------------------------------------------------------------------------- known answers
def run_ka():
    with open(os.path.join(HERE, "expected_before_looking.txt"), "w", encoding="utf-8", newline="\n") as fh:
        fh.write(EXPECT)
    out = {}
    lam = {"A": 0.004, "B": 0.009, "C": 0.0006, "D": 0.0002}
    S = 50000.0
    for tag, dens in (("line", lambda m: 900.0 - 300.0 * (m - M0)), ("exp", lambda m: 900.0 * np.exp(-1.2 * (m - M0))),
                      ("quad", lambda m: 900.0 - 300.0 * (m - M0) + 2000.0 * (m - M0) ** 2)):
        gx, gw = np.polynomial.legendre.leggauss(30)
        integ = lambda lo, hi: 0.5 * (hi - lo) * float(np.sum(gw * dens(0.5 * (hi - lo) * gx + 0.5 * (hi + lo))))
        nb = integ(2.95, 3.25)
        n = {name: integ(lo, hi) + (lam[name] * S if name != "W" else S) for name, lo, hi in SEGS}
        a = analyse(n, lam)
        out["KA1_" + tag + "_background_relative"] = abs(a[tag]["nb"] / nb - 1.0)
        out["KA1_" + tag + "_chi2"] = a[tag]["chi2"]
        if tag == "exp":
            out["KA1_exp_line_overestimates_percent"] = -a["exp"]["percent_from_line"]
            r = np.exp(-1.2 * 0.6)
            out["KA1_exp_overestimate_as_formula"] = abs(-a["exp"]["percent_from_line"] / 100.0 - ((1 + r) / 2 / np.sqrt(r) - 1))
            out["KA1_R"] = abs(a["R"] - r)
    # KA1_exp_overestimate_as_formula is reported and not judged.  As first written it had the limit 2e-3 and
    # did not pass (0.0042): the formula (1 + r) / (2 sqrt(r)) - 1 is for the line through two points, the
    # fit here is a weighted line through four segments, and the two differ by 0.4 points at this slope.  The
    # limit was a guess of the author for a relation that is not exact; it was not a known answer.
    lim = {k: 1e-6 for k in out if k not in ("KA1_exp_line_overestimates_percent", "KA1_exp_overestimate_as_formula")}
    lim["KA1_R"] = 2e-3                                # R is read with the straight line's signal
    out["pass"] = {k: bool(out[k] <= v) for k, v in lim.items()}
    out["all_pass"] = bool(all(out["pass"].values()))
    with open(os.path.join(HERE, "ka.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    for k, x in out.items():
        print(k, x)


# ----------------------------------------------------------------------------- leak of the signal into the segments
def run_leak():
    out = {}
    # (1) kernel, old J/psi pool: reconstructed mass of kernel-drawn pairs per cell
    sys.path.insert(0, os.path.join(ROOT, "task_book", "G3_payload"))
    sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-22_g3_fit_sandbox"))
    os.environ.setdefault("G3FIT3_GPU_RNG", "torch")
    import torch
    import g3fit as G
    import g3fit3 as G3
    import g3fit3_gpu as GG
    import run_sandbox3 as R
    f = GG.setup()
    pool = R.pools("J")["J"]
    P = GG.pool_to_device(pool)
    nb, n_phi = int(f.n_bins("J", "split")), int(f.N_PHI)
    assert tuple(f.RES["J"]["cells"]) == ONIA
    sample = GG.make_model("J", P, G3.draw_pairs(pool, 4000000, np.random.default_rng([SEED, 1, 5])), [SEED, 1], n_rep=1)
    cnt = torch.zeros((len(SEGS), nb), dtype=torch.float64, device=GG.dev())
    with torch.no_grad():
        for ch in sample["chunks"]:
            b, m, p1, p2 = GG.chunk_entries("J", ch, G.par4(None))
            for k, (name, lo, hi) in enumerate(SEGS):
                sel = (b >= 0) & (m >= lo) & (m < hi)
                cnt[k].index_add_(0, torch.where(sel, b, torch.zeros_like(b)), sel.to(torch.float64))
    c = cnt.cpu().numpy().reshape(len(SEGS), len(ONIA), n_phi).sum(axis=2)
    GG.free(sample)
    w = c[2]
    out["kernel"] = {str(cell): {name: float(c[k, i] / w[i]) for k, (name, lo, hi) in enumerate(SEGS) if name != "W"}
                     for i, cell in enumerate(ONIA)}
    out["kernel"]["merged12"] = {name: float(c[k].sum() / w.sum()) for k, (name, lo, hi) in enumerate(SEGS) if name != "W"}
    out["kernel_window_entries"] = {str(cell): float(w[i]) for i, cell in enumerate(ONIA)}
    # (2) radiative tail alone, new generator sample (8 TeV, the data's kinematic region): generator mass
    with open(MANIFEST, "r", encoding="utf-8") as fh:
        parts = [p["path"] for p in json.load(fh)["parts"]]
    acc = np.zeros((len(SEGS), len(ONIA)))
    for p in parts:
        with np.load(p) as z:
            cell = np.asarray(grid.assign(z["pt1"], z["eta1"], z["pt2"], z["eta2"])["cell"], dtype=np.int64)
            m, wt = z["m"], z["weight"]
        for i, cl in enumerate(ONIA):
            s = cell == cl
            for k, (name, lo, hi) in enumerate(SEGS):
                acc[k, i] += wt[s & (m >= lo) & (m < hi)].sum()
    out["radiative_tail_new_sample"] = {str(cell): {name: float(acc[k, i] / acc[2, i]) for k, (name, lo, hi) in enumerate(SEGS) if name != "W"}
                                        for i, cell in enumerate(ONIA)}
    out["radiative_tail_new_sample"]["merged12"] = {name: float(acc[k].sum() / acc[2].sum()) for k, (name, lo, hi) in enumerate(SEGS) if name != "W"}
    with open(os.path.join(HERE, "leak.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)
    for src in ("kernel", "radiative_tail_new_sample"):
        print(src, "merged12", {k: round(x, 5) for k, x in out[src]["merged12"].items()})


# ----------------------------------------------------------------------------- the data
def read_dataset(folder):
    """Counts per cell: J/psi segments (and 10 MeV bins outside the window) and Z bands; exactly two muons."""
    edges = [(name, ibin(lo), ibin(hi)) for name, lo, hi in SEGS]
    j = {c: {name: 0 for name, _, _ in SEGS} for c in ONIA}
    fine = np.zeros((len(ONIA), 100), dtype=np.int64)
    z = {c: {name: 0 for name, _, _ in ZSEGS} for c in ZCELLS}
    zq = {name: {"++": 0, "--": 0, "+-": 0} for name, _, _ in ZSEGS}
    n_pairs = 0
    for p in sorted(glob.glob(os.path.join(folder, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            pre = (np.asarray(d["nMuon"]) == 2) & (((m >= JLO) & (m < 3.60)) | ((m >= 61.0) & (m < 121.0)))
            v = {k: np.asarray(d[k][pre]) for k in ("pt1", "eta1", "pt2", "eta2", "q1", "q2")}
            n_pairs += int(m.size)
            m = m[pre]
        cell = np.asarray(grid.assign(v["pt1"].astype(np.float64), v["eta1"].astype(np.float64),
                                      v["pt2"].astype(np.float64), v["eta2"].astype(np.float64))["cell"], dtype=np.int64)
        low = m < 4.0
        bj = np.floor((m[low] - JLO) / JW).astype(np.int64)
        cj = cell[low]
        for i, c in enumerate(ONIA):
            b = bj[cj == c]
            for name, lo, hi in edges:
                j[c][name] += int(((b >= lo) & (b < hi)).sum())
            out_w = b[(b < ibin(2.95)) | (b >= ibin(3.25))]
            fine[i] += np.bincount(out_w // 20, minlength=100)[:100]
        hi_m, ch, qs = m[~low], cell[~low], v["q1"][~low].astype(np.int64) + v["q2"][~low].astype(np.int64)
        inz = np.isin(ch, ZCELLS)
        for name, lo, hi in ZSEGS:
            s = (hi_m >= lo) & (hi_m < hi)
            for c in ZCELLS:
                z[c][name] += int((s & (ch == c)).sum())
            zq[name]["++"] += int((s & inz & (qs == 2)).sum())
            zq[name]["--"] += int((s & inz & (qs == -2)).sum())
            zq[name]["+-"] += int((s & inz & (qs == 0)).sum())
        print(os.path.basename(folder), os.path.basename(p), flush=True)
    return {"pairs_read": n_pairs, "jpsi": {str(c): j[c] for c in ONIA}, "jpsi_10MeV_outside_window": fine.tolist(),
            "z": {str(c): z[c] for c in ZCELLS}, "z_charges": zq}


def run_data():
    out = {"opposite_sign": read_dataset(OS), "same_sign": read_dataset(SS)}
    with open(os.path.join(HERE, "counts.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, indent=1)


# ----------------------------------------------------------------------------- report
def run_report():
    load = lambda n: json.load(open(os.path.join(HERE, n), "r", encoding="utf-8"))
    cnt, leak = load("counts.json"), load("leak.json")
    with open(S3, "r", encoding="utf-8") as fh:
        fnd = json.load(fh)["central"]
    rep = {"jpsi": {}, "jpsi_same_sign": {}, "z": {}}
    os_j, ss_j = cnt["opposite_sign"]["jpsi"], cnt["same_sign"]["jpsi"]
    merged = lambda d: {name: sum(d[str(c)][name] for c in ONIA) for name, _, _ in SEGS}
    zero = {k: 0.0 for k in SIDE}
    worst = 0.0
    print("J/psi, opposite sign.  R = background density right over left; chi2 of the four segments; background in the window")
    print("cell   signal   B/S    R             chi2 line/exp (2 dof)  quad (1)   exp vs line   quad vs line (in its errors)   leak share of left   R with tail-only leak")
    for key in [str(c) for c in ONIA] + ["merged12"]:
        n = merged(os_j) if key == "merged12" else os_j[key]
        a = analyse(n, leak["kernel"][key])
        a2 = analyse(n, leak["radiative_tail_new_sample"][key])
        a["with_tail_only_leak"] = {"R": a2["R"], "line_nb": a2["line"]["nb"], "chi2_line": a2["line"]["chi2"]}
        a["no_leak_subtraction"] = {"R": analyse(n, zero)["R"]}
        simple = n["W"] - 0.75 * (n["A"] + n["B"] + n["C"] + n["D"])
        a["fnd5p_signal"] = float(fnd[key]["N2"]["sig"])
        a["signal_as_fnd5p_defines_it"] = float(simple)
        worst = max(worst, abs(simple - a["fnd5p_signal"]))
        rep["jpsi"][key] = a
        print("{:>8} {:>8.0f} {:.3f}  {:.3f} ± {:.3f}   {:>7.1f} {:>7.1f}       {:>6.1f}     {:+.2f}%       {:+.2f}% ({:+.1f})          {:.3f}        {:.3f}".format(
            key, a["line"]["signal"], a["line"]["b_over_s"], a["R"], a["R_err"], a["line"]["chi2"], a["exp"]["chi2"], a["quad"]["chi2"],
            a["exp"]["percent_from_line"], a["quad"]["percent_from_line"], a["quad"]["difference_from_line_in_its_errors"],
            a["leak_share_of_left"], a2["R"]))
    rep["known_answer_fnd5p_signal_largest_difference"] = worst
    print("known answer: largest difference from FND5p's signal per cell:", worst)
    print("\nJ/psi region, same sign (no peak): the window against what the sidebands predict")
    print("cell      A       B       W       C       D     R      line: predicted, observed/predicted (pull)    exp     quad")
    for key in [str(c) for c in ONIA] + ["merged12"]:
        n = merged(ss_j) if key == "merged12" else ss_j[key]
        a = analyse(n, zero)
        r = {"counts": a["counts"], "R": a["R"], "chi2_line": a["line"]["chi2"]}
        for name in ("line", "exp", "quad"):
            pred = a[name]["nb"]
            err = np.sqrt(n["W"] + (a[name].get("nb_err", a["line"]["nb_err"])) ** 2)
            r[name] = {"predicted": pred, "observed_over_predicted": float(n["W"] / pred), "pull": float((n["W"] - pred) / err)}
        rep["jpsi_same_sign"][key] = r
        print("{:>8} {:>7} {:>7} {:>7} {:>7} {:>7}  {:.3f}   {:>9.0f}  {:.4f} ({:+.1f})    {:.4f} ({:+.1f})   {:.4f} ({:+.1f})".format(
            key, n["A"], n["B"], n["W"], n["C"], n["D"], a["R"], r["line"]["predicted"], r["line"]["observed_over_predicted"], r["line"]["pull"],
            r["exp"]["observed_over_predicted"], r["exp"]["pull"], r["quad"]["observed_over_predicted"], r["quad"]["pull"]))
    print("\nZ, exactly two muons: same sign over opposite sign")
    for key in [str(c) for c in ZCELLS] + ["all6"]:
        g = lambda d, name: sum(d[str(c)][name] for c in ZCELLS) if key == "all6" else d[key][name]
        row = {}
        for name, _, _ in ZSEGS:
            o, s = g(cnt["opposite_sign"]["z"], name), g(cnt["same_sign"]["z"], name)
            row[name] = {"opposite": o, "same": s, "ratio": float(s / o) if o else None}
        rep["z"][key] = row
        print("{:>5}  ".format(key) + "   ".join("{} {}/{} = {:.5f}".format(name, row[name]["same"], row[name]["opposite"], row[name]["ratio"] or 0.0)
                                                  for name, _, _ in ZSEGS))
    rep["z_charges_same_sign"] = cnt["same_sign"]["z_charges"]
    print("same-sign charges per band:", {k: (v["++"], v["--"]) for k, v in cnt["same_sign"]["z_charges"].items()})
    with open(os.path.join(HERE, "report.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(rep, fh, indent=1)


if __name__ == "__main__":
    {"ka": run_ka, "leak": run_leak, "data": run_data, "report": run_report}[sys.argv[1]]()
