# -*- coding: utf-8 -*-
"""Second step of the probe for the weighting of the new J/psi sample (sandbox numbers, not to be quoted).

The first step (weight_probe.py) found two things that this step examines:
 (i)  with the generator's own weights kept, only about 2e4 effective pairs remain (the weights undo a bias on the
      hard process and vary by orders of magnitude inside one bin of the pair's kinematics);
 (ii) after weighting in (pair pT, |y|, cos theta) the transverse momentum of the softer muon does not agree with
      the data (the data have a step near 8 GeV).

Here: rows are taken WITHOUT the generator's weights (each row counts once) and three choices of the quantities
that carry the weights are compared:
  S1  pair pT, |y|, cos theta of the positive muon in the helicity frame (the three quantities decided 2026-11-24)
  S2  S1 plus the azimuth of the positive muon in the helicity frame, folded to |phi*|
  S3  pT of the softer muon, pT of the harder muon, |y| of the pair
and the assumption behind dropping the generator's weights is tested: inside a bin of the pair's kinematics, rows
with a large and with a small generator weight should have the same mass and the same decay.

Same proxies as the first step: generator level (no detector response), straight-line sidebands (factor 0.75).
Weights from half A of the data, comparison with half B.

Written before looking (2026-11-27):
 F1  S1 without generator weights: effective pairs between 1.5 and 2.5 million.
 F2  S1 still fails on the softer muon (a bin with over 1 % of the data off by more than 30 %): the first step's
     finding is not noise.
 F3  S2 brings the softer muon within 10 %; S3 brings pair pT and cos theta within 10 %.
 F4  rows above against rows below the median generator weight of their bin: mean generated mass in the window
     differs by less than 3 standard errors; share of rows with a photon differs by less than 3 standard errors.

usage: python -B weight_probe2.py
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import weight_probe as P1  # noqa: E402

DK = P1.DK
INF = P1.INF
MED = P1.BINNINGS["medium"]
E_PHI = np.linspace(0, np.pi, 7).tolist()
E_LO = [3.5, 4, 5, 6, 7, 7.5, 8, 8.5, 9, 9.5, 10, 11, 12, 13, 14, 16, 18, 20, 25, 30, 40, INF]
E_HI = [3.5, 6, 8, 10, 11, 12, 12.5, 13, 13.5, 14, 15, 16, 17, 18, 20, 22, 25, 30, 40, 60, INF]
SCHEMES = {"S1_pt_absy_cos": [("pt", MED["pt"]), ("absy", MED["absy"]), ("cos", MED["cos"])],
           "S2_pt_absy_cos_phi": [("pt", MED["pt"]), ("absy", MED["absy"]), ("cos", MED["cos"]), ("aphi", E_PHI)],
           "S3_mulo_muhi_absy": [("mu_lo", E_LO), ("mu_hi", E_HI), ("absy", MED["absy"])]}
CHECK = dict(P1.CHECK)
CHECK.update({"pt": [0, 8, 12, 16, 18, 20, 21, 22, 23, 24, 26, 28, 30, 33, 36, 40, 50, 60, INF], "cos": np.linspace(-1, 1, 21).tolist(),
              "aphi": np.linspace(0, np.pi, 13).tolist(), "absy": MED["absy"][:-1]})


def helicity_azimuth(v):
    """|phi*| of the positive muon about the pair's direction; x axis in the plane of the beam and the pair."""
    a, b = DK.four(v["pt1"], v["eta1"], v["phi1"]), DK.four(v["pt2"], v["eta2"], v["phi2"])
    p = a + b
    mu = np.where(v["q1"] > 0, a, b)
    n = p[1:] / np.sqrt(p[1] ** 2 + p[2] ** 2 + p[3] ** 2)
    yv = np.stack([-n[1], n[0], np.zeros_like(n[0])])              # beam (0,0,1) x n
    yv /= np.clip(np.sqrt((yv ** 2).sum(axis=0)), 1e-300, None)
    xv = np.stack([yv[1] * n[2] - yv[2] * n[1], yv[2] * n[0] - yv[0] * n[2], yv[0] * n[1] - yv[1] * n[0]])   # y x n
    kx, ky = (mu[1:] * xv).sum(axis=0), (mu[1:] * yv).sum(axis=0)
    return np.abs(np.arctan2(ky, kx))


def self_test_phi():
    rng = np.random.default_rng(73750011)
    n = 20000
    mj = 3.0969
    c, ph = rng.uniform(-1, 1, n), rng.uniform(-np.pi, np.pi, n)
    ptj, yj, phj = rng.uniform(0.5, 60, n), rng.uniform(-2, 2, n), rng.uniform(-np.pi, np.pi, n)
    mt = np.hypot(mj, ptj)
    Pj = np.stack([mt * np.cosh(yj), ptj * np.cos(phj), ptj * np.sin(phj), mt * np.sinh(yj)])
    pm = np.sqrt(Pj[1] ** 2 + Pj[2] ** 2 + Pj[3] ** 2)
    z = Pj[1:] / pm
    yv = np.stack([-z[1], z[0], np.zeros(n)])
    yv /= np.sqrt((yv ** 2).sum(axis=0))
    xv = np.cross(yv.T, z.T).T
    ps = np.sqrt(mj * mj / 4 - DK.M_MU ** 2)
    s = np.sqrt(1 - c * c)
    d = ps * (c * z + s * np.cos(ph) * xv + s * np.sin(ph) * yv)
    out = []
    for sign in (1.0, -1.0):
        k = sign * d
        kl = (k * z).sum(axis=0)
        lab = k + ((Pj[0] / mj) * kl + (pm / mj) * (mj / 2) - kl) * z
        pt = np.hypot(lab[0], lab[1])
        out.append((pt, np.arcsinh(lab[2] / pt), np.arctan2(lab[1], lab[0])))
    v = {"pt1": out[0][0], "eta1": out[0][1], "phi1": out[0][2], "q1": np.ones(n), "pt2": out[1][0], "eta2": out[1][1], "phi2": out[1][2], "q2": -np.ones(n)}
    return float(np.max(np.abs(helicity_azimuth(v) - np.abs(ph))))


def index_nd(d, scheme):
    idx, n_tot = np.zeros(d[scheme[0][0]].size, dtype=np.int64), 1
    for k, e in scheme:
        e = np.asarray(e, dtype=np.float64)
        n = len(e) - 1
        idx = idx * n + np.clip(np.searchsorted(e, d[k], side="right") - 1, 0, n - 1)
        n_tot *= n
    return idx, n_tot


def q(v, d=4):
    return float("{:.{}g}".format(float(v), d))


def load_data():
    """As P1.load_data, plus |phi*|."""
    import glob
    out = {}
    i = lambda a: int(round((a - DK.JLO) / DK.JW))
    for p in sorted(glob.glob(os.path.join(DK.PAIRS, "part-*.npz"))):
        with np.load(p) as d:
            m = np.asarray(d["m"], dtype=np.float64)
            bj = np.floor((m - DK.JLO) / DK.JW).astype(np.int64)
            w = np.where((bj >= i(2.95)) & (bj < i(3.25)), 1.0, 0.0)
            w = np.where(((bj >= i(2.70)) & (bj < i(2.90))) | ((bj >= i(3.30)) & (bj < i(3.50))), -0.75, w)
            pre = (w != 0.0) & (np.asarray(d["nMuon"]) == 2)
            v = {k: np.asarray(d[k][pre], dtype=np.float64) for k in ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}
            w = w[pre]
        dv = P1.derived(v)
        dv["aphi"] = helicity_azimuth(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        dv = {k: x[ok] for k, x in dv.items()}
        dv["w"], dv["half"] = w[ok], (np.flatnonzero(pre) % 2)[ok]
        for k, x in dv.items():
            out.setdefault(k, []).append(x)
    return {k: np.concatenate(x) for k, x in out.items()}


def load_sample():
    man = json.load(open(P1.MAN, encoding="utf-8"))
    out = {}
    for part in man["parts"]:
        with np.load(part["path"]) as z:
            v = {k: np.asarray(z[k], dtype=np.float64) for k in ("m", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "weight", "n_fsr_gamma")}
        ok = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4) & (v["m"] >= 2.95) & (v["m"] < 3.25)
        v = {k: x[ok] for k, x in v.items()}
        dv = P1.derived(v)
        dv["aphi"] = helicity_azimuth(v)
        ok = np.isin(dv["cell"], P1.ONIA)
        dv = {k: x[ok] for k, x in dv.items()}
        dv["g"], dv["m"], dv["fsr"] = v["weight"][ok], v["m"][ok], (v["n_fsr_gamma"][ok] > 0).astype(np.float64)
        for k, x in dv.items():
            out.setdefault(k, []).append(x)
    return {k: np.concatenate(x) for k, x in out.items()}


def main():
    res = {"self_test_decay_angle": DK.self_test(), "self_test_azimuth_largest_difference": self_test_phi()}
    print("self tests:", res)
    if not res["self_test_decay_angle"]["pass"] or res["self_test_azimuth_largest_difference"] > 1e-8:
        raise SystemExit("self test failed")
    D, S = load_data(), load_sample()
    A, B = D["half"] == 0, D["half"] == 1
    res["data_signal_half_A"], res["data_signal_half_B"], res["sample_rows"] = q(D["w"][A].sum(), 9), q(D["w"][B].sum(), 9), int(S["g"].size)
    res["schemes"] = {}
    for name, scheme in SCHEMES.items():
        idx_d, nb = index_nd(D, scheme)
        idx_s, _ = index_nd(S, scheme)
        tgt = np.clip(np.bincount(idx_d[A], weights=D["w"][A], minlength=nb), 0, None)
        rows = np.bincount(idx_s, minlength=nb).astype(np.float64)
        Wb = np.divide(tgt, rows, out=np.zeros(nb), where=rows > 0)
        w = Wb[idx_s]
        row = {"bins": int(nb), "bins_with_data_signal": int(np.sum(tgt > 0)),
               "share_of_data_in_bins_without_sample_rows": q(tgt[rows == 0].sum() / tgt.sum(), 3),
               "share_of_data_in_bins_with_fewer_than_25_rows": q(tgt[rows < 25].sum() / tgt.sum(), 3),
               "effective_pairs": q(w.sum() ** 2 / np.sum(w ** 2), 7), "largest_weight_over_mean": q(w.max() / w[w > 0].mean(), 4),
               "share_of_rows_with_zero_weight": q(np.mean(w == 0), 3),
               "weight_percentiles_over_mean_50_90_99_99p9": [q(x / w[w > 0].mean(), 3) for x in np.percentile(w[w > 0], [50, 90, 99, 99.9])]}
        per = {}
        for c in P1.ONIA:
            ws = w[S["cell"] == c]
            ne = ws.sum() ** 2 / max(np.sum(ws ** 2), 1e-300)
            per[str(c)] = [q(D["w"][D["cell"] == c].sum(), 7), q(ne, 6), q(ne / max(D["w"][D["cell"] == c].sum(), 1.0), 3)]
        row["per_cell_data_signal_effective_pairs_ratio"] = per
        scale = D["w"][B].sum() / w.sum()
        clo = {}
        for k, e in CHECK.items():
            d, vd = P1.hist(D[k][B], e, D["w"][B]), P1.hist(D[k][B], e, D["w"][B] ** 2)
            m, vm = scale * P1.hist(S[k], e, w), scale ** 2 * P1.hist(S[k], e, w ** 2)
            big = d > 0.01 * d.sum()
            rel = (m - d)[big] / d[big]
            use = (vd + vm) > 0
            clo[k] = {"chi2_per_bin": q(np.sum((m - d)[use] ** 2 / (vd + vm)[use]) / use.sum(), 4),
                      "largest_relative_difference_in_bins_with_over_1_percent_of_the_data": q(np.max(np.abs(rel)), 3),
                      "model_over_data_in_those_bins": [q(1 + x, 3) for x in rel]}
        row["closure"] = clo
        if name == "S1_pt_absy_cos":
            # rows above against rows below the median generator weight of their own bin
            order = np.lexsort((S["g"], idx_s))
            start = np.concatenate([[0], np.cumsum(np.bincount(idx_s, minlength=nb))[:-1]])
            rank = np.empty(order.size, dtype=np.int64)
            rank[order] = np.arange(order.size) - start[idx_s[order]]
            high = rank >= (rows[idx_s] / 2.0)
            t = {}
            for label, x in (("mean_generated_mass_in_the_window_MeV", 1000.0 * S["m"]), ("share_of_rows_with_a_photon", S["fsr"]),
                             ("mean_pt_of_the_softer_muon", S["mu_lo"]), ("mean_abs_azimuth", S["aphi"]), ("mean_pair_pt", S["pt"])):
                vals = []
                for sel in (high, ~high):
                    ww = w[sel]
                    mean = np.sum(ww * x[sel]) / ww.sum()
                    err = np.sqrt(np.sum(ww ** 2 * (x[sel] - mean) ** 2)) / ww.sum()
                    vals.append((mean, err))
                diff, e = vals[0][0] - vals[1][0], np.hypot(vals[0][1], vals[1][1])
                t[label] = {"high": q(vals[0][0], 8), "low": q(vals[1][0], 8), "difference": q(diff, 3), "error": q(e, 3), "in_errors": q(diff / e, 3)}
            t["ratio_of_median_generator_weights_high_over_low"] = q(np.median(S["g"][high]) / np.median(S["g"][~high]), 3)
            row["rows_above_against_below_the_median_generator_weight_of_their_bin"] = t
        res["schemes"][name] = row
        print("\n== scheme", name, "==")
        print(json.dumps({k: v for k, v in row.items() if k not in ("closure", "per_cell_data_signal_effective_pairs_ratio", "rows_above_against_below_the_median_generator_weight_of_their_bin")}, ensure_ascii=False))
        print(" per cell (data signal, effective pairs, ratio):", "; ".join("%s: %.0f, %.0f, %.2f" % (c, x[0], x[1], x[2]) for c, x in per.items()))
        for k, x in clo.items():
            print("  closure %-10s chi2/bin %-8s largest rel. diff %-7s model/data %s" % (k, x["chi2_per_bin"], x["largest_relative_difference_in_bins_with_over_1_percent_of_the_data"], x["model_over_data_in_those_bins"]))
        if "rows_above_against_below_the_median_generator_weight_of_their_bin" in row:
            print("  high against low generator weight:", json.dumps(row["rows_above_against_below_the_median_generator_weight_of_their_bin"], ensure_ascii=False))
    with open(os.path.join(HERE, "weight_probe2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
