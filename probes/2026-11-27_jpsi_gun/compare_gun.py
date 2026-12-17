# -*- coding: utf-8 -*-
"""Probe (sandbox numbers, not to be quoted): does a J/psi "gun" (no production process, only the decay with photon
radiation) give the same muon pairs as the full PYTHIA sample of JPG1 at the same kinematics of the pair?

The full sample (studies/JPG1M-r, 26 parts) is the known answer.  Both samples are selected in the same way (both
muons pT > 3.5, |eta| < 2.4, the twelve cells, generated dimuon mass in [2.60, 3.55)); rows count once (no generator
weights).  The gun rows are weighted so that their distribution in (pair pT, |y|, cos theta) equals that of the full
sample, bin by bin; then quantities that the weights do not fix are compared.

Written before looking (2026-11-27):
 K1  share of rows with a photon: equal within 1 % of its value.
 K2  mean generated mass in the window [2.95, 3.25): equal within 0.15 MeV (a difference of the order of 0.1 MeV
     is expected from the different pT spectra inside the bins, as seen between the halves of the full sample).
 K3  pT of the softer and of the harder muon, azimuth in the helicity frame, opening in azimuth, occupancy of the
     cells: within 1 % in every bin holding over 1 % of the rows.
 K4  mass of the J/psi before the decay: same mean and same width within errors.

usage: python -B compare_gun.py <folder with the gun's csv files>
"""
import glob
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"))
import weight_probe as P1  # noqa: E402
import weight_probe2 as P2  # noqa: E402

COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "weight")
SCHEME = P2.SCHEMES["S1_pt_absy_cos"]
CHECK = {k: P2.CHECK[k] for k in ("mu_lo", "mu_hi", "aphi", "dphi", "cell", "pbar", "abs_eta_hi")}
CHECK["mass"] = np.arange(2.60, 3.5501, 0.05).tolist()
CHECK["e_gamma_log10"] = np.arange(-4.0, 1.51, 0.5).tolist()


def q(v, d=5):
    return float("{:.{}g}".format(float(v), d))


def select(v):
    ok = (v["pt1"] > 3.5) & (v["pt2"] > 3.5) & (np.abs(v["eta1"]) < 2.4) & (np.abs(v["eta2"]) < 2.4) & (v["m"] >= 2.60) & (v["m"] < 3.55)
    v = {k: x[ok] for k, x in v.items()}
    d = P1.derived(v)
    d["aphi"] = P2.helicity_azimuth(v)
    ok = np.isin(d["cell"], P1.ONIA)
    d = {k: x[ok] for k, x in d.items()}
    d["mass"], d["m_onium"] = v["m"][ok], v["m_onium"][ok]
    d["fsr"], d["e_gamma"] = (v["n_fsr_gamma"][ok] > 0).astype(np.float64), v["e_fsr_gamma_sum"][ok]
    d["e_gamma_log10"] = np.log10(np.clip(d["e_gamma"], 1e-30, None))
    return d


def load_full():
    man = json.load(open(P1.MAN, encoding="utf-8"))
    out = {}
    for part in man["parts"]:
        with np.load(part["path"]) as z:
            v = {k: np.asarray(z[k], dtype=np.float64) for k in COLS if k not in ("pt", "y", "weight")}
        for k, x in select(v).items():
            out.setdefault(k, []).append(x)
    return {k: np.concatenate(x) for k, x in out.items()}


def load_gun(folder):
    cache = os.path.join(HERE, "gun_trial_rows.npz")
    files = sorted(glob.glob(os.path.join(folder, "gun_7376*.csv")))
    if not os.path.exists(cache):
        arr = np.concatenate([np.loadtxt(p, delimiter=",", skiprows=1, usecols=range(1, 16), ndmin=2) for p in files])
        np.savez(cache, **{k: arr[:, i] for i, k in enumerate(COLS)})
    with np.load(cache) as z:
        v = {k: np.asarray(z[k], dtype=np.float64) for k in COLS if k not in ("pt", "y", "weight")}
        n_all = int(v["m"].size)
    return select(v), n_all, len(files)


def moment(x, w):
    mean = np.sum(w * x) / w.sum()
    return mean, np.sqrt(np.sum(w ** 2 * (x - mean) ** 2)) / w.sum()


def main():
    F = load_full()
    G, n_gun_rows, n_files = load_gun(sys.argv[1])
    idx_f, nb = P2.index_nd(F, SCHEME)
    idx_g, _ = P2.index_nd(G, SCHEME)
    tgt = np.bincount(idx_f, minlength=nb).astype(np.float64)
    rows = np.bincount(idx_g, minlength=nb).astype(np.float64)
    w = np.divide(tgt, rows, out=np.zeros(nb), where=rows > 0)[idx_g]
    one = np.ones(F["mass"].size)
    res = {"gun_files": n_files, "gun_rows_stored": n_gun_rows, "gun_rows_selected": int(G["mass"].size), "full_rows_selected": int(F["mass"].size),
           "share_of_full_rows_in_bins_without_gun_rows": q(tgt[rows == 0].sum() / tgt.sum(), 3),
           "gun_effective_rows_after_weighting": q(w.sum() ** 2 / np.sum(w ** 2), 7), "largest_weight_over_mean": q(w.max() / w[w > 0].mean(), 4)}
    print(json.dumps(res, ensure_ascii=False))
    res["readings"] = {}
    ranges = {"all": (0, 1e9), "pair_pt_below_20": (0, 20), "pair_pt_20_to_40": (20, 40), "pair_pt_above_40": (40, 1e9)}
    for rname, (lo, hi) in ranges.items():
        sf, sg = (F["pt"] >= lo) & (F["pt"] < hi), (G["pt"] >= lo) & (G["pt"] < hi)
        win_f, win_g = sf & (F["mass"] >= 2.95) & (F["mass"] < 3.25), sg & (G["mass"] >= 2.95) & (G["mass"] < 3.25)
        row = {}
        items = [("share_of_rows_with_a_photon", F["fsr"], G["fsr"], sf, sg),
                 ("share_of_rows_below_the_window_m_lt_2p95", (F["mass"] < 2.95) * 1.0, (G["mass"] < 2.95) * 1.0, sf, sg),
                 ("mean_mass_in_the_window_MeV", 1000 * F["mass"], 1000 * G["mass"], win_f, win_g),
                 ("mean_J_psi_mass_before_decay_MeV", 1000 * F["m_onium"], 1000 * G["m_onium"], sf, sg),
                 ("mean_photon_energy_rows_with_a_photon_GeV", F["e_gamma"], G["e_gamma"], sf & (F["fsr"] > 0), sg & (G["fsr"] > 0))]
        for label, xf, xg, a, b in items:
            mf, ef = moment(xf[a], one[a])
            mg, eg = moment(xg[b], w[b])
            row[label] = {"full": q(mf, 9), "gun": q(mg, 9), "gun_minus_full": q(mg - mf, 3), "error": q(np.hypot(ef, eg), 3), "in_errors": q((mg - mf) / np.hypot(ef, eg), 3)}
        for label, xf, xg, a, b in (("sd_of_mass_in_the_window_MeV", 1000 * F["mass"], 1000 * G["mass"], win_f, win_g),
                                    ("sd_of_J_psi_mass_before_decay_keV", 1e6 * F["m_onium"], 1e6 * G["m_onium"], sf, sg)):
            mf = np.mean(xf[a]); mg = np.sum(w[b] * xg[b]) / w[b].sum()
            vf, vg = np.mean((xf[a] - mf) ** 2), np.sum(w[b] * (xg[b] - mg) ** 2) / w[b].sum()
            row[label] = {"full": q(np.sqrt(vf), 6), "gun": q(np.sqrt(vg), 6), "ratio": q(np.sqrt(vg / vf), 5)}
        res["readings"][rname] = row
        print("\n==", rname, "==")
        for k, x in row.items():
            print("  %-48s %s" % (k, json.dumps(x)))
    res["closure"] = {}
    scale = F["mass"].size / w.sum()
    for k, e in CHECK.items():
        selF = np.ones(F["mass"].size, bool) if k != "e_gamma_log10" else F["fsr"] > 0
        selG = np.ones(G["mass"].size, bool) if k != "e_gamma_log10" else G["fsr"] > 0
        d = P1.hist(F[k][selF], e, None)
        m, vm = scale * P1.hist(G[k][selG], e, w[selG]), scale ** 2 * P1.hist(G[k][selG], e, w[selG] ** 2)
        big = d > 0.01 * d.sum()
        use = (d + vm) > 0
        res["closure"][k] = {"chi2_per_bin": q(np.sum((m - d)[use] ** 2 / (d + vm)[use]) / use.sum(), 4), "bins": int(use.sum()),
                             "largest_relative_difference_in_bins_with_over_1_percent": q(np.max(np.abs((m - d)[big] / d[big])), 3),
                             "gun_over_full_in_those_bins": [q(x, 4) for x in (m[big] / d[big])]}
        print("closure %-14s %s" % (k, json.dumps(res["closure"][k])))
    with open(os.path.join(HERE, "compare_gun.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
