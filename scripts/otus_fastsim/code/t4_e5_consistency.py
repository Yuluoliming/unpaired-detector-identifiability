"""T4 / E5: consistency check of work/priors/ups1s_v1.npz against the old dimuon_zprior Upsilon(1S) prior.

Compares, for the pair and for the single muons: pT, |y| (pair) / |eta| (muon), and the
dimuon mass. Reports quantiles and two-sample KS statistics (scipy.stats.ks_2samp).

Verdict rule (chosen here, not from the task book): "consistent" only if every KS
statistic <= KS_THRESHOLD; otherwise "not consistent". The task book forbids tuning the
new sample to match, so the verdict is reported, not acted on.

Usage: py -3.10 code/t4_e5_consistency.py
"""
import json, os, sys
import numpy as np
from scipy.stats import ks_2samp

NEW = os.path.join("work", "priors", "ups1s_v1.npz")
OLD = os.path.join(r"D:\otus_program_data\dimuon_anchor\zpriors", "dimuon_zprior.npz")
OUT = os.path.join("verify", "T4", "E5_ups1s_consistency.json")
KS_THRESHOLD = 0.05
Q_PAIR = [10, 25, 50, 75, 90, 95]
Q_MU = [10, 50, 90, 99]


def load(path, prefix):
    z = np.load(path)
    return {c: np.asarray(z[f"{prefix}{c}"], dtype=np.float64).ravel() for c in
            ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2")}


def pq(v, qs):
    return [float(x) for x in np.percentile(v, qs)]


def compare(name, a, b, qs):
    ks = ks_2samp(a, b)
    return {
        "quantity": name,
        "n_new": int(a.size), "n_old": int(b.size),
        "new_quantiles": pq(a, qs), "old_quantiles": pq(b, qs),
        "quantiles_pct": list(qs),
        "mean_new": float(np.mean(a)), "mean_old": float(np.mean(b)),
        "median_new": float(np.median(a)), "median_old": float(np.median(b)),
        "ks_statistic": float(ks.statistic), "ks_pvalue": float(ks.pvalue),
    }


def main():
    new = load(NEW, "ups1s__")
    old = load(OLD, "ups1s__")
    n_new, n_old = new["m"].size, old["m"].size

    mu_pt = np.concatenate([new["pt1"], new["pt2"]])
    mu_eta = np.concatenate([new["eta1"], new["eta2"]])
    mu_pt_old = np.concatenate([old["pt1"], old["pt2"]])
    mu_eta_old = np.concatenate([old["eta1"], old["eta2"]])

    rows = [
        compare("pair pT [GeV]", new["pt"], old["pt"], Q_PAIR),
        compare("pair |y|", np.abs(new["y"]), np.abs(old["y"]), Q_PAIR),
        compare("single muon pT [GeV]", mu_pt, mu_pt_old, Q_MU),
        compare("single muon |eta|", np.abs(mu_eta), np.abs(mu_eta_old), Q_MU),
        compare("dimuon mass [GeV]", new["m"], old["m"], Q_MU),
    ]
    worst = max(r["ks_statistic"] for r in rows)
    verdict = "consistent" if worst <= KS_THRESHOLD else "not consistent"

    frac_below_9300 = float(np.mean(new["m"] < 9.3))
    frac_below_9300_old = float(np.mean(old["m"] < 9.3))

    out = {
        "task": "T4 E5 Upsilon(1S) prior vs dimuon_zprior ups1s consistency",
        "new_prior": {"path": NEW, "n": n_new,
                      "generator": "Pythia 8.318 Onia:all(3S1), seeds 20261106..20261123",
                      "qed_fsr": "Pythia defaults (on)"},
        "old_prior": {"path": OLD, "n": n_old,
                      "generator": "Pythia 8.318 Onia:all(3S1), no explicit seed (default 19780503)",
                      "qed_fsr": "Pythia defaults (on)"},
        "ks_threshold": KS_THRESHOLD,
        "rows": rows,
        "worst_ks": worst,
        "verdict": verdict,
        "mass_below_9300_GeV": {"new_fraction": frac_below_9300, "old_fraction": frac_below_9300_old},
        "notes": [
            "Same generator (Pythia 8.318) and same onia settings; the difference is the random seed, the sample size and (for the old file) the 2M-event production that also contains the other 3S1 states.",
            "The task book requires reporting the comparison without tuning the new settings to match.",
        ],
    }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    for r in rows:
        print(f"{r['quantity']:<22s} KS={r['ks_statistic']:.4f} p={r['ks_pvalue']:.3g}  "
              f"new_med={r['median_new']:.4f} old_med={r['median_old']:.4f}")
    print()
    print(f"worst KS = {worst:.4f}  (threshold {KS_THRESHOLD}) -> verdict: {verdict}")
    print(f"mass < 9.3 GeV : new {100*frac_below_9300:.3f}%   old {100*frac_below_9300_old:.3f}%")
    print(f"written: {OUT}")


if __name__ == "__main__":
    main()
