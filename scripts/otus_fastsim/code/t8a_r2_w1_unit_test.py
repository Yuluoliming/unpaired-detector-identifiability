
# -*- coding: utf-8 -*-
"""T8a-r2 W1: record the pre-registered 20-seed Pearson vs Poisson unit-test criterion."""
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))
from otus_fastsim.anchors import fit as af  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T8a-r2"
OUT.mkdir(parents=True, exist_ok=True)


def toy(amp, bkg, seed, mu=91.19, sigma=1.2, decay=100.0):
    lo, hi, width = af.WINDOWS["z"]
    x = af.bin_centers(lo, hi, width)
    x0 = float(np.mean(x))
    v = af.VoigtFixedWidth(0.5 * af.NATURAL_WIDTH["z"])
    model = amp * v(x, mu, sigma) + af.ExponentialBackground(x0)(x, bkg, decay)
    return np.random.default_rng(seed).poisson(model).astype(np.float64)


KW = dict(background="exponential", sigma0=1.0)
rows = []
for seed in range(20261109, 20261129):
    counts = toy(322.0, 4.6, seed)
    p = af.fit_poisson_data(counts, "z", **KW)
    q = af.fit_weighted_sim(counts, counts, "z", **KW)
    err = [float(np.hypot(p.errors[i], q.errors[i])) for i in (1, 2)]
    rows.append({
        "seed": seed, "n_counts": int(counts.sum()),
        "poisson_converged": bool(p.converged), "pearson_converged": bool(q.converged),
        "dmu_over_sigma": abs(p.params[1] - q.params[1]) / err[0],
        "dsigma_over_sigma": abs(p.params[2] - q.params[2]) / err[1],
        "poisson_sigma": float(p.params[2]), "pearson_sigma": float(q.params[2]),
        "poisson_chi2_ndf": float(p.chi2_ndf), "pearson_chi2_ndf": float(q.chi2_ndf),
    })

dmu = np.array([r["dmu_over_sigma"] for r in rows])
dsg = np.array([r["dsigma_over_sigma"] for r in rows])
criterion_met = bool(np.mean(dmu) < 0.1 and np.mean(dsg) < 0.1)
payload = {
    "task": "T8a-r2 W1",
    "step": "W1_unit_test_20_seeds",
    "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
    "criterion": {"pre_registered": "mean over 20 seeds of |dmu| and |dsigma| (each in units of the combined fit error) < 0.1 sigma",
                  "seeds": [20261109, 20261128], "toy": "Z window Voigt(gamma=Gamma_Z/2) + exponential background, amp=322, bkg=4.6, ~1e5 counts",
                  "sigma0": 1.0},
    "rows": rows,
    "summary": {
        "n_seeds": len(rows),
        "mean_dmu_over_sigma": float(np.mean(dmu)),
        "mean_dsigma_over_sigma": float(np.mean(dsg)),
        "median_dmu_over_sigma": float(np.median(dmu)),
        "median_dsigma_over_sigma": float(np.median(dsg)),
        "max_dmu_over_sigma": float(np.max(dmu)),
        "max_dsigma_over_sigma": float(np.max(dsg)),
        "max_dmu_seed": int(rows[int(np.argmax(dmu))]["seed"]),
        "max_dsigma_seed": int(rows[int(np.argmax(dsg))]["seed"]),
        "all_fits_converged": all(r["poisson_converged"] and r["pearson_converged"] for r in rows),
    },
    "verdict": {
        "criterion_met": criterion_met,
        "blocked": not criterion_met,
        "reason": ("mean |dsigma| = %.4f sigma exceeds the pre-registered 0.1 sigma threshold (mean |dmu| = %.4f); "
                   "median |dsigma| = %.4f and the largest single seed is %.4f (seed %d)"
                   % (np.mean(dsg), np.mean(dmu), np.median(dsg), np.max(dsg), rows[int(np.argmax(dsg))]["seed"])),
        "note": "per T8a-r2 section 3, a failed W1 unit test stops W4-W6; neither the criterion nor the seed set was changed",
        "repo_commit": "67fa904",
        "test_candidate_path": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r2_w1_test_candidate.py",
    },
}
(OUT / "W1_unit_test.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
print(json.dumps(payload["summary"], indent=1))
print(payload["verdict"]["reason"])
