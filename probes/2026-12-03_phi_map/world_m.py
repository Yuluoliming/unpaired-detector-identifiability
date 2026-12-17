# -*- coding: utf-8 -*-
"""World M: a closed world whose answer is a realistic map.  (probe, sandbox; no data)

Pseudo-data = the model WITH the kernel's simulated map; model = the same kernel WITHOUT the map.  The truth of
"data minus model" is then known exactly: the charge-odd part O is the simulation's map cmap (48 x 96 bins, rms 2e-3
inside |eta| 1.2 and 8e-3 beyond, mostly second harmonic beyond), the charge-even part E is zero.  Same pool, same
draws, so the pseudo-rows carry no sampling noise of their own.  This is the known answer any method that claims to
learn the detector's map from unpaired dimuons must pass; here it is put to the general per-muon map of
map_analyse.py (8 x 12 bins, linear response), as the reference a network will be compared with.

Rows, offsets, response and errors are map_analyse.py's (3,985 Z rows; the errors are the real data's, so "with
noise" means: at the data's sample size).

Written before the run (2026-12-03; probability):
  W1 (0.6)  without noise the map leaves less than 5 percent of the rows' chi2 (linear response, 8 x 12 bins against a
            48 x 96 truth).
  W2 (0.7)  the recovered O has, in every eta bin, first-harmonic cos and sin amplitudes within max(10 percent of the
            truth's amplitude, 2e-4) of the truth's, and a second-harmonic amplitude within max(15 percent, 3e-4).
  W3 (0.7)  the recovered charge-even part is small: rms of E (phi-mean removed) below 10 percent of O's.
  W4 (0.8)  with noise at the data's size (20 draws) chi2 / dof is between 0.9 and 1.3 and the harmonics' pulls
            against the noise-free solution have a standard deviation between 0.8 and 1.2.
usage: python -B world_m.py -> world_m.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import map_analyse as M  # noqa: E402

NE, NP, NB = M.NE, M.NP, M.NB


def truth_harmonics():
    cmap = np.load(os.path.join(ROOT, r"D:\otus_program_data\otus_fastsim\artifacts", "b0s_contwidth_v1.npz"))["cmap"].astype(float)
    m = cmap.reshape(NE, 6, NP, 8).mean(axis=(1, 3))
    h = lambda n, f: (2.0 / NP) * (m * f(n * M.PHI_C)[None, :]).sum(axis=1)
    return {"c1": h(1, np.cos), "s1": h(1, np.sin), "a2": np.hypot(h(2, np.cos), h(2, np.sin)), "binned": m}


def main():
    R = M.Rows()
    y = R.cols["lam"]
    f = R.fit(R.Amap, y=y)
    left = f["chi2"] / f["chi2_null"]
    x, cov = f["x"], f["cov"]
    h1, h2 = M.harmonic(x, cov, 1), M.harmonic(x, cov, 2)
    T = truth_harmonics()
    rec = {"c1": np.array([h[0][0] for h in h1]), "s1": np.array([h[0][1] for h in h1]), "a2": np.array([np.hypot(*h[0]) for h in h2])}
    amp1 = np.hypot(T["c1"], T["s1"])
    print("noise-free: chi2 left / null = %.4f (null %.0f at the data's errors)" % (left, f["chi2_null"]))
    print("  eta bin      truth c, s (x1e3)     recovered c, s (x1e3)     truth 2nd   recovered 2nd")
    ok2 = True
    for ie in range(NE):
        tol1 = max(0.10 * amp1[ie], 2e-4)
        tol2 = max(0.15 * T["a2"][ie], 3e-4)
        good = abs(rec["c1"][ie] - T["c1"][ie]) < tol1 and abs(rec["s1"][ie] - T["s1"][ie]) < tol1 and abs(rec["a2"][ie] - T["a2"][ie]) < tol2
        ok2 &= good
        print("  %+.1f..%+.1f   %+7.2f %+7.2f        %+7.2f %+7.2f           %6.2f      %6.2f   %s"
              % (-2.4 + 0.6 * ie, -1.8 + 0.6 * ie, 1e3 * T["c1"][ie], 1e3 * T["s1"][ie], 1e3 * rec["c1"][ie], 1e3 * rec["s1"][ie],
                 1e3 * T["a2"][ie], 1e3 * rec["a2"][ie], "" if good else "<- outside the line"))
    E = x[:NB].reshape(NE, NP)
    O = x[NB:].reshape(NE, NP)
    E0, O0 = E - E.mean(axis=1, keepdims=True), O - O.mean(axis=1, keepdims=True)
    Tm = T["binned"] - T["binned"].mean(axis=1, keepdims=True)
    e_over_o = float(np.sqrt(np.mean(E0 ** 2)) / np.sqrt(np.mean(O0 ** 2)))
    corr = float(np.sum(O0 * Tm) / np.sqrt(np.sum(O0 ** 2) * np.sum(Tm ** 2)))
    resid_rms = float(np.sqrt(np.mean((O0 - Tm) ** 2)) / np.sqrt(np.mean(Tm ** 2)))
    print("  recovered O against the binned truth (phi-mean removed): correlation %.4f, rms of the difference / rms of the truth %.3f ; rms(E) / rms(O) = %.3f"
          % (corr, resid_rms, e_over_o))
    # with noise at the data's size
    rng = np.random.default_rng(20261235)
    sig = np.sqrt(R.e2)
    chis, pulls = [], []
    L1 = np.concatenate([np.stack([h[2][0], h[2][1]]) for h in h1])           # 16 functionals (cos, sin per eta bin)
    for _ in range(20):
        fn = R.fit(R.Amap, y=y + rng.standard_normal(R.n) * sig)
        chis.append(fn["chi2"] / fn["ndf"])
        d = L1 @ (fn["x"] - x)
        pulls.append(d / np.sqrt(np.diag(L1 @ fn["cov"] @ L1.T)))
    pulls = np.concatenate(pulls)
    print("with noise at the data's size (20 draws): chi2 / dof mean %.3f (min %.3f, max %.3f); first-harmonic pulls: mean %+.3f, sd %.3f"
          % (np.mean(chis), np.min(chis), np.max(chis), pulls.mean(), pulls.std(ddof=1)))
    tests = {"W1": bool(left < 0.05), "W2": bool(ok2), "W3": bool(e_over_o < 0.10),
             "W4": bool(0.9 < np.mean(chis) < 1.3 and 0.8 < pulls.std(ddof=1) < 1.2)}
    print(tests)
    json.dump({"label": "probe, sandbox; closed world, no data", "chi2_left_over_null": left, "chi2_null": f["chi2_null"],
               "truth": {k: T[k].tolist() for k in ("c1", "s1", "a2")}, "recovered": {k: v.tolist() for k, v in rec.items()},
               "correlation_O_truth": corr, "rms_difference_over_rms_truth": resid_rms, "rms_E_over_rms_O": e_over_o,
               "noise": {"chi2_per_dof": chis, "pull_mean": float(pulls.mean()), "pull_sd": float(pulls.std(ddof=1))}, "tests": tests},
              open(os.path.join(HERE, "world_m.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
