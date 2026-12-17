# -*- coding: utf-8 -*-
"""The lines of the validation of the field configuration (section 8.6 of the candidate text) for N = 50 and N = 200
copies per world, derived from the rule "all tests jointly at 99.7 %", and what the per-reading band can catch.
PROBE; arithmetic only (CPU, scipy); no data, no run.

Tests: T = 654 (three worlds V1, V2, V5; in each: e, 216 readings, the pooled count).  alpha per test = 1 - 0.997^(1/T).
  (a) e = N pbar^T R^+ pbar <= the (1 - alpha) quantile of a chi2 with 208 degrees of freedom
  (b) per reading: the number of copies with |pull| < 1 lies in the two-sided binomial band (N, p0), alpha / 2 a side,
      p0 = P(|z| < 1) = 0.682689...
      band = [L, U]: L the smallest k with P(X <= k) > alpha / 2, U the largest k with P(X >= k) > alpha / 2
  (c) the pooled count over readings and copies: its band needs R (from the world's H) and is derived in the formal
      run's own first step, not here.
What (b) can catch: a reading whose pull is N(0, w^2) has P(|pull| < 1) = erf(1 / (w sqrt 2)); the probability that its
count leaves the band, as a function of w.

Known answers (written before running)
  KV1  with T = 132 and N = 200 the band of (b) is 108 to 163: the frozen text's numbers for G3 (PREREG sections 2 to
       6, criterion 1), which fixes the convention of the band's ends.
  KV2  the two-sided normal line for 32 tests jointly at 99.7 % is 3.906 (section 8.7).
  KV3  with w = 1 the probability of leaving the band is at most alpha (the band is conservative by construction).
"""
import json
import math
import os
import sys

from scipy import optimize, stats

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
P0 = math.erf(1.0 / math.sqrt(2.0))
JOINT = 0.997


def alpha(T):
    return 1.0 - JOINT ** (1.0 / T)


def band(N, a, p=P0):
    lo = next(k for k in range(N + 1) if stats.binom.cdf(k, N, p) > a / 2.0)
    hi = next(k for k in range(N, -1, -1) if stats.binom.sf(k - 1, N, p) > a / 2.0)
    return lo, hi


def leaves(N, lo, hi, w):
    p = math.erf(1.0 / (w * math.sqrt(2.0)))
    return float(stats.binom.cdf(lo - 1, N, p) + stats.binom.sf(hi, N, p))


out = {"label": "probe; arithmetic; the lines of the validation for N copies per world", "joint_level": JOINT, "p0": P0}
T = 654
a = alpha(T)
out["tests"] = T
out["alpha_per_test"] = a
out["a_line_e_chi2_208"] = float(stats.chi2.isf(a, 208))
out["a_chi2_208_mean_sd"] = [208.0, math.sqrt(416.0)]
out["b"] = {}
for N in (50, 200):
    lo, hi = band(N, a)
    r = {"band": [lo, hi], "expected": N * P0, "leaves_the_band_at_width": {"%g" % w: leaves(N, lo, hi, w) for w in (0.7, 0.8, 0.9, 1.0, 1.1, 1.2, 1.3, 1.5, 2.0)}, "width_at_probability": {}}
    for prob in (0.5, 0.9):
        wide = optimize.brentq(lambda w: leaves(N, lo, hi, w) - prob, 1.0, 20.0)
        narrow = optimize.brentq(lambda w: leaves(N, lo, hi, w) - prob, 0.05, 1.0)
        r["width_at_probability"]["%g" % prob] = {"too_wide": wide, "too_narrow": narrow}
    out["b"]["N=%d" % N] = r
K = out["known_answers"] = {}
lo, hi = band(200, alpha(132))
K["KV1"] = {"band_T132_N200": [lo, hi], "pass": bool((lo, hi) == (108, 163))}
z = float(stats.norm.isf(alpha(32) / 2.0))
K["KV2"] = {"line_32_tests": z, "pass": bool(abs(z - 3.906) < 5e-4)}
K["KV3"] = {"N=%d" % N: out["b"]["N=%d" % N]["leaves_the_band_at_width"]["1"] for N in (50, 200)}
K["KV3"]["pass"] = bool(all(v <= a for k, v in K["KV3"].items()))
json.dump(out, open(os.path.join(HERE, "vl_lines.json"), "w", encoding="utf-8"), indent=1)

print("T = %d ; alpha per test %.4e ; (a) e <= %.2f" % (T, a, out["a_line_e_chi2_208"]))
for N in (50, 200):
    r = out["b"]["N=%d" % N]
    print("N = %3d: band %d to %d (expected %.1f) ; leaves the band with probability 0.5 at width %.2f or %.2f, 0.9 at %.2f or %.2f ; at width 1.3: %.3f, 1.2: %.3f, 0.8: %.3f"
          % (N, r["band"][0], r["band"][1], r["expected"], r["width_at_probability"]["0.5"]["too_wide"], r["width_at_probability"]["0.5"]["too_narrow"],
             r["width_at_probability"]["0.9"]["too_wide"], r["width_at_probability"]["0.9"]["too_narrow"],
             r["leaves_the_band_at_width"]["1.3"], r["leaves_the_band_at_width"]["1.2"], r["leaves_the_band_at_width"]["0.8"]))
print("known answers: " + json.dumps(K))
