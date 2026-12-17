"""How large is the recovery scatter vs the formal LS error (spread 0.1)?"""
import sys, time
sys.stdout.reconfigure(encoding="utf-8")
import numpy as np
import impl as I
from diag_fit import build

want = []
for spread in (0.0, 0.1):
    g = build(spread)
    val = (np.bincount(g["iy"] * I.N_PT + g["ipt"], weights=np.ones_like(g["B"]),
                       minlength=I.N_Y * I.N_PT).reshape(I.N_Y, I.N_PT) > 0)
    recs, e1s, e2s, passes = [], [], [], []
    t0 = time.time()
    for seed in range(20):
        rng = np.random.default_rng(1000 + seed)
        d_lo = rng.poisson(g["d_lo_t"]).astype(float)
        d_hi = rng.poisson(g["d_hi_t"]).astype(float)
        d_pt = rng.poisson(g["d_pt_t"]).astype(float)
        f = I.fit_spectrum(g["B"], g["xg"], g["iy"], g["ilo"], g["ihi"], g["ipt"],
                           d_lo, d_hi, d_pt, d_pt.copy(), maxiter=3000, tol=1e-6)
        recs.append(f["par"]); e1s.append(f["e1"]); e2s.append(f["e2"])
        passes.append(f["passes"])
    recs = np.array(recs); e1s = np.array(e1s); e2s = np.array(e2s)
    sd = recs.std(axis=0, ddof=1)
    bias = recs.mean(axis=0) - g["par_true"]
    print("spread", spread, " passes min/max", min(passes), max(passes), " %.1fs" % (time.time() - t0))
    print("  per-param across-20-seed std:\n", np.array2string(sd, precision=5))
    print("  bias:\n", np.array2string(bias, precision=5))
    print("  bias/(std/sqrt20):\n", np.array2string(bias / (sd / np.sqrt(20)), precision=2))
    fsd1 = e1s[:, 7:14].std(axis=0, ddof=1); fb1 = e1s[:, 7:14].mean(axis=0) - g["e1_true"][7:14]
    fsd2 = e2s[:, 8:14].std(axis=0, ddof=1); fb2 = e2s[:, 8:14].mean(axis=0) - g["e2_true"][8:14]
    print("  e1 across-seed std", np.array2string(fsd1, precision=5),
          "\n  e1 bias", np.array2string(fb1, precision=5))
    print("  e2 across-seed std", np.array2string(fsd2, precision=5),
          "\n  e2 bias", np.array2string(fb2, precision=5))
    print("  max |bias|/std:", float(np.max(np.abs(bias / (sd / np.sqrt(20))))))
