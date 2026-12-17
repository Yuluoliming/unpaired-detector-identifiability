# -*- coding: utf-8 -*-
"""What the two priors do to the twelve numbers on the real data.

Refit the data with the calibration likelihood (twelve theta rows and the per-cell tail rows
dropped) and compare with the production solution of kbase.json.  This is the size of the "prior
pull" that protocol v2 pushes out of the calibration and into the systematic table.

PREDICTION: the flat fit moves the twelve numbers by -0.2 to -1.0 production sigma, largest on the
parameters whose toy pull means were largest in the frozen protocol (kappa_g0, c_g0, c_g1, s_g1),
and chi2 changes by less than 12 for the same number of rows dropped (the rows are not noise).
"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
import kfit as KF
import kbase as KB
import kpois as KP
import ksbc2 as K2
for _k, _v in KP.FLOOR.items():
    KF.MEAN_FLOOR[_k] = _v


def main():
    t0 = time.time()
    K2.DROP["theta"] = True
    K2.DROP["tail"] = True
    KB.r_of = K2.r_of_noprior
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x0 = np.array(base["par"], float)
    sig_prod = np.array(base["sigma"], float)[:12]
    ctx = KP.make_ctx()
    KB.refreeze(x0, ctx)
    r0 = KB.r_of(x0, ctx)
    print("start (flat likelihood at the production solution): chi2 %.3f over %d rows" % (float(r0 @ r0), r0.size), flush=True)
    x1, h1, it1, mv1, c1 = KB.gn(x0, ctx)
    ctx["sd"] = KB.sd_of(x1, ctx)
    x2, h2, it2, mv2, c2 = KB.gn(x1, ctx)
    st = KB.stats(x2, ctx, False)
    d = x2[:12] - x0[:12]
    z = d / sig_prod
    print("flat fit: chi2 %.3f  ndf %d  iters %d+%d  chi2/ndf %.3f" % (st["chi2"], st["ndf"], it1, it2, st["chi2"] / st["ndf"]), flush=True)
    print("move in production sigma: " + " ".join("%+.2f" % v for v in z), flush=True)
    prod = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    out = {"x_prod": x0.tolist(), "x_flat": x2.tolist(), "names": list(KF.NAMES),
           "move_over_sigma": z.tolist(), "chi2_flat": float(st["chi2"]), "ndf_flat": int(st["ndf"]),
           "chi2_prod": float(prod["chi2_pass2"]), "iters": [int(it1), int(it2)]}
    json.dump(out, open(os.path.join(HERE, "kpriorpull.json"), "w", encoding="utf-8"), indent=1)
    print("wrote kpriorpull.json  %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()