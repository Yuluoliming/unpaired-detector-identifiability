# -*- coding: utf-8 -*-
"""The full data-stage injection run under the calibrated protocol of 2026-11-30.

Same toys, seeds and sizes as kruninj.py; the only change is the likelihood the pseudo-experiments are
fitted with.  Three prior rows that are inconsistent with the toy truth are dropped: the twelve
theta rows (centre zero, truth up to 27 fit sigma away), and the per-cell tail rows
(N_c - N_m)/sig with sig = 0.2 N_m, whose truth sits up to 1.5 prior widths away (t = N_c/N_m = 0.99
to 1.30).  The toy noise model is the aligned one (N(mu, mu + k^2 S) and the mean floor on both
sides), as in kpois.py.  The 200-toy zero-injection world of this likelihood gives pull widths
0.92 to 1.07, |mean| <= 0.17 and e = 19.2 (ksbc2_flat_tail.json).

usage: python -B kruninj2.py --out kinject2.json > _kinj2.log 2>&1
"""
import argparse, json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
for _p in (HERE, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")
os.environ.setdefault("KF_J_MODEL", "ktheta_v5_J_jpg2full_full.json")
import kfit as KF
import kinject as KI
import kbase as KB
import kpois as KP
import ksbc2 as K2

for _k, _v in KP.FLOOR.items():
    KF.MEAN_FLOOR[_k] = _v
K2.DROP["theta"] = True
K2.DROP["tail"] = True
KB.r_of = K2.r_of_noprior


def toy_aligned(recs, res, base, der, S, rng, par_truth):
    """The aligned toy: N(mu, mu + k^2 S) for the control rows and the mean floor in the window block."""
    return KP.toy_gauss(recs, res, base, der, S, rng, par_truth, KP.FLOOR[res], "gauss")


KF.toy_gauss = toy_aligned
NPER = 50
SIGNS = (1, -1, 1, -1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nzero", type=int, default=200)
    ap.add_argument("--nper", type=int, default=NPER)
    ap.add_argument("--max-params", type=int, default=99)
    ap.add_argument("--out", default="kinject2.json")
    a = ap.parse_args()
    t0 = time.time()
    sh = json.load(open(os.path.join(HERE, "kshare2.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x_truth = np.array(base["par"], float)
    sig_joint = np.array(base["sigma"], float)[:12]
    names = list(KF.NAMES)
    prior = np.array(KF.PRIOR, float)
    sizes = {nm: float(min(3.0 * sig_joint[k], 0.5 * prior[k])) for k, nm in enumerate(names)}
    print("protocol: aligned toy, theta priors dropped, tail priors dropped", flush=True)
    print("injection sizes: " + " ".join("%s %.4e" % (nm, sizes[nm]) for nm in sh["in"]), flush=True)
    ctx = KI.make_ctx()
    out = {"names": names, "size": sizes, "list": sh["in"], "nzero": a.nzero, "nper": a.nper,
           "protocol": "flat-theta, no-tail, aligned toy", "sigma_joint": sig_joint.tolist(),
           "groups": [], "zero": None}
    pulls0 = []
    for i in range(a.nzero):
        r = KI.pull_one(x_truth, np.zeros(12), np.random.default_rng(20261210 + i), ctx)
        pulls0.append(r["pull"])
        if (i + 1) % 25 == 0:
            print("  zero %d/%d  %.0f s" % (i + 1, a.nzero, time.time() - t0), flush=True)
    p0 = np.array(pulls0)
    R = np.corrcoef(p0.T)
    pbar = p0.mean(axis=0)
    e = float(a.nzero * pbar @ np.linalg.inv(R) @ pbar)
    out["zero"] = {"seed0": 20261210, "pulls": pulls0, "e": e, "line_e": 29.8,
                   "pull_mean": pbar.tolist(), "pull_width": p0.std(axis=0, ddof=1).tolist(),
                   "in1": [int((np.abs(p0[:, k]) < 1).sum()) for k in range(12)],
                   "in196": [int((np.abs(p0[:, k]) < 1.96).sum()) for k in range(12)]}
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
    print("zero: pull mean " + " ".join("%+.2f" % v for v in pbar), flush=True)
    print("zero: pull width " + " ".join("%.2f" % v for v in p0.std(axis=0, ddof=1)), flush=True)
    print("zero: e = %.2f against 29.8  %s" % (e, "pass" if e <= 29.8 else "FAIL"), flush=True)
    done = 0
    for k, nm in enumerate(names):
        if nm not in sh["in"] or done >= a.max_params:
            continue
        done += 1
        for j in range(4):
            seed = 20261211 + 10 * k + j
            sign = SIGNS[j]
            delta = np.zeros(12)
            delta[k] = sign * sizes[nm]
            pulls = []
            for i in range(a.nper):
                r = KI.pull_one(x_truth, delta, np.random.default_rng(seed * 100000 + i), ctx)
                pulls.append(r["pull"])
            pa = np.array(pulls)
            sp = pa[:, k]
            g = {"name": nm, "index": k, "sign": sign, "size": float(delta[k]), "seed": seed,
                 "pulls": pulls, "self_mean": float(sp.mean()),
                 "self_signed_mean": float(sign * sp.mean()),
                 "self_in1": int(np.sum(np.abs(sp) <= 1.0)),
                 "self_in196": int(np.sum(np.abs(sp) <= 1.96))}
            out["groups"].append(g)
            json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
            print("  %-9s sign %+d size %+.4e  self mean %+0.3f signed %+0.3f  (%.0f s)"
                  % (nm, sign, delta[k], g["self_mean"], g["self_signed_mean"], time.time() - t0),
                  flush=True)
    crit = []
    for nm in sh["in"]:
        gs = [g for g in out["groups"] if g["name"] == nm]
        if not gs:
            continue
        k = names.index(nm)
        allp = np.concatenate([np.array(g["pulls"])[:, k] for g in gs])
        signed = np.concatenate([[g["sign"]] * len(g["pulls"]) for g in gs]) * allp
        n = int(allp.size)
        row = {"name": nm, "n": n, "mean": float(allp.mean()), "signed_mean": float(signed.mean()),
               "in1": int(np.sum(np.abs(allp) <= 1.0)), "in196": int(np.sum(np.abs(allp) <= 1.96))}
        lo, hi = 0.6827 * n, 0.6827 * n
        row["pass"] = bool(abs(row["mean"]) <= 0.30 and abs(row["signed_mean"]) <= 0.30)
        crit.append(row)
        print("  crit %-9s n %d mean %+0.3f signed %+0.3f |p|<1 %d |p|<1.96 %d  %s"
              % (nm, n, row["mean"], row["signed_mean"], row["in1"], row["in196"],
                 "pass" if row["pass"] else "FAIL"), flush=True)
    out["criterion1"] = crit
    json.dump(out, open(os.path.join(HERE, a.out), "w", encoding="utf-8"))
    print("wrote %s  %.0f s" % (a.out, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()