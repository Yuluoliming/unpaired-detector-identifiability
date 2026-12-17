# -*- coding: utf-8 -*-
"""The full data-stage injection run: 200 zero-injection pseudo-experiments plus 10 parameters x 4 injections x 50.

Same conventions as kinject.py, one process.  Sizes are min(3 sigma_joint, 0.5 prior) as the frozen 6.3 table says,
sigma_joint from kshare2.json (the two-pass baseline); signs alternate +, -, +, - over the four injections of each
parameter (frozen 6.2: the four have the same size, only the sign and the random draw differ).  Seeds follow the
draft's R6: zero injection 20261210 + i, the four injections of parameter k 20261211 + 10k + j, and within a group
the i-th pseudo-experiment takes seed*100000 + i.

usage: python -B kruninj.py > _kinj.log 2>&1     (writes kinject.json)
"""
import json
import os
import sys
import time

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

KF.MEAN_FLOOR["Z"] = KF.MEAN_FLOOR_MEASURED["Z"]
KF.MEAN_FLOOR["J"] = KF.MEAN_FLOOR_MEASURED["J"]

NZERO = 200
NPER = 50
SIGNS = (1, -1, 1, -1)


def main():
    t0 = time.time()
    sh = json.load(open(os.path.join(HERE, "kshare2.json"), encoding="utf-8"))
    base = json.load(open(os.path.join(HERE, "kbase.json"), encoding="utf-8"))
    x_truth = np.array(base["par"], float)
    sig_joint = np.array(base["sigma"], float)[:12]
    names = list(KF.NAMES)
    prior = np.array(KF.PRIOR, float)
    sizes = {nm: float(min(3.0 * sig_joint[k], 0.5 * prior[k])) for k, nm in enumerate(names)}
    print("injection sizes: " + " ".join("%s %.4e" % (nm, sizes[nm]) for nm in sh["in"]), flush=True)

    ctx = KI.make_ctx()
    out = {"names": names, "size": sizes, "list": sh["in"], "nzero": NZERO, "nper": NPER,
           "sigma_joint": sig_joint.tolist(), "groups": [], "zero": None}

    pulls0 = []
    for i in range(NZERO):
        r = KI.pull_one(x_truth, np.zeros(12), np.random.default_rng(20261210 + i), ctx)
        pulls0.append(r["pull"])
        if (i + 1) % 25 == 0:
            print("  zero %d/%d  %.0f s" % (i + 1, NZERO, time.time() - t0), flush=True)
    out["zero"] = {"seed0": 20261210, "pulls": pulls0}
    p0 = np.array(pulls0)
    print("zero: 200 toys, pull mean " + " ".join("%+.2f" % v for v in p0.mean(axis=0)), flush=True)
    print("zero: pull width " + " ".join("%.2f" % v for v in p0.std(axis=0, ddof=1)), flush=True)
    json.dump(out, open(os.path.join(HERE, "kinject.json"), "w", encoding="utf-8"))

    for k, nm in enumerate(names):
        if nm not in sh["in"]:
            continue
        for j in range(4):
            seed = 20261211 + 10 * k + j
            sign = SIGNS[j]
            delta = np.zeros(12)
            delta[k] = sign * sizes[nm]
            pulls = []
            for i in range(NPER):
                r = KI.pull_one(x_truth, delta, np.random.default_rng(seed * 100000 + i), ctx)
                pulls.append(r["pull"])
            pa = np.array(pulls)
            self_pull = pa[:, k]
            g = {"name": nm, "index": k, "sign": sign, "size": float(delta[k]), "seed": seed,
                 "pulls": pulls, "self_mean": float(self_pull.mean()),
                 "self_signed_mean": float(sign * self_pull.mean()),
                 "self_in1": int(np.sum(np.abs(self_pull) <= 1.0)),
                 "self_in196": int(np.sum(np.abs(self_pull) <= 1.96))}
            out["groups"].append(g)
            json.dump(out, open(os.path.join(HERE, "kinject.json"), "w", encoding="utf-8"))
            print("  %-9s sign %+d size %+.4e seed %d  self mean %+0.3f signed %+0.3f  |p|<1 %d  |p|<1.96 %d  (%.0f s)"
                  % (nm, sign, delta[k], seed, g["self_mean"], g["self_signed_mean"], g["self_in1"],
                     g["self_in196"], time.time() - t0), flush=True)

    # the zero-injection check of frozen 6.4 (e): N pbar^T R^-1 pbar <= 29.8
    R = np.corrcoef(p0.T)
    pbar = p0.mean(axis=0)
    e = float(NZERO * pbar @ np.linalg.inv(R) @ pbar)
    out["zero"]["e"] = e
    out["zero"]["line_e"] = 29.8
    out["zero"]["pull_mean"] = pbar.tolist()
    out["zero"]["pull_width"] = p0.std(axis=0, ddof=1).tolist()
    print("zero-injection check (e): N pbar^T R^-1 pbar = %.2f against 29.8  %s"
          % (e, "pass" if e <= 29.8 else "FAIL"), flush=True)

    # criterion 1's first four lines, per injected parameter
    crit = []
    for nm in sh["in"]:
        gs = [g for g in out["groups"] if g["name"] == nm]
        k = names.index(nm)
        allp = np.concatenate([np.array(g["pulls"])[:, k] for g in gs])
        signed = np.concatenate([[g["sign"]] * NPER for g in gs]) * allp
        row = {"name": nm, "n": int(allp.size), "mean": float(allp.mean()),
               "signed_mean": float(signed.mean()),
               "in1": int(np.sum(np.abs(allp) <= 1.0)),
               "in196": int(np.sum(np.abs(allp) <= 1.96))}
        row["pass"] = bool(abs(row["mean"]) <= 0.30 and abs(row["signed_mean"]) <= 0.30
                           and 108 <= row["in1"] <= 163 and row["in196"] >= 175)
        crit.append(row)
        print("  crit %-9s mean %+0.3f signed %+0.3f |p|<1 %d/200 |p|<1.96 %d  %s"
              % (nm, row["mean"], row["signed_mean"], row["in1"], row["in196"],
                 "pass" if row["pass"] else "FAIL"), flush=True)
    out["criterion1"] = crit
    # save before anything else can go wrong: the first run of this script crashed here and lost 2200 toys
    json.dump(out, open(os.path.join(HERE, "kinject.json"), "w", encoding="utf-8"))
    print("wrote kinject.json (before the merged count)", flush=True)
    # the merged count, reported only (Ziqing 2026-11-29: report, do not judge)
    merged = np.concatenate([np.array(g["pulls"])[:, names.index(g["name"])]
                             for g in out["groups"]])
    out["merged"] = {"n": int(merged.size), "in1": int(np.sum(np.abs(merged) <= 1.0)),
                     "note": "report only; the frozen merged line (1541-1734) is for 12 params x 200 pulls"}
    print("merged (report only): %d pulls, %d inside +-1" % (merged.size, out["merged"]["in1"]), flush=True)
    json.dump(out, open(os.path.join(HERE, "kinject.json"), "w", encoding="utf-8"))
    print("wrote kinject.json  %.0f s  (%.2f s per toy)"
          % (time.time() - t0, (time.time() - t0) / (NZERO + NPER * 4 * len(sh["in"]))), flush=True)


if __name__ == "__main__":
    main()
