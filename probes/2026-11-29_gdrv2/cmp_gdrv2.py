# -*- coding: utf-8 -*-
"""Independent check of GDRV2 against the record (Fable's own, not the implementer's s6.py).

README section 7 tolerances: a statistic 1e-9 relative, a pull 1e-6, a recovered parameter 1e-6 of its error,
a boolean exactly.  Runs over whatever GDRV2 has finished; a run with no record part is reported as missing.

usage: python -B cmp_gdrv2.py [--runs-table]
"""
import glob
import json
import os
import re
import sys

sys.stdout.reconfigure(encoding="utf-8")
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
OUT = os.path.join(ROOT, "studies", "GDRV2")
REC = os.path.join(ROOT, "studies", "G3-r")
TOL = {"stat": 1e-9, "pull": 1e-6, "param_in_sigma": 1e-6}


def rel(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    return np.abs(a - b) / np.maximum(np.abs(b), 1e-300)


def note(bad, what, mine, theirs, diff, tol):
    if not (diff <= tol):
        bad.append((what, mine, theirs, diff, tol))


def cmp_runs_table(bad, rows):
    centres = json.load(open(os.path.join(OUT, "centres.json"), encoding="utf-8"))
    rec = json.load(open(os.path.join(REC, "S4_runs.json"), encoding="utf-8"))["runs"]
    mine = centres["runs"]
    n = 0
    for name, m in mine.items():
        r = rec.get(name)
        if not isinstance(r, dict):
            if m.get("active"):
                bad.append((name + " present", "present", "absent", None, None))
            continue
        n += 1
        note(bad, name + " active", int(bool(m["active"])), int(bool(r["active"])),
             abs(int(bool(m["active"])) - int(bool(r["active"]))), 0.0)
        note(bad, name + " seed", int(m["seed"]), int(r["seed"]), abs(int(m["seed"]) - int(r["seed"])), 0.0)
        for key in ("m", "theta"):
            if key in r and key in m:
                d = float(rel(m[key], r[key]).max())
                note(bad, name + " " + key, "vector", "vector", d, TOL["stat"] if key != "theta" else TOL["pull"])
    rows.append("runs table: %d of %d runs compared, %d mismatches" % (n, len(mine), len(bad)))


def cmp_pe(bad, runs_rows):
    files = sorted(glob.glob(os.path.join(OUT, "pe_*.npz")))
    seen = 0
    worst = {}
    for path in files:
        with np.load(path) as z:
            g = {k: z[k] for k in z.files}
        cfg = "".join(g["config"].astype(str).tolist()).strip() if "config" in g else ""
        seed = int(np.asarray(g["seed"]).ravel()[0]) if "seed" in g else None
        # the record's parts are named by the run; find by seed when the name is not recoverable
        cands = []
        for p in sorted(glob.glob(os.path.join(REC, "parts", "pe_*_*.npz"))):
            with np.load(p) as zz:
                if "seed" in zz.files and int(np.asarray(zz["seed"]).ravel()[0]) == seed:
                    cands.append(p)
        if not cands:
            bad.append((os.path.basename(path) + " record", "seed %s" % seed, "absent", None, None))
            continue
        with np.load(cands[0]) as zz:
            r = {k: zz[k] for k in zz.files}
        seen += 1
        name = os.path.basename(cands[0])
        note(bad, name + " b", g["b"].tolist(), r["b"].tolist(),
             float(np.abs(np.asarray(g["b"]) - np.asarray(r["b"])).max()), 0.0)
        for key in ("n_fits", "n_dropped"):
            note(bad, name + " " + key, g[key].tolist(), r[key].tolist(),
                 float(np.abs(np.asarray(g[key]) - np.asarray(r[key])).max()), 0.0)
        for key in ("converged", "recomputed"):
            d = int((np.asarray(g[key], bool) != np.asarray(r[key], bool)).sum())
            note(bad, name + " " + key, "bools", "bools", float(d), 0.0)
        for key in ("chi2", "err", "theta_hat", "theta_star", "m"):
            if key not in r:
                continue
            d = float(rel(g[key], r[key]).max())
            worst[key] = max(worst.get(key, 0.0), d)
            tol = TOL["param_in_sigma"] if key == "theta_hat" else TOL["stat"]
            note(bad, name + " " + key, "array", "array", d, tol)
        # the pull: (theta_hat - theta_star) / err must agree to 1e-6
        if "err" in r and "theta_star" in r:
            pg = (np.asarray(g["theta_hat"]) - np.asarray(g["theta_star"])) / np.asarray(g["err"])
            pr = (np.asarray(r["theta_hat"]) - np.asarray(r["theta_star"])) / np.asarray(r["err"])
            d = float(np.abs(pg - pr).max())
            worst["pull"] = max(worst.get("pull", 0.0), d)
            note(bad, name + " pull", "array", "array", d, TOL["pull"])
    runs_rows.append("pseudo-experiments: %d files compared; worst relative difference by field: %s"
                     % (seen, ", ".join("%s %.2e" % (k, v) for k, v in sorted(worst.items()))))


def main():
    bad = []
    rows = []
    cmp_runs_table(bad, rows)
    cmp_pe(bad, rows)
    for line in rows:
        print(line)
    print()
    if bad:
        print("MISMATCHES: %d" % len(bad))
        for what, mine, theirs, diff, tol in bad[:40]:
            print("  %-46s mine=%s record=%s difference=%s tolerance=%s" % (what, mine, theirs, diff, tol))
    else:
        print("ok")


if __name__ == "__main__":
    main()
