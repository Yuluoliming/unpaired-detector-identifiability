# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): where is the Z peak in MadGraph and in PYTHIA 8, before radiation?

Why: the Z truth sample of the data stage is to come from a generator (decision of 2026-11-26), and FND2b found the
earlier PYTHIA sample 26 +- 8 MeV below the generator pairs of the full simulation (record 12353, MadGraph), which
the thesis carries as a generator uncertainty.  Suspicion to test: the two programs use different conventions for
the Z propagator.  With an energy-dependent width (the convention in which the LEP mass 91.1876 GeV is defined)
the peak sits about Gamma^2 / (2 M) = 34 MeV lower than with a fixed width and the same mass parameter.
MadGraph's default model has MZ = 91.188 and a fixed width; PYTHIA 8 is believed to use the energy-dependent one.
This is from memory, which is why it is tested here instead of asserted.

Samples: MadGraph 3.5.8 at leading order, p p > mu+ mu-, 8 TeV, 50 to 150 GeV, one million events, pair mass of
the two muons in the event file (no shower, so before radiation); PYTHIA 8.318, the Z sample of the probe of
2026-11-26 at 8 TeV (400,000 events), mass of the Z in the event record (before radiation).

Peak estimator ("balance point"): the centre c for which as many events lie in [c - 1.5, c] as in [c, c + 1.5] GeV.

Written before looking (2026-11-28, 01:50):
 W1  balance point, MadGraph minus PYTHIA: between +28 and +40 MeV.  My probability 0.75.
 W2  mean mass in 81 to 101 GeV, MadGraph minus PYTHIA: between +15 and +45 MeV.  Probability 0.7.
 W3  PYTHIA's balance point is below 91.1876 by 25 to 45 MeV, MadGraph's is within 10 MeV of 91.188.  Probability 0.6
     (the falling parton luminosity also pulls both down by a few MeV).

usage: python -B compare_width_scheme.py <MadGraph .lhe.gz>
"""
import glob
import gzip
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))


def read_lhe_masses(path):
    out, mu = [], []
    with gzip.open(path, "rt", encoding="ascii", errors="replace") as f:
        inside = False
        for line in f:
            if line.startswith("<event"):
                inside, mu = True, []
            elif line.startswith("</event"):
                if len(mu) == 2:
                    e = mu[0][3] + mu[1][3]
                    p2 = sum((mu[0][i] + mu[1][i]) ** 2 for i in range(3))
                    out.append(e * e - p2)
                inside = False
            elif inside:
                t = line.split()
                if len(t) >= 11 and t[0] in ("13", "-13") and t[1] == "1":
                    mu.append((float(t[6]), float(t[7]), float(t[8]), float(t[9])))
    return np.sqrt(np.clip(np.array(out), 0, None))


def read_pythia():
    rows = []
    for p in sorted(glob.glob(os.path.join(ROOT, "probes", "2026-11-26_z_energy", "z_8tev_*.csv"))):
        with open(p, encoding="ascii") as f:
            head = f.readline().strip().split(",")
        rows.append(np.genfromtxt(p, delimiter=",", skip_header=1, usecols=[head.index("onia_m")]))
    return np.concatenate(rows)


def balance(m, w=1.5, lo=90.0, hi=92.4):
    m = np.sort(m)
    f = lambda c: (np.searchsorted(m, c) - np.searchsorted(m, c - w)) - (np.searchsorted(m, c + w) - np.searchsorted(m, c))
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        if f(mid) < 0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def boot(m, fn, n=40, seed=73970011):
    rng = np.random.default_rng(seed)
    v = [fn(m[rng.integers(0, m.size, m.size)]) for _ in range(n)]
    return float(np.std(v, ddof=1))


def readings(m):
    win = m[(m >= 81.0) & (m < 101.0)]
    near = m[(m >= 87.0) & (m < 95.5)]
    return {"events": int(m.size), "balance_point_GeV": balance(near), "balance_point_error_GeV": boot(near, balance),
            "mean_81_101_GeV": float(win.mean()), "mean_81_101_error_GeV": float(win.std(ddof=1) / np.sqrt(win.size)),
            "share_in_81_101": float(win.size / m.size)}


def main():
    res = {"madgraph_lo_8tev": readings(read_lhe_masses(sys.argv[1])), "pythia8_8tev": readings(read_pythia())}
    a, b = res["madgraph_lo_8tev"], res["pythia8_8tev"]
    for k in ("balance_point", "mean_81_101"):
        d = a[k + "_GeV"] - b[k + "_GeV"]
        e = float(np.hypot(a[k + "_error_GeV"], b[k + "_error_GeV"]))
        res["madgraph_minus_pythia_%s_MeV" % k] = [round(1000 * d, 2), round(1000 * e, 2)]
    res["expected_from_the_width_convention_MeV"] = round(1000 * 2.4952 ** 2 / (2 * 91.1876), 2)
    for k, v in res.items():
        print(k, json.dumps(v))
    with open(os.path.join(HERE, "compare_width_scheme.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main()
