# -*- coding: utf-8 -*-
"""Probe (not a formal run; numbers are not quotable).

Yield and cost of the trial generator settings: stored rows, rows inside the twelve onia cells, the
effective number of pairs after weighting the rows to the data's shares in (pair pT, |pair rapidity|), the
share of the data in bins with no rows, and CPU time.  The generator's own event weight is not used: after
weighting to the data a row's weight is data share / row share of its bin.

usage: trial_yield.py <trial file> [<trial file> ...]
"""
import glob
import json
import os
import re
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, HERE)
from otus_fastsim.anchors import cells as grid  # noqa: E402
import data_kinematics as dk  # noqa: E402

ONIA = dk.ONIA


def load(setting, seeds):
    rows = []
    for s in seeds:
        p = os.path.join(HERE, "trial", "%s_%s.csv" % (setting, s))
        if os.path.getsize(p) > 200:
            rows.append(np.genfromtxt(p, delimiter=",", skip_header=1, usecols=range(1, 16), ndmin=2))
    return np.concatenate(rows) if rows else np.zeros((0, 15))


def main():
    D = json.load(open(os.path.join(HERE, "data_kinematics.json"), encoding="utf-8"))
    d2 = np.array(D["data"]["pt_absy"])
    d2 = np.clip(d2, 0.0, None)
    d2 /= d2.sum()
    dpt = d2.sum(axis=1)
    runs = {}
    for f in sys.argv[1:]:
        for line in open(f, encoding="utf-8"):
            m = re.match(r"BATCH (\S+) seed=(\d+) events=(\d+) .*two_mu=(\d+) stored=(\d+)", line)
            if m:
                r = runs.setdefault(m.group(1), {"seeds": [], "events": 0, "two": 0, "stored": 0, "user": 0.0, "wall": []})
                r["seeds"].append(m.group(2)); r["events"] += int(m.group(3)); r["two"] += int(m.group(4)); r["stored"] += int(m.group(5))
            m = re.match(r"TIME (\S+) seed=(\d+) events=(\d+) wall=([\d.]+) user=([\d.]+)", line)
            if m:
                r = runs.setdefault(m.group(1), {"seeds": [], "events": 0, "two": 0, "stored": 0, "user": 0.0, "wall": []})
                r["user"] += float(m.group(5)); r["wall"].append(float(m.group(4)))
    out = {}
    for name in sorted(runs):
        r = runs[name]
        a = load(name, r["seeds"])
        # columns after 'source': m pt y pt1 eta1 phi1 q1 pt2 eta2 phi2 q2 m_onium n_gam e_gam weight
        pt1, eta1, phi1, q1, pt2, eta2, phi2, q2 = (a[:, k] for k in (3, 4, 5, 6, 7, 8, 9, 10))
        g = grid.assign(pt1, eta1, pt2, eta2)
        ok = np.isin(np.asarray(g["cell"]), ONIA) & (a[:, 0] >= 2.95) & (a[:, 0] < 3.25)
        ptp, y, cc, _ = dk.kin(pt1[ok], eta1[ok], phi1[ok], q1[ok], pt2[ok], eta2[ok], phi2[ok], q2[ok])
        h2 = np.histogram2d(ptp, np.abs(y), bins=[dk.E_PT, dk.E_Y])[0]
        n = h2.sum()
        with np.errstate(divide="ignore", invalid="ignore"):
            w2 = np.where(h2 > 0, d2 / (h2 / n), 0.0)                    # weight of a row of each bin
        sw, sw2 = float((w2 * h2).sum()), float((w2 * w2 * h2).sum())
        neff = sw * sw / sw2 if sw2 > 0 else 0.0
        hp = h2.sum(axis=1)
        res = {"events": r["events"], "two_mu": r["two"], "stored": r["stored"], "in_cells_and_window": int(n),
               "user_s": r["user"], "s_per_event": r["user"] / max(r["events"], 1),
               "data_share_in_empty_bins": float(d2[h2 == 0].sum()),
               "largest_weight_over_mean": float(w2.max() / (sw / n)) if n else None,
               "n_eff": neff, "n_eff_per_event": neff / max(r["events"], 1),
               "n_eff_per_cpu_hour": neff / max(r["user"], 1e-9) * 3600.0,
               "rows_by_pt": hp.tolist(), "mean_fsr_energy": float(a[ok, 13].mean()) if n else None,
               "frac_with_photon": float((a[ok, 12] > 0).mean()) if n else None,
               "mean_abs_cos": float(np.abs(cc).mean()) if n else None, "mean_abs_y": float(np.abs(y).mean()) if n else None,
               "mean_pt": float(ptp.mean()) if n else None}
        out[name] = res
        print("\n== %s: %d events in %d jobs, CPU %.0f s (%.3f s per event), wall per job %.0f to %.0f s"
              % (name, r["events"], len(r["seeds"]), r["user"], res["s_per_event"], min(r["wall"]), max(r["wall"])))
        print("   two muons %d, stored %d (%.1f%%), in the twelve cells and the window %d (%.1f%%)"
              % (r["two"], r["stored"], 100 * r["stored"] / r["events"], n, 100 * n / r["events"]))
        print("   weighted to the data in (pair pT, |y|): effective pairs %.0f = %.1f%% of the events; per CPU hour %.0f"
              % (neff, 100 * res["n_eff_per_event"], res["n_eff_per_cpu_hour"]))
        print("   data share in bins without rows %.2f%%; largest weight / mean weight %.1f"
              % (100 * res["data_share_in_empty_bins"], res["largest_weight_over_mean"] or 0))
        print("   mean pair pT %.2f, mean |y| %.3f, mean |cos| %.3f, share with a photon %.3f, mean photon energy %.4f"
              % (res["mean_pt"], res["mean_abs_y"], res["mean_abs_cos"], res["frac_with_photon"], res["mean_fsr_energy"]))
        print("   pair pT bin: data share / row share")
        print("   " + "  ".join("%g:%.1f/%.1f" % (dk.E_PT[k], 100 * dpt[k], 100 * hp[k] / max(n, 1)) for k in range(len(hp)) if dpt[k] > 1e-4 or hp[k] > 0))
    json.dump(out, open(os.path.join(HERE, "trial_yield.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
