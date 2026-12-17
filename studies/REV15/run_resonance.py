# -*- coding: utf-8 -*-
"""REV15: compute the answers for one resonance.

Usage:  python -B run_resonance.py Z      (writes part_Z.npz, part_Z_diag.json)
        python -B run_resonance.py J      (writes part_J.npz, part_J_diag.json)
"""
from __future__ import annotations

import glob
import json
import os
import sys
import time

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

import bkgfit as B

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
OS_DIR = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_v1"
SS_DIR = r"D:\otus_program_data\dimuon_anchor\datasets\dimuon_pairs_ss_v1"
KIT = r"D:\otus_program_data\weights_background_review_kit\bkg\signal_shapes.npz"
OUT = ROOT + r"\studies\REV15"

ARRAY_SUFFIXES = [
    "os_hist", "ss_hist",
    "const_n_s", "const_k0", "const_chi2",
    "const_bkg_count", "const_bkg_mean", "const_bkg_variance",
    "linear_n_s", "linear_k0", "linear_k1", "linear_chi2",
    "linear_bkg_count", "linear_bkg_mean", "linear_bkg_variance",
    "low_k0", "low_k0_error", "high_k0", "high_k0_error",
]


def main(name):
    t_start = time.time()
    spec = B.resonance(name)
    cells = spec["cells"]
    ncells = len(cells)
    nb = spec["edges"].size - 1

    low, high, win = B.bin_masks(spec)
    x = B.xcoord(spec)
    low_bins = np.flatnonzero(low)
    high_bins = np.flatnonzero(high)
    win_bins = np.flatnonzero(win)
    ctrl_bins = np.flatnonzero(low | high)

    os_files = sorted(glob.glob(os.path.join(OS_DIR, "part-*.npz")))
    ss_files = sorted(glob.glob(os.path.join(SS_DIR, "part-*.npz")))
    print("%s: %d OS files, %d SS files" % (name, len(os_files), len(ss_files)))

    os_hist = np.zeros((ncells, nb), dtype=np.float64)
    ss_hist = np.zeros((ncells, nb), dtype=np.float64)
    per_file = []

    for label, files, store in (("OS", os_files, os_hist),
                                ("SS", ss_files, ss_hist)):
        for path in files:
            t1 = time.time()
            hist = B.read_selected(path, spec)
            total = 0.0
            for j, c in enumerate(cells):
                store[j] += hist[c]
                total += float(hist[c].sum())
            dt = time.time() - t1
            per_file.append({"dir": label, "file": os.path.basename(path),
                             "selected_pairs": int(total), "seconds": round(dt, 1)})
            print("  %s %s  selected %10d  %6.1f s" % (label, os.path.basename(path),
                                                       int(total), dt))

    with np.load(KIT) as z:
        if name == "Z":
            s_cells = z["Z_cells"].tolist()
            sig = z["Z_hist"].astype(np.float64)
        else:
            s_cells = z["J_cells"].tolist()
            sig = z["J_hist"].astype(np.float64)
    if s_cells != cells:
        raise SystemExit("signal shape cell order does not match section 3.1")

    res = {k: np.zeros(ncells, dtype=np.float64) for k in ARRAY_SUFFIXES
           if k not in ("os_hist", "ss_hist")}
    res["os_hist"] = os_hist
    res["ss_hist"] = ss_hist
    diag = {"resonance": name, "cells": cells, "n_bins": int(nb),
            "low_bins": low_bins.tolist(), "high_bins": high_bins.tolist(),
            "window_bins": win_bins.tolist(),
            "n_control_bins": int(ctrl_bins.size),
            "files": per_file, "per_cell": {}}

    for j, c in enumerate(cells):
        d = os_hist[j]
        t = ss_hist[j]
        f = B.normalised_signal(sig[j])

        con = B.fit_level(d, t, f, x, ctrl_bins, win_bins, linear=False)
        lin = B.fit_level(d, t, f, x, ctrl_bins, win_bins, linear=True)
        lo = B.fit_level(d, t, f, x, low_bins, win_bins, linear=False)
        hi = B.fit_level(d, t, f, x, high_bins, win_bins, linear=False)

        cc, cm, cv = B.window_moments(con["b_win"], spec)
        lc, lm, lv = B.window_moments(lin["b_win"], spec)

        res["const_n_s"][j] = con["n_s"]
        res["const_k0"][j] = con["k0"]
        res["const_chi2"][j] = con["chi2"]
        res["const_bkg_count"][j] = cc
        res["const_bkg_mean"][j] = cm
        res["const_bkg_variance"][j] = cv
        res["linear_n_s"][j] = lin["n_s"]
        res["linear_k0"][j] = lin["k0"]
        res["linear_k1"][j] = lin["k1"]
        res["linear_chi2"][j] = lin["chi2"]
        res["linear_bkg_count"][j] = lc
        res["linear_bkg_mean"][j] = lm
        res["linear_bkg_variance"][j] = lv
        res["low_k0"][j] = lo["k0"]
        res["low_k0_error"][j] = lo["k0_error"]
        res["high_k0"][j] = hi["k0"]
        res["high_k0_error"][j] = hi["k0_error"]

        diag["per_cell"][str(c)] = {
            "n_os": float(d.sum()), "n_ss": float(t.sum()),
            "n_os_control": float(d[ctrl_bins].sum()),
            "n_os_window": float(d[win_bins].sum()),
            "const": {k: con[k] for k in ("n_s", "k0", "k0_error", "chi2",
                                          "n_rows", "n_dof", "cond", "n_pinv")},
            "linear": {k: lin[k] for k in ("n_s", "k0", "k1", "k0_error", "chi2",
                                           "n_rows", "n_dof", "cond", "n_pinv")},
            "low": {k: lo[k] for k in ("k0", "k0_error", "chi2", "n_rows",
                                       "n_dof", "cond", "n_pinv")},
            "high": {k: hi[k] for k in ("k0", "k0_error", "chi2", "n_rows",
                                        "n_dof", "cond", "n_pinv")},
            "const_bkg": [cc, cm, cv], "linear_bkg": [lc, lm, lv],
        }
        print("  cell %2d  n_os=%12.0f n_ss=%12.0f  chi2 const %10.3f linear %10.3f"
              % (c, d.sum(), t.sum(), con["chi2"], lin["chi2"]))

    npz_path = os.path.join(OUT, "part_%s.npz" % name)
    np.savez(npz_path, **res)
    diag["seconds_total"] = round(time.time() - t_start, 1)
    with open(os.path.join(OUT, "part_%s_diag.json" % name), "w",
              encoding="utf-8") as fh:
        json.dump(diag, fh, indent=1)
    print("%s done in %.1f s -> %s" % (name, diag["seconds_total"], npz_path))


if __name__ == "__main__":
    main(sys.argv[1])
