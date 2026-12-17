# -*- coding: utf-8 -*-
"""The Z model's full data-stage weight on the pool: A (angular) x T (pair pT and |y|) x U (the softer muon's pT).

Probes 2026-11-28_z_weights built the recipe v3 (A x T x U, boundary 30 GeV) and measured what it does to the G3-r
projection against the full simulation; zang.py built and checked A alone on ZTG1-r's unselected sample and found it
moves the window mean by at most 1.5 MeV.  This script repeats the pool and the kernel with T and U switched on, so the
systematic table can carry a row for the model weight the data stage will actually use.

    w = A x T(pt, |y|) x U[softer muon pT, harder muon pT]

Known answers written before running (2026-11-29 07:2x PST):
  K1  PYTHIA's own A0 recomputed here on full_*.bin agrees with the recipe's own_ATLAS to 0.02 in every bin with
      more than twenty thousand rows.  Probability 0.8.
  K2  ones against no weight at all is identical to 1e-10 (the kernel path does not depend on the weights when they
      are flat).  Probability 0.95.
  K3  the mean of A x T x U on the pool is between 0.5 and 3.0 (T carries a free normalisation; only its shape
      matters for the moments).  Probability 0.9.
  P1  adding T and U to A moves the window mean by more than 10 MeV in at least one cell.  Probability 0.8
      (the pair pT and |y| spectra are where PYTHIA and the data differ most; the probe's closed check moved the
      pT spectrum by chi2 41329 / 17 bins before T).
  P2  the window share fw moves by less than 5 per cent in every cell.  Probability 0.8.
  P3  the window variance moves by less than 10 per cent in every cell.  Probability 0.7.
  P4  the shift of A x T x U from A alone is larger than A's shift from no weight (1.5 MeV) by at least a factor
      three.  Probability 0.7.

usage: python -B zuw.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE)
import zang as Z  # noqa: E402
import kbackend as KB  # noqa: E402

RECIPE = os.path.join(ROOT, "probes", "2026-11-28_z_weights", "z_weight_recipe_v3.npz")


def t_of(rec, pt, absy):
    """T interpolated in ln(1 + pair pT) and between the |y| bins' mean |y| (the probe's Tables3)."""
    x = np.log1p(np.asarray(pt, dtype=np.float64))
    tx, tt, ty = rec["T_x"], rec["T"], rec["T_y"]
    j0 = np.clip(np.searchsorted(ty, absy, side="right") - 1, 0, ty.size - 2)
    f = np.clip((absy - ty[j0]) / (ty[j0 + 1] - ty[j0]), 0.0, 1.0)
    out = np.empty_like(x)
    for j in np.unique(j0):
        m = j0 == j
        out[m] = (np.interp(x[m], tx[:, j], tt[:, j]) * (1.0 - f[m])
                  + np.interp(x[m], tx[:, j + 1], tt[:, j + 1]) * f[m])
    return out


def u_of(rec, lo, hi):
    """U on (softer, harder) muon pT, 1 where the softer muon is above the boundary."""
    le, he = rec["lo_edges"], rec["hi_edges"]
    u = rec["U"].reshape(le.size - 1, he.size - 1)
    i = np.clip(np.searchsorted(le, lo, side="right") - 1, 0, u.shape[0] - 1)
    j = np.clip(np.searchsorted(he, hi, side="right") - 1, 0, u.shape[1] - 1)
    w = u[i, j].astype(np.float64).copy()
    w[le[:-1][i] >= float(rec["p_free"])] = 1.0
    return w


def main():
    npart = int(os.environ.get("ZUW_FILES", "24"))
    stride = int(os.environ.get("ZUW_STRIDE", "2"))
    nown = int(os.environ.get("ZUW_OWN", "8"))
    rec = np.load(RECIPE)
    with open(Z.TAB, encoding="utf-8") as fh:
        tab = json.load(fh)
    fr = sorted(glob.glob(os.path.join(Z.DATADIR, "full_*.bin")))
    fs = sorted(glob.glob(os.path.join(Z.DATADIR, "part_*.bin")))[:npart]
    out = {"files": len(fs), "own_files": nown, "stride": stride, "known": {}, "weights": {}, "cells": {}, "shift": {}}
    print("=== %d part files (pool), %d full files for PYTHIA's own A, stride %d ===" % (len(fs), nown, stride), flush=True)

    own = {lab: Z.accum(fr[:nown], tab["ATLAS_regularised"]) for lab in ("ATLAS",)}
    tgt = Z.target_tables(tab, own)
    d = np.abs(own["ATLAS"]["A"][:, :, 0] - rec["own_ATLAS"][:, :, 0])
    m = (own["ATLAS"]["n"] > 20000)
    out["known"]["K1_max_dA0_against_recipe"] = float(d[m].max()) if m.any() else None
    print("K1 PYTHIA's own A0 against the recipe's: largest %.4f over %d bins with n > 20000" % (
        out["known"]["K1_max_dA0_against_recipe"], int(m.sum())), flush=True)

    lab = "ATLAS"
    use = tgt[lab]["use"]
    ny, npt = own[lab]["n"].shape
    W = {k: [] for k in ("A", "AT", "ATU", "none")}
    parts = {k: [] for k in ("q", "pt", "gpt", "eta", "phi")}
    stats = {"T_min": 1e9, "T_max": -1e9, "U_zero": 0, "U_free_frac": 0.0, "n": 0}
    for p in fs:
        a, col = Z.read(p)
        n = a.shape[0]
        c, phi, _ = Z.cs_angles(col(16), col(17), col(18), col(19), col(20), col(21))
        mb, ptb, absyb = col(11), col(14), np.abs(col(15))
        ip, iy, _, _ = Z.binning(tab["ATLAS_regularised"], ptb, absyb)
        ci, cj = np.clip(iy, 0, ny - 1), ip
        base, H = 1.0 + c * c, Z.harmonics(c, phi)
        f_t = base.copy()
        f_o = base.copy()
        for i in use:
            f_t = f_t + tgt[lab]["A"][ci, cj, i] * H[i]
            f_o = f_o + own[lab]["A"][ci, cj, i] * H[i]
        wA = np.clip(f_t / np.clip(f_o, 1e-3, None), 0.2, 5.0)
        wA[iy < 0] = 1.0
        pt1, pt2 = col(3), col(7)
        lo, hi = np.minimum(pt1, pt2), np.maximum(pt1, pt2)
        t = t_of(rec, col(1), np.abs(col(2)))
        u = u_of(rec, lo, hi)
        stats["T_min"] = min(stats["T_min"], float(t.min()))
        stats["T_max"] = max(stats["T_max"], float(t.max()))
        stats["U_zero"] += int((u == 0).sum())
        stats["U_free_frac"] += float((u != 1.0).sum())
        stats["n"] += n
        W["A"].append(wA)
        W["AT"].append(wA * t)
        W["ATU"].append(wA * t * u)
        W["none"].append(np.ones(n))
        cat = lambda i, j: np.concatenate([a[:, i], a[:, j]])
        parts["q"].append(cat(6, 10).astype(np.int8))
        parts["pt"].append(cat(3, 7).astype(np.float32))
        parts["gpt"].append(cat(3, 7).astype(np.float64))
        parts["eta"].append(cat(4, 8).astype(np.float32))
        parts["phi"].append(cat(5, 9).astype(np.float32))
        del a, c, phi, mb, f_t, f_o, wA, t, u, pt1, pt2, lo, hi
    W = {k: np.concatenate(v) for k, v in W.items()}
    pool = {k: np.concatenate(v) for k, v in parts.items()}
    pool["n"] = int(pool["gpt"].size // 2)
    out["n_pairs"] = pool["n"]
    print("pairs %d ; T in [%.3f, %.3f] ; U zero on %d of %d pairs ; U not 1 on %.1f %% of the pool" % (
        pool["n"], stats["T_min"], stats["T_max"], stats["U_zero"], stats["n"], 100.0 * stats["U_free_frac"] / stats["n"]),
        flush=True)
    for k in W:
        out["weights"][k] = {"mean": float(W[k].mean()), "min": float(W[k].min()), "max": float(W[k].max()),
                             "zero": int((W[k] == 0.0).sum())}
        print("  %-4s mean %.4f  range %.3f to %.3f  zero %d" % (k, W[k].mean(), W[k].min(), W[k].max(),
                                                                 out["weights"][k]["zero"]), flush=True)

    def run(w):
        sums, _ = KB.model_cell_sums("Z", pool, None, None, None, 1, stride, w_override=w)
        return KB.moments(sums, "Z")

    mom = {}
    for k in ("none", "A", "AT", "ATU"):
        mom[k] = run(W[k])
        out["cells"][k] = {str(c): {kk: float(vv) for kk, vv in d.items()} for c, d in mom[k].items()}
        print("  kernel %-4s " % k + "  ".join("%d:f=%.5f m=%.4f v=%.4f" % (
            c, mom[k][c]["fw"], mom[k][c]["mean"], mom[k][c]["var"]) for c in sorted(mom[k])), flush=True)
    one = run(np.ones(pool["n"]))
    out["known"]["K2_ones_against_none"] = float(max(abs(one[c][kk] - mom["none"][c][kk])
                                                     for c in one for kk in ("fw", "mean", "var", "charge")))
    print("K2 ones against none: largest difference %.1e" % out["known"]["K2_ones_against_none"], flush=True)

    out["known"]["K3_mean_weight_ATU"] = float(W["ATU"].mean())
    out["shift"] = {}
    for k in ("A", "AT", "ATU"):
        out["shift"][k] = {}
        for c in sorted(mom[k]):
            a_, b_ = mom[k][c], mom["none"][c]
            out["shift"][k][c] = {"fw": a_["fw"] / b_["fw"] - 1.0, "dmean": a_["mean"] - b_["mean"],
                                  "dvar": a_["var"] / b_["var"] - 1.0, "dcharge": a_["charge"] - b_["charge"]}
        print("  %-4s " % k + "  ".join("%d:%+.3f%% mean%+.2fMeV var%+.2f%%" % (
            c, 100.0 * out["shift"][k][c]["fw"], 1e3 * out["shift"][k][c]["dmean"],
            100.0 * out["shift"][k][c]["dvar"]) for c in sorted(mom[k])), flush=True)
    out["shift_ATU_from_A"] = {}
    for c in sorted(mom["ATU"]):
        a_, b_ = mom["ATU"][c], mom["A"][c]
        out["shift_ATU_from_A"][c] = {"fw": a_["fw"] / b_["fw"] - 1.0, "dmean": a_["mean"] - b_["mean"],
                                      "dvar": a_["var"] / b_["var"] - 1.0, "dcharge": a_["charge"] - b_["charge"]}
    print("ATU minus A: " + "  ".join("%d: mean%+.1fMeV var%+.2f%% fw%+.3f%%" % (
        c, 1e3 * out["shift_ATU_from_A"][c]["dmean"], 100.0 * out["shift_ATU_from_A"][c]["dvar"],
        100.0 * out["shift_ATU_from_A"][c]["fw"]) for c in sorted(mom["ATU"])), flush=True)
    with open(os.path.join(HERE, "zuw.json"), "w", encoding="utf-8", newline="\n") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=1)
    print("wrote zuw.json", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
