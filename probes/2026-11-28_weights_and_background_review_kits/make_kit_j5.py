# -*- coding: utf-8 -*-
"""Kit of the J/psi weight, fifth version (REV21 DeepSeek, REV22 Sonnet): inputs, reference answers, the text.

Fifth version = fourth version with the data's side changed (decision of Ziqing, 2026-11-28): half of the
window's background from each sideband; the opening angle of the sideband pairs scaled by the mass with the
quantile rule.  See probes/2026-11-28_jpsi_weights/jpsi_weights_v5.py.

Inputs (D:/otus_program_data/weights_background_review_kit/):
   j/model_rows.npz               unchanged, of the fourth version's kit
   j5/data_rows.npz               opposite-sign pairs of the eight cells: six kinematic columns, mass, cell, region
   j5/same_sign_window.npz        same-sign pairs of the window, eight cells: cell, mass
   j5/background_per_cell.json    B per cell
The reference answers are computed HERE from these files alone and must equal jpsi_weight_recipe_v5.npz.
Not covered: reading the gun files, the kinematics and the selection of the data pairs, how B is obtained, the
kernel.

usage: python -B make_kit_j5.py export | text | hashes
"""
import hashlib
import io
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
KIT = "D:/otus_program_data/weights_background_review_kit"
OUT = KIT + "/j5"
TB = os.path.join(ROOT, "task_book")
sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"))
DATA_KEYS = ("mu_lo", "mu_hi", "pt", "absy", "dphi", "abs_eta_hi")
N_FIRST = 200000


def sha256(path, norm=False):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        if norm:
            h.update(f.read().replace(b"\r\n", b"\n"))
        else:
            for blk in iter(lambda: f.read(4 << 20), b""):
                h.update(blk)
    return h.hexdigest()


def export():
    import jpsi_weights_v5 as V5
    A, V4, W1, W2, J_CELLS = V5.A, V5.V4, V5.W1, V5.W2, V5.J_CELLS
    os.makedirs(OUT, exist_ok=True)
    rec = np.load(os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz"))
    OS, SS = A.load_regions_with_mass("dimuon_pairs_v1"), A.load_regions_with_mass("dimuon_pairs_ss_v1")
    k = np.isin(OS["cell"], J_CELLS)
    np.savez(os.path.join(OUT, "data_rows.npz"), cell=OS["cell"][k].astype(np.int64), region=OS["region"][k].astype(np.int64), mass=OS["m"][k].astype(np.float64),
             **{key: OS[key][k].astype(np.float64) for key in DATA_KEYS})
    s = np.isin(SS["cell"], J_CELLS) & (SS["region"] == 0)
    np.savez(os.path.join(OUT, "same_sign_window.npz"), cell=SS["cell"][s].astype(np.int64), mass=SS["m"][s].astype(np.float64))
    with open(os.path.join(OUT, "background_per_cell.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cells": [int(c) for c in rec["cells"]], "B": [repr(float(v)) for v in rec["B_per_cell"]]}, f, indent=1)
    del OS, SS

    # the reference, from the exported files only
    with np.load(os.path.join(KIT, "j", "model_rows.npz")) as z:
        M = {key: z[key].astype(np.float64) for key in z.files}
    with np.load(os.path.join(OUT, "data_rows.npz")) as z:
        X = {key: z[key] for key in z.files}
    X["m"] = X.pop("mass")
    with np.load(os.path.join(OUT, "same_sign_window.npz")) as z:
        ssw = {"cell": z["cell"], "m": z["mass"]}
    with open(os.path.join(OUT, "background_per_cell.json"), encoding="utf-8") as f:
        bj = json.load(f)
    B = {int(c): float(v) for c, v in zip(bj["cells"], bj["B"])}
    DD, a_lo, a_hi = V5.data_set(X, ssw, B)
    b = (M["pt_pre"] / 30.0) ** 4
    S5, Y = V4.S5, V4.Y7
    agg_all = S5.aggregate(M, b, Y)
    kc = (S5.E_LO[agg_all["ilo"]] >= 8.5 - 1e-9) & (S5.E_HI[agg_all["ihi"]] >= 13.5 - 1e-9)
    r = S5.fit({key: v[kc] for key, v in agg_all.items()}, S5.data_hists(DD, (DD["mu_lo"] >= 8.5) & (DD["mu_hi"] >= 13.5), Y), 14.0, 20.0, Y)
    m8 = W1.above(M)
    w0 = np.zeros(M["mass"].size)
    w0[m8] = S5.row_weights(W1.sub(M, m8), b[m8], r)
    yc = V4.nodes(M, w0, Y)
    w0[m8] = V4.s_rows(W1.sub(M, m8), b[m8], r, yc)
    w, t1, t2, rounds, move, lost = W2.rake(DD, M, w0, True, rounds=V4.ROUNDS)
    n1 = [len(e) - 1 for _, e in V4.F.S3]
    ref = {"par": r["par"], "e1": r["e1"], "e2": r["e2"], "fit_passes": np.array(float(r["iterations"])), "yc": yc, "T1": t1.reshape(n1),
           "T2": t2.reshape(len(W2.E_D) - 1, len(W2.E_H) - 1), "rake_rounds": np.array(float(rounds)), "w0_sum": np.array(w0.sum()), "w_first": w[:N_FIRST], "w_sum": np.array(w.sum()),
           "a_low": np.array([a_lo[c] for c in bj["cells"]]), "a_high": np.array([a_hi[c] for c in bj["cells"]]), "dphi_s_first": DD["dphi"][:N_FIRST],
           "data_sum": np.array(DD["w"][W1.above(DD)].sum())}
    np.savez(os.path.join(HERE, "reference_j5.npz"), **ref)
    d = {"par": float(np.max(np.abs(r["par"] - rec["par"]))), "T1": float(np.max(np.abs(t1 - rec["T1"]))), "T2": float(np.max(np.abs(t2 - rec["T2"]))),
         "yc": float(np.max(np.abs(yc - rec["y_nodes"]))), "w_first": float(np.max(np.abs(w[:N_FIRST] - rec["check_weights_first_rows"]))),
         "a_low": float(np.max(np.abs(ref["a_low"] - rec["a_low"]))), "a_high": float(np.max(np.abs(ref["a_high"] - rec["a_high"])))}
    print("J/psi weight v5: %d rows, %d data rows, %d same-sign window rows ; fit passes %d, rake rounds %d, last move %.1e ; data sum %.6f" % (
        M["mass"].size, DD["w"].size, ssw["m"].size, r["iterations"], rounds, move, ref["data_sum"]))
    print("   reference arrays: %d : %s" % (len(ref), " ; ".join("%s %s" % (key, np.shape(v)) for key, v in ref.items())))
    print("   against jpsi_weight_recipe_v5.npz, largest differences: " + " ; ".join("%s %.1e" % kv for kv in d.items()))
    print("   ties in the mass among the sideband pairs of one cell and region: %d" % sum(
        int(X["m"][(X["cell"] == c) & (X["region"] == g)].size - np.unique(X["m"][(X["cell"] == c) & (X["region"] == g)]).size) for c in B for g in (-1, 1)))


NEW_2 = r"""### 2.2 `KIT\j5\data_rows.npz` — the data

Arrays of equal length, one entry per pair (opposite-sign pairs): `mu_lo`, `mu_hi`, `pt`, `absy`, `dphi`,
`abs_eta_hi` as above (measured), `mass` (the pair's mass), all float64; `cell` (integer); `region` (integer:
0 = the pair's mass is in the window; -1 = in the low sideband; +1 = in the high sideband).

### 2.3 `KIT\j5\same_sign_window.npz`

`cell` (integer) and `mass` (float64), one entry per same-sign pair whose mass is in the window. Used only for
the target masses of section 2.5.

### 2.4 `KIT\j5\background_per_cell.json`

`cells` (eight integers) and `B` (text with full precision; one number per cell, in the order of `cells`): the
number of background pairs in the window of that cell.

### 2.5 The weight `v` and the angle `dphi_s` of a data pair

Per cell `c` of `cells`: `n_low(c)`, `n_high(c)` = the number of data pairs of that cell that are above the
steps (section 4) and have `region` -1, respectively +1. Then

    a_low(c) = 0.5 * B(c) / n_low(c)        a_high(c) = 0.5 * B(c) / n_high(c)

The weight `v` of a data pair is `+1` if `region` is 0; `-a_low(cell)` if `region` is -1; `-a_high(cell)` if
`region` is +1. (Every pair's cell is one of the eight.)

The opening angle of a data pair that is used EVERYWHERE below is `dphi_s`:

- `region` 0: `dphi_s = dphi`;
- `region` -1 or +1: `dphi_s = dphi * t / mass`, with a target mass `t` found per cell and per sideband:
  take ALL data pairs of that cell and that `region` (no condition on the muon pT), `n` of them. Order them by
  `mass`, ascending; equal masses keep the order they have in the file (a stable sort). The pair at position
  `r` (0 .. n-1) of that order gets `q = (r + 0.5) / n`. Let `p[0..N-1]` be the masses of the same-sign pairs
  (section 2.3) of that cell, sorted ascending, and `qp[j] = (j + 0.5) / N`. Then `t` is the piecewise-linear
  interpolation of the points `(qp[j], p[j])` at `q`, constant beyond the first and the last point
  (`numpy.interp(q, qp, p)`).

"Sum of the data" below always means the sum of `v`; "variance" means the sum of `v^2`.

"""

NEW_8_ROWS = """| `w_sum` | scalar | sum of `w` over all rows |
| `a_low`, `a_high` | 8, 8 | the factors of section 2.5, in the order of `cells` |
| `dphi_s_first` | 200000 | `dphi_s` of the first 200000 data pairs |
| `data_sum` | scalar | sum of `v` over the data pairs above the steps |
"""

NEW_9 = """4. the target mass of section 2.5: with made-up masses, if the same-sign masses of a cell are a sideband's own
   masses plus a constant (same number of pairs), every pair's target is its own mass plus that constant; and
   with repeated masses the result does not depend on anything but the order in the file.
"""


def text():
    """The text for the implementers, from the fourth version's (the differences are the fifth version's)."""
    src = io.open(os.path.join(TB, "REV20_payload", "README_FOR_THE_SECOND_IMPLEMENTER.md"), encoding="utf-8").read().replace("\r\n", "\n")

    def swap(s, old, new):
        assert s.count(old) == 1, (s.count(old), old[:60])
        return s.replace(old, new)

    t = swap(src, r"`KIT` is `D:\otus_program_data\weights_background_review_kit\j`.", r"`KIT` is `D:\otus_program_data\weights_background_review_kit`.")
    t = swap(t, r"### 2.1 `KIT\model_rows.npz`", r"### 2.1 `KIT\j\model_rows.npz`")
    i, j = t.index("### 2.2 "), t.index("## 3. Bins")
    t = t[:i] + NEW_2 + t[j:]
    t = swap(t, "- `T1` and `T2` are two tables adjusted by turns until the weighted model agrees with the data (section 7).\n",
             "- `T1` and `T2` are two tables adjusted by turns until the weighted model agrees with the data (section 7).\n\n"
             "The data are pairs of a mass window minus a share of the pairs of two sidebands; how a data pair is weighted and\n"
             "how the opening angle of a sideband pair is carried to the window's mass is section 2.5.\n")
    t = swap(t, "4. `change = max( max |ln u1| , max |ln u2| , max |step| )` (the step before the factor 0.7). Stop when `change < 1e-6`.",
             "4. `change = max( max |ln u1| , max |ln u2| , max |step| )`, where `u1`, `u2` run over the FREE `e1`, `e2` only\n"
             "   (the step before the factor 0.7). Stop when `change < 1e-6`.")
    t = swap(t, "  For the rows these are the row's own (generator-level) `mu_lo`, `mu_hi`, `absy`, `dphi`, `abs_eta_hi`.",
             "  For the rows these are the row's own (generator-level) `mu_lo`, `mu_hi`, `absy`, `dphi`, `abs_eta_hi`.\n"
             "  For the data pairs the angle is `dphi_s` of section 2.5.")
    t = swap(t, "exactly these eleven arrays", "exactly these fifteen arrays")
    t = swap(t, "| `w_sum` | scalar | sum of `w` over all rows |\n", NEW_8_ROWS)
    t = swap(t, "\n## 10. Where this text is not enough", NEW_9 + "\n## 10. Where this text is not enough")
    names = ["par", "e1", "e2", "fit_passes", "yc", "T1", "T2", "rake_rounds", "w0_sum", "w_first", "w_sum", "a_low", "a_high", "dphi_s_first", "data_sum"]
    ref_path = os.path.join(HERE, "reference_j5.npz")
    if os.path.exists(ref_path):
        assert sorted(np.load(ref_path).files) == sorted(names), "the reference does not have the fifteen arrays of the text"
    for pl in ("REV21_payload", "REV22_payload"):
        os.makedirs(os.path.join(TB, pl), exist_ok=True)
        io.open(os.path.join(TB, pl, "README_FOR_THE_SECOND_IMPLEMENTER.md"), "w", encoding="utf-8", newline="\n").write(t)
    print("text written: %d lines, %d arrays named" % (t.count("\n"), len(names)))


def hashes():
    files = [KIT + "/j/model_rows.npz"] + [OUT + "/" + n for n in ("background_per_cell.json", "data_rows.npz", "same_sign_window.npz")]
    lines = ["%s  %s" % (sha256(p), os.path.relpath(p, KIT).replace("\\", "/")) for p in files]
    for pl in ("REV21_payload", "REV22_payload"):
        with open(os.path.join(TB, pl, "inputs_sha256.txt"), "w", encoding="utf-8", newline="\n") as f:
            f.write("\n".join(lines) + "\n")
        print(pl, "inputs_sha256.txt", sha256(os.path.join(TB, pl, "inputs_sha256.txt"), True), "README", sha256(os.path.join(TB, pl, "README_FOR_THE_SECOND_IMPLEMENTER.md"), True))
    print("\n".join(lines))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    {"export": export, "text": text, "hashes": hashes}[sys.argv[1]]()
