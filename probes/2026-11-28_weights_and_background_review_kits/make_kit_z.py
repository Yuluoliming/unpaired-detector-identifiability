# -*- coding: utf-8 -*-
"""Kit of the Z weight, third version (REV17, REV18): inputs and reference answers.  Called by make_kits.py z.

Inputs written to <KIT>/z/ :
   coefficients_atlas.json          the ATLAS (regularised) block of probes/2026-11-28_z_angular_coefficients/coefficients.json
   k_same_sign_per_cell.json        the six numbers z_weights_v3.py uses (from ss_template.json)
   kernel_pairs.npz                 the model's selected pair-draws after the kernel at zero parameters, seed of
                                    z_weights_v3.py's data step (74270911): idx, pt, absy, lo, hi
The generator files are read by the second implementers from D:/otus_program_data/ZTG1-r/ directly.
Reference: the tables must come out as z_weight_recipe_v3.npz (same seed, same code); checked here.
"""
import glob
import json
import os
import sys

import numpy as np

N_FIRST = 200000


def main(KIT, HERE):
    ROOT = os.path.dirname(os.path.dirname(HERE))
    sys.path.insert(0, os.path.join(ROOT, "probes", "2026-11-28_z_weights"))
    import z_weights_v3 as V3
    Z1, Z2, GG = V3.Z1, V3.Z2, V3.GG
    out = os.path.join(KIT, "z")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        src = json.load(f)["ATLAS_regularised"]
    with open(os.path.join(out, "coefficients_atlas.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(src, f, indent=1)
    with open(os.path.join(ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["Z"]
    k_cell = np.array([sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"] for c in V3.CELLS])
    with open(os.path.join(out, "k_same_sign_per_cell.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"cells": list(V3.CELLS), "k": [repr(float(v)) for v in k_cell]}, f, indent=1)

    own, n_full = Z1.own_coefficients(src)
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))[:24]
    a = Z1.rows(files)
    A = Z1.angular(a, src, own)
    gen, pool = Z2.gen_of(a), Z1.pool_of(a)
    del a
    GG.setup()
    kp = Z2.kernel_pairs(pool, [74270911])
    np.savez(os.path.join(out, "kernel_pairs.npz"), idx=kp["idx"], pt=kp["pt"], absy=kp["absy"], lo=kp["lo"], hi=kp["hi"])
    d_os, d_ss = Z2.data_pairs("dimuon_pairs_v1"), Z2.data_pairs("dimuon_pairs_ss_v1")
    kss = k_cell[d_ss["row"]]
    hist = lambda idx, n, w=None: np.bincount(idx, weights=w, minlength=n).astype(np.float64)
    t_os, t_ss = Z1.tbin(d_os["pt"], d_os["absy"]), Z1.tbin(d_ss["pt"], d_ss["absy"])
    u_os, u_ss = Z2.ubin(d_os["lo"], d_os["hi"]), Z2.ubin(d_ss["lo"], d_ss["hi"])
    NT, NU = V3.NPT * V3.NY, V3.NU
    tgt_t, var_t = hist(t_os, NT) - hist(t_ss, NT, kss), hist(t_os, NT) + hist(t_ss, NT, kss ** 2)
    tgt_u, var_u = hist(u_os, NU) - hist(u_ss, NU, kss), hist(u_os, NU) + hist(u_ss, NU, kss ** 2)
    tb = V3.Tables3(gen, kp, A, V3.BOUNDARY)
    move = tb.fit(tgt_t, tgt_u, rounds=V3.ROUNDS)
    cl = tb.closure(tgt_t, var_t, tgt_u, var_u)
    w = tb.rows()
    rec = np.load(os.path.join(ROOT, "probes", "2026-11-28_z_weights", "z_weight_recipe_v3.npz"))
    dT, dU = float(np.max(np.abs(tb.t / rec["T"] - 1.0))), float(np.max(np.abs(tb.u - rec["U"])))
    dO = float(np.nanmax(np.abs(own - rec["own_ATLAS"])))
    ref = {"own": own, "A_first": A[:N_FIRST], "A_sum": np.array(A.sum()), "target_T": tgt_t.reshape(V3.NPT, V3.NY), "target_U": tgt_u.reshape(Z2.NLO, Z2.NHI),
           "xc": tb.xc, "yc": tb.yc, "T": tb.t, "U": tb.u.reshape(Z2.NLO, Z2.NHI),
           "closure": np.array([cl[k][0] for k in ("pair_pt", "abs_y", "softer_muon_pt", "harder_muon_pt")]), "w_first": w[:N_FIRST], "w_sum": np.array(w.sum())}
    np.savez(os.path.join(HERE, "reference_z.npz"), **ref)
    print("Z weight: rows %d, full-phase-space events %d, kernel pair-draws %d ; last move %.1e ; closure %s" % (A.size, n_full, kp["idx"].size, move, {k: [round(v[0], 3), v[1]] for k, v in cl.items()}))
    print("   against z_weight_recipe_v3.npz: T largest relative difference %.1e, U largest difference %.1e, own coefficients %.1e" % (dT, dU, dO))
    print("   data: opposite-sign %d, same-sign %d ; k per cell %s" % (d_os["pt"].size, d_ss["pt"].size, " ".join("%.6f" % v for v in k_cell)))
