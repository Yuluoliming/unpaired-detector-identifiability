# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): how much the Z weight depends on what stands for the
kinematics of the background under the Z peak.

Ziqing, 2026-11-28, after the J/psi sidebands were measured: "and what about the Z?"

The Z does not use sidebands.  Its data signal is  opposite-sign pairs of the window (81-101) minus k x same-sign
pairs of the SAME window, k per cell from the same-sign template.  So there is no interpolation in the mass; the
weak point is another one: the same-sign pairs stand for a background that is k = 1.4 to 2.4 times as large as
they are, and the part they do not contain (pairs that are truly opposite-sign: top pairs, tau pairs, two W)
need not be spread like them in the pair pT, |y| and the two muon pT.
(The Z's sidebands cannot be used the J/psi way: 44 to 87% of the opposite-sign pairs in 60-76 and 106-120 are
Z/gamma* signal, against 3 to 10% for the J/psi.)

No second stand-in is at hand, so the reading is a bracket: redo the tables of the third version (ATLAS,
boundary 30) with the subtraction switched off (k x 0) and doubled (k x 2), and project the change of the
statistics on the twelve parameters, in statistical errors.  "Off against main" is the size of the whole
subtraction; a wrong stand-in costs some fraction of it.

Known answer of this script: the main variant must reproduce z_weight_recipe_v3.npz (same seeds).

Written before looking (2026-11-28, 21:25):
 B1  switching the subtraction off moves no parameter by more than 1 statistical error.  Probability 0.6.
 B2  it moves at least one parameter by more than 0.32.  Probability 0.6.
 B3  doubled and off are mirror images within 30% for the parameter that moves most.  Probability 0.8.

usage: python -B z_background_stand_in_check.py     (GPU)
"""
import gc
import json
import os
import sys
import time
import glob

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import z_weights_v3 as V  # noqa: E402

Z1, Z2, GG, C, NPT, NY, NU, PARS, CELLS = V.Z1, V.Z2, V.GG, V.C, V.NPT, V.NY, V.NU, V.PARS, V.CELLS


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["Z"]
    k_cell = np.array([sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"] for c in CELLS])
    rec, rec3 = np.load(os.path.join(HERE, "z_weight_recipe.npz")), np.load(os.path.join(HERE, "z_weight_recipe_v3.npz"))
    files = sorted(glob.glob(os.path.join(Z1.DATA, "part_*.bin")))
    a = Z1.rows(files[:24])
    wa = Z1.angular(a, tab["ATLAS_regularised"], rec["own_ATLAS"])
    gen, pool = Z2.gen_of(a), Z1.pool_of(a)
    del a
    GG.setup()
    kp = Z2.kernel_pairs(pool, [74270911])
    d_os, d_ss = Z2.data_pairs("dimuon_pairs_v1"), Z2.data_pairs("dimuon_pairs_ss_v1")
    hist = lambda idx, n, w=None: np.bincount(idx, weights=w, minlength=n).astype(np.float64)
    t_os, t_ss = Z1.tbin(d_os["pt"], d_os["absy"]), Z1.tbin(d_ss["pt"], d_ss["absy"])
    u_os, u_ss = Z2.ubin(d_os["lo"], d_os["hi"]), Z2.ubin(d_ss["lo"], d_ss["hi"])
    res, weights = {"k_per_cell": k_cell.tolist(), "background_share_of_the_window": [sst[str(c)]["share_k_linear"] for c in CELLS]}, {}
    # how differently the same-sign pairs are spread (means), for the record
    res["means"] = {"opposite-sign": {k: float(d_os[k].mean()) for k in ("pt", "absy", "lo", "hi")}, "same-sign": {k: float(d_ss[k].mean()) for k in ("pt", "absy", "lo", "hi")}}
    print("means (pair pT, |y|, softer muon pT, harder muon pT): opposite-sign %s ; same-sign %s" % (
        " ".join("%.2f" % res["means"]["opposite-sign"][k] for k in ("pt", "absy", "lo", "hi")), " ".join("%.2f" % res["means"]["same-sign"][k] for k in ("pt", "absy", "lo", "hi"))))
    for name, s in (("main", 1.0), ("subtraction off", 0.0), ("subtraction doubled", 2.0)):
        kss = s * k_cell[d_ss["row"]]
        tgt_t, tgt_u = hist(t_os, NPT * NY) - hist(t_ss, NPT * NY, kss), hist(u_os, NU) - hist(u_ss, NU, kss)
        tb = V.Tables3(gen, kp, wa, V.BOUNDARY)
        move = tb.fit(tgt_t, tgt_u, rounds=V.ROUNDS)
        weights[name] = tb.rows()
        res[name] = {"signal": float(tgt_t.sum()), "last_move": move, "T_min_max": [float(tb.t.min()), float(tb.t.max())]}
        print(" %-20s signal %.0f ; last move %.1e ; T between %.3f and %.3f" % (name, tgt_t.sum(), move, tb.t.min(), tb.t.max()), flush=True)
        if name == "main":
            res["main_against_the_recipe"] = [float(np.max(np.abs(tb.t - rec3["T"]))), float(np.max(np.abs(tb.u - rec3["U"])))]
            print("   main against z_weight_recipe_v3.npz: largest difference of T %.1e, of U %.1e" % tuple(res["main_against_the_recipe"]))
    del kp
    gc.collect()
    torch.cuda.empty_cache()
    proj, err, flat = V.projection()
    mS = C.indexed_model(pool, [74270922], 2)
    st = {name: flat(C.sums(mS, weights[name], None)) for name in weights}
    off = -(proj @ (st["subtraction off"] - st["main"])) / err
    dbl = -(proj @ (st["subtraction doubled"] - st["main"])) / err
    print("=== change of the parameters against the main one, in statistical errors ===")
    print("%-9s | %-16s | %-16s" % ("par", "subtraction off", "doubled"))
    for i, p in enumerate(PARS):
        print("%-9s | %+16.2f | %+16.2f" % (p, off[i], dbl[i]))
    res["off_minus_main"], res["doubled_minus_main"] = dict(zip(PARS, off.tolist())), dict(zip(PARS, dbl.tolist()))
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "z_background_stand_in_check.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
