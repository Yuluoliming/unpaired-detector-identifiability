# -*- coding: utf-8 -*-
"""Probe (sandbox seeds; numbers not to be quoted): the Z weight with the same-sign stand-in corrected by what
the non-isolated pairs show.

probes/2026-11-29_z_background_isolation: in the pairs with BOTH muons not isolated (no Z to speak of), the
opposite-sign background and k x same-sign pairs agree in |y| and in the harder muon's pT, but not quite in the
pair pT (opposite-sign softer: ratio 1.1 falling to 0.9) and in the softer muon's pT (opposite-sign harder: ratio
0.8 rising to 1.2).  Here: give every same-sign pair of the window the weight  k(cell) x r(quantity), r = that
measured ratio (threshold 0.5; and 0.2 as a second reading), renormalised per cell so that the total subtracted
stays the template's, redo the tables of the third version, and project the change on the parameters.
Rule for a bin of r: used if its error is below 0.1, else r = 1 (no information, no correction).
The two ratios are measured one at a time, each integrated over the other quantity, so their product counts
part of the difference twice; "both" is therefore an upper bracket, not a best estimate.

Written before looking (2026-11-29, 01:00):
 C1  no variant moves a parameter by more than 0.32 statistical errors.  Probability 0.7.
 C2  the parameter that moves most is a or eps.  Probability 0.6.

usage: python -B z_background_stand_in_check_2.py     (GPU)
"""
import gc
import glob
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import z_weights_v3 as V  # noqa: E402

Z1, Z2, GG, C, NPT, NY, NU, PARS, CELLS = V.Z1, V.Z2, V.GG, V.C, V.NPT, V.NY, V.NU, V.PARS, V.CELLS
ISO = os.path.join(Z1.ROOT, "probes", "2026-11-29_z_background_isolation", "z_background_isolation.json")


def ratio(iso, t, name, values):
    k = iso["thresholds"][t]["kinematics"]["%s | class 2" % name]
    r, e, edges = np.array(k["ratio_per_bin"]), np.array(k["ratio_error_per_bin"]), np.array(k["edges"])
    r = np.where(np.isfinite(r) & np.isfinite(e) & (e < 0.1), r, 1.0)
    return r[np.clip(np.searchsorted(edges, values, side="right") - 1, 0, r.size - 1)], r


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    t0 = time.time()
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_z_angular_coefficients", "coefficients.json"), encoding="utf-8") as f:
        tab = json.load(f)
    with open(os.path.join(Z1.ROOT, "probes", "2026-11-28_background_unified", "ss_template.json"), encoding="utf-8") as f:
        sst = json.load(f)["data"]["Z"]
    with open(ISO, encoding="utf-8") as f:
        iso = json.load(f)
    k_cell = np.array([sst[str(c)]["share_k_linear"] / sst[str(c)]["SS_over_OS"] for c in CELLS])
    rec = np.load(os.path.join(HERE, "z_weight_recipe.npz"))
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
    variants = {"main": None, "softer muon pT, 0.5": [("0.5", "softer muon pT", "lo")], "pair pT, 0.5": [("0.5", "pair pT", "pt")],
                "both, 0.5": [("0.5", "softer muon pT", "lo"), ("0.5", "pair pT", "pt")], "both, 0.2": [("0.2", "softer muon pT", "lo"), ("0.2", "pair pT", "pt")]}
    res, weights = {"ratios_used": {}}, {}
    for name, spec in variants.items():
        r = np.ones(d_ss["row"].size)
        for t, q, key in spec or []:
            rr, table = ratio(iso, t, q, d_ss[key])
            r = r * rr
            res["ratios_used"]["%s | %s" % (q, t)] = table.tolist()
        norm = np.bincount(d_ss["row"], minlength=len(CELLS)) / np.bincount(d_ss["row"], weights=r, minlength=len(CELLS))
        kss = k_cell[d_ss["row"]] * r * norm[d_ss["row"]]
        tgt_t, tgt_u = hist(t_os, NPT * NY) - hist(t_ss, NPT * NY, kss), hist(u_os, NU) - hist(u_ss, NU, kss)
        tb = V.Tables3(gen, kp, wa, V.BOUNDARY)
        move = tb.fit(tgt_t, tgt_u, rounds=V.ROUNDS)
        weights[name] = tb.rows()
        res[name] = {"signal": float(tgt_t.sum()), "last_move": move}
        print(" %-22s signal %.0f ; last move %.1e" % (name, tgt_t.sum(), move), flush=True)
    for k, v in res["ratios_used"].items():
        print("   ratio used, %-22s: %s" % (k, " ".join("%.2f" % x for x in v)))
    del kp
    gc.collect()
    torch.cuda.empty_cache()
    proj, err, flat = V.projection()
    mS = C.indexed_model(pool, [74270922], 2)
    st = {name: flat(C.sums(mS, weights[name], None)) for name in weights}
    print("=== change of the parameters against the main one, in statistical errors ===")
    names = [n for n in variants if n != "main"]
    print("%-9s | " % "par" + " | ".join("%-20s" % n for n in names))
    sh = {n: -(proj @ (st[n] - st["main"])) / err for n in names}
    for i, p in enumerate(PARS):
        print("%-9s | " % p + " | ".join("%+20.2f" % sh[n][i] for n in names))
    res["shift_in_errors"] = {n: dict(zip(PARS, sh[n].tolist())) for n in names}
    res["seconds"] = float(time.time() - t0)
    with open(os.path.join(HERE, "z_background_stand_in_check_2.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    print("done in %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
