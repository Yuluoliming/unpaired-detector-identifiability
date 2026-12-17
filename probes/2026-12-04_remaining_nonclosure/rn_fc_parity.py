# -*- coding: utf-8 -*-
"""The Z layer's model shares in the control bands come from another model than the fit's: how much does it matter?
(probe; CPU)

Label: probe; my check (Fable), no second implementation.  Sandbox numbers, not results.
A selection-parity item.  The joint fit's control rows predict  fc * N_c + k(x) * same sign, where fc is the model's
share per control bin.  For the Z the layer took fc from the pool WITHOUT weights at theta = 0 (2026-11-29), while the
fit's model is the pool with the weights A x T x U.  Measured here from rn_z_shape.npz (the weighted model at the
fit's parameters): the layer's share of the low band 60-76 GeV is higher by 11.0 %, 2.5 %, 18.7 %, 2.4 %, 15.2 %
(cells 4, 8, 9, 13, 14); the high band agrees to 0.8 %.  The J/psi layer was rebuilt on 2026-12-04 and agrees with
the weighted model to 0.1 % (low band) and 1 % (high band); it is left alone.
Test: the fit with c = s = 0 (kbase4_Vzh.json) is repeated with the Z's fc replaced by the weighted model's.
Known answer KF1: without the replacement the stored fit is reproduced (chi2 within 1e-2, the twelve within 1e-3 of
an error).
Predictions, written before the run (2026-12-04; probabilities mine):
  PF1 (0.6)  none of the eight (a, kappa, d, eps) moves by more than 0.3 of its error.
  PF2 (0.5)  the sum of squares of the five Z variance rows changes by less than 3 (it is 14.8).
  PF3 (0.6)  chi2 changes by less than 5.
First run (kept as rn_fc_parity_first_run_rows_were_indices.json): the fit's output 'rows' holds row INDICES, and I
stored and printed them as if they were residuals; PF2 was judged on index arrays and is void there.  chi2 and the
parameters of that run were right (PF1 and PF3 were judged on them: both missed).  Fixed: residuals are r[rows].
usage: python -B rn_fc_parity.py -> rn_fc_parity.json
"""
import json
import os
import sys

import numpy as np

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
TP = os.path.join(os.path.dirname(HERE), "2026-12-04_twelve_parameters_under_the_rule")
sys.path.insert(0, TP)
import fitv4 as F  # noqa: E402

NAMES = ["a_g0", "kappa_g0", "c_g0", "s_g0", "d_g0", "eps_g0", "a_g1", "kappa_g1", "c_g1", "s_g1", "d_g1", "eps_g1"]
EIGHT = [0, 1, 4, 5, 6, 7, 10, 11]
kb = F.configure_from(os.path.join(TP, "kbase4_Vzh.json"))
x0, th0, sg0 = np.array(kb["par"]), np.array(kb["theta"]), np.array(kb["sigma"][:12])
z = np.load(os.path.join(HERE, "rn_z_shape.npz"))
h, cen = z["hist_zh"], z["centres"]
lo, hi = (cen > 60) & (cen < 76), (cen > 106) & (cen < 120)
out = {"label": "probe; the Z layer's control-band model shares replaced by the weighted model's", "runs": {}}
for name in ("as_stored", "z_fc_replaced"):
    ctx = F.new_context()
    ratio = []
    if name == "z_fc_replaced":
        for i, rec in enumerate(ctx[F.RES[0]]["recs"]):
            mine = np.concatenate([h[i, lo, 0], h[i, hi, 0]]) / h[i, :, 0].sum()
            old = np.asarray(rec["fc"], float)
            assert mine.shape == old.shape
            ratio.append([float(old[:16].sum() / mine[:16].sum()), float(old[16:].sum() / mine[16:].sum())])
            rec["fc"] = mine
    o, _ = F.fit(x0, ctx=ctx)
    th, sg = np.array(o["theta"]), np.array(o["sigma"][:12])
    rr = np.asarray(o["r"], float)
    rows = {k: [float(v) for v in rr[np.asarray(o["rows"][k], int)]] for k in o["rows"]}      # o["rows"] holds row indices
    out["runs"][name] = {"chi2": float(o["chi2"]), "theta": th.tolist(), "sigma": sg.tolist(), "iters": [int(v) for v in o["iters"]],
                         "move_in_stored_errors": ((th - th0) / sg0).tolist(), "rows": rows, "layer_over_weighted_low_high": ratio,
                         "sum_squares": {k: float(np.dot(v, v)) for k, v in rows.items()}}
    print("%-14s chi2 %.4f  iters %s  moves of the eight: %s" % (name, o["chi2"], list(o["iters"]), " ".join("%+.2f" % ((th - th0) / sg0)[k] for k in EIGHT)))
    print("               Z variance rows: %s  (sum of squares %.1f);  Z mean %.1f;  J variance %.1f;  J mean %.1f"
          % (" ".join("%+.1f" % v for v in rows["Z variance"]), np.dot(rows["Z variance"], rows["Z variance"]), np.dot(rows["Z mean"], rows["Z mean"]),
             np.dot(rows["J variance"], rows["J variance"]), np.dot(rows["J mean"], rows["J mean"])), flush=True)
a, b = out["runs"]["as_stored"], out["runs"]["z_fc_replaced"]
kf1 = bool(abs(a["chi2"] - kb["chi2"]) < 1e-2 and np.max(np.abs(a["move_in_stored_errors"])) < 1e-3)
mv = np.array(b["move_in_stored_errors"])
dz = b["sum_squares"]["Z variance"] - a["sum_squares"]["Z variance"]
out["KF1"] = {"dchi2": a["chi2"] - kb["chi2"], "largest_move": float(np.max(np.abs(a["move_in_stored_errors"]))), "pass": kf1}
out["PF1"] = {"largest_move_of_the_eight": float(np.max(np.abs(mv[EIGHT]))), "which": NAMES[EIGHT[int(np.argmax(np.abs(mv[EIGHT])))]], "hit": bool(np.max(np.abs(mv[EIGHT])) <= 0.3)}
out["PF2"] = {"change_of_Z_variance_sum_of_squares": float(dz), "hit": bool(abs(dz) < 3)}
out["PF3"] = {"dchi2": b["chi2"] - a["chi2"], "hit": bool(abs(b["chi2"] - a["chi2"]) < 5)}
for k in ("KF1", "PF1", "PF2", "PF3"):
    print(k, json.dumps(out[k]))
json.dump(out, open(os.path.join(HERE, "rn_fc_parity.json"), "w", encoding="utf-8"), indent=1)
