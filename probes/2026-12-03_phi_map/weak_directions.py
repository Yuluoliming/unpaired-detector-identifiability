# -*- coding: utf-8 -*-
"""Which directions of the per-muon map do the Z rows NOT fix?  (diagnostic of map_analyse.py, run 2)

The eight directions whose data error exceeds three times the scale ("back to the prior"): how much of each lies in
the span of "O constant in phi inside one eta bin" (the eight d-like directions: a charge-odd offset that does not
depend on phi), and in the span of "E constant in phi inside one eta bin" (removed by the offsets by construction)."""
import json, os, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import map_analyse as M

R = M.Rows()
Aw = R.white(R.Amap * M.SCALE[None, :])[0]
U, S, Vt = np.linalg.svd(Aw, full_matrices=False)
keep = S > S[0] * 1e-9
S, Vt = S[keep], Vt[keep]
order = np.argsort(S)
NB, NE, NP = M.NB, M.NE, M.NP
d_basis = np.zeros((NE, 2 * NB)); e_basis = np.zeros((NE, 2 * NB))
for ie in range(NE):
    d_basis[ie, NB + ie * NP:NB + (ie + 1) * NP] = 1 / np.sqrt(NP)
    e_basis[ie, ie * NP:(ie + 1) * NP] = 1 / np.sqrt(NP)
out = []
print("the weakest directions (data error / scale), and the share of each inside the d-like span")
for k in order[:12]:
    v = Vt[k]
    share_d = float(np.sum((d_basis @ v) ** 2)); share_e = float(np.sum((e_basis @ v) ** 2))
    out.append({"error_over_scale": float(1 / S[k]), "share_in_d_span": share_d, "share_in_E_constant_span": share_e})
    print("  error / scale %8.2f   in the span of phi-independent O per eta bin: %.3f   of phi-independent E: %.3f" % (1 / S[k], share_d, share_e))
null = Vt.shape[1] - Vt.shape[0]
print("null directions (not constrained at all): %d" % null)
json.dump({"weakest": out, "n_null": int(null)}, open(os.path.join(HERE, "weak_directions.json"), "w", encoding="utf-8"), indent=1)
