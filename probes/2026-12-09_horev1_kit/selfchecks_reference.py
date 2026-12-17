# -*- coding: utf-8 -*-
"""Runs the 'self-checks without reference numbers' of SPEC.md section 8 on the EXISTING code, to see what an implementer should observe.
usage: python -B selfchecks_reference.py  -> selfchecks_reference.json"""
import json, os, sys, time
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import horev1_configs as C
sys.path.insert(0, C.NI_DIR)
import ni_fit as NF
HF, H = NF.HF, NF.H
files = {"ni": np.load(os.path.join(C.PAYLOAD, "inputs", "ni_data.npz")), "gi": np.load(os.path.join(C.PAYLOAD, "inputs", "gi_data.npz"))}
def load_model(line):
    z = np.load(os.path.join(C.PAYLOAD, "inputs", "templates_%s.npz" % line))
    return {"cells": [int(c) for c in z["cells"]], "h": {str(v): z[str(v)] for v in z["variants"]}}
M = {l: load_model(l) for l in ("Jpsi", "psi2S", "Y1S", "Y2S", "Y3S", "Z")}
out = {"S1_template_unit_area_and_identity_morph": {}, "S3_noise_free_recovery": [], "S2_same_inputs_same_numbers": {}, "S4_pt_weight_proportionality": {}, "S5_normal_equations": {}}
res = json.load(open(os.path.join(HERE, "reference_results.json")))
# S2: A3/N vs B1/N and A4/N vs B2/N
for a, b, v in (("A3", "B1", "N"), ("A4", "B2", "N")):
    ra, rb = res["configurations"][a]["variants"][v]["cells"], res["configurations"][b]["variants"][v]["cells"]
    out["S2_same_inputs_same_numbers"][a + "/" + b] = max(max(abs(ra[k][q] - rb[k][q]) for q in ("delta1e4", "s", "chi2", "fixed_chi2")) for k in ra)
cfg = {c[0]: c for c in C.CONFIGS}
# S1, S3 on selected cells
for cid, v, cell, d0, s0 in (("A1", "N", 2, 5.0, 1.03), ("A1", "B", 18, -8.0, 0.97), ("A3", "N", 4, 3.0, 1.01), ("A3", "N", 14, -12.0, 1.04), ("A4", "N", 3, 6.0, 1.02), ("A2", "N", 7, 4.0, 1.05)):
    _, name, reg, (fk, ok, sk), wt, ref, vs, _, _ = cfg[cid]
    B = NF.build(reg, vs, wt, ref, files[fk][ok], files[fk][sk], M)
    dd = B["cells"][cell]
    fe, de, x, poles = B["fe"], B["de"], B["x"], dd["poles"]
    T, T2 = dd["T"][v], dd["T2"][v]
    area = T.sum(axis=1)
    ident = max(float(np.abs(HF.morph(fe, T[l], poles[l], 0.0, 1.0, de) - HF.rebin(T[l:l + 1])[0]).max() / HF.rebin(T[l:l + 1])[0].max()) for l in range(T.shape[0]))
    out["S1_template_unit_area_and_identity_morph"]["%s/%s/%d" % (cid, v, cell)] = {"max_abs_area_minus_1": float(np.abs(area - 1).max()), "identity_morph_max_rel": ident}
    f0 = HF.fit_fixed(dd["os"], dd["ss"], fe, T, T2, poles, de, x)
    L = T.shape[0]
    tm = np.vstack([HF.morph(fe, T[l], poles[l], d0 * 1e-4, s0, de) for l in range(L)])
    pseudo = tm.T @ f0["p"][:L] + (f0["p"][L] + f0["p"][L + 1] * x) * dd["ss"]
    r = HF.closure(pseudo, dd["ss"], fe, T, T2, poles, de, x)
    out["S3_noise_free_recovery"].append({"cell": "%s/%s/%d" % (cid, v, cell), "true": [d0, s0], "found": [r["delta1e4"], r["s"]], "chi2": r["chi2"], "err": [r["err_delta1e4"], r["err_s"]]})
    # S5: normal equations of the weighted fit: A^T (y - A p) ~ 0
    sw = 1.0 / np.sqrt(f0["var"]); cols = np.vstack([HF.morph(fe, T[l], poles[l], 0.0, 1.0, de) for l in range(L)] + [dd["ss"], dd["ss"] * x])
    # (the fit_fixed p comes from the pass-1 variance; recompute with that variance for the check)
    v1 = np.maximum(dd["os"], 1.0)
    p1, mu1 = HF.solve(dd["os"], dd["ss"], cols[:L], v1, x)
    A = (cols * (1 / np.sqrt(v1))).T
    g = A.T @ ((dd["os"] - mu1) / np.sqrt(v1))
    out["S5_normal_equations"]["%s/%s/%d" % (cid, v, cell)] = float(np.abs(g).max() / (np.abs(A.T @ (dd["os"] / np.sqrt(v1))).max()))
# S4: weights of A4 N: fw[l]*mod proportional to sig in the last iteration is by construction; report the sum rule instead: window-normalised weighted model pT distribution
M2 = M
B = NF.build("Ups", ["N"], True, "N", files["gi"]["Ups_os_all"], files["gi"]["Ups_ss_all"], M2)
for c, d in B["cells"].items():
    out["S4_pt_weight_proportionality"][str(c)] = {l: [float(w) for w in d["fw"][l]] for l in d["fw"]} if c == 3 else "see cell 3 only"
json.dump(out, open(os.path.join(HERE, "selfchecks_reference.json"), "w"), indent=1, default=float)
for k, v in out.items():
    if k != "S4_pt_weight_proportionality": print(k, json.dumps(v, default=float)[:1500])
