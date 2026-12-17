# -*- coding: utf-8 -*-
"""Where the closed-world bias of the scale comes from: the prior's terms taken one at a time (probe).

Label: probe; my check (Fable), no second implementation.
Without noise the fit of a closed world returns the truth plus what the prior does.  At the minimum
    J^T W (y - f(x)) = P x ,  y = f(x_t)   =>   x - x_t = -H^{-1} P x_t      (H = J^T W J + P; first order in x - x_t)
and P is a sum of terms, so the bias is a sum of one vector per term:
    level   the prior on the average of E over phi, per coarse eta bin
    step    the prior on the difference of that average between neighbouring fine eta rows
    E_phi   the rest of the prior of E (its phi structure)
    O, K, L the priors of the three other fields
The question (sp_closed.json).  With the wide prior the scale comes out +0.50 posterior errors high in the two bins
with |eta| 1.2 to 1.8 and L up to 1.8 MeV above the truth; four of my six predictions missed.  My reading BEFORE this
run: it is the prior of L (0 +- 3 MeV; truth -1.36 and -2.70 MeV) carried over to the scale along their
correlation; under the old prior the narrow level term pulled the other way and hid it.

Known answers (written before the run, 2026-12-04):
  KB1  the six vectors add up to the actual bias: for each of the 48 functionals |actual - sum| is below 0.05 of its
       posterior error, under both priors (the solver's stop line is tightened to 1e-5 for this).
  KB2  the six vectors P_c x_t add up to P x_t to 1e-10 of its largest element, and the blocks of P that couple two
       different fields are exactly zero.
Predictions (2026-12-04, before the run; probability):
  PB1 (0.75) wide prior: the term L gives at least 70% of the scale's bias in bins 1 and 6 (|eta| 1.2 to 1.8), with
             the same sign.
  PB2 (0.6)  old prior: in bins 1, 2, 5, 6 (the neighbours of the truth's step at |eta| = 1.2) the term largest in
             magnitude is "step".
  PB3 (0.6)  old prior, common scale: the terms "level" and "L" have opposite signs and cancel to within 40% of the
             larger one.
  PB4 (0.7)  wide prior: the terms K and O are each below 0.05 posterior errors in every scale bin.
usage: python -B sp_bias.py   -> sp_bias.json   (NC_SMOKE=1: the small pools, wiring only)
"""
import json
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sp_prior as SP  # noqa: E402
import nt_run as R  # noqa: E402

M, ND, S2 = R.M, R.ND, R.S2
SMOKE, TAG = M.SMOKE, M.TAG
NG, NEg, NU, OFF = S2.NG, S2.NEg, S2.NU, S2.OFF
F64, DEV = S2.F64, S2.DEV
TERMS = ("level", "step", "E_phi", "O", "K", "L")
FIELDS = (("E", 0, NG), ("O", NG, 2 * NG), ("K", OFF["K"], OFF["K"] + NEg), ("L", OFF["L"], OFF["L"] + NEg))


def term_vectors(kind, P, xt):
    """P_c x_t for the six terms, as columns (NU, 6); and the checks of KB2."""
    ell = S2.ELL
    V, U = SP.row_means()
    D = V[1:] - V[:-1]
    s_level, s_step = SP.old_widths(ell) if kind == "old" else SP.rule_widths(ell)
    T = lambda a: torch.as_tensor(a, dtype=F64, device=DEV)
    U, D = T(U), T(D)
    out = torch.zeros((NU, len(TERMS)), dtype=F64, device=DEV)
    e = xt[:NG]
    out[:NG, 0] = (U.T @ (U @ e)) / s_level ** 2
    out[:NG, 1] = (D.T @ (D @ e)) / s_step ** 2
    out[:NG, 2] = P[:NG, :NG] @ e - out[:NG, 0] - out[:NG, 1]
    for k, (name, a, b) in enumerate(FIELDS[1:], start=3):
        out[a:b, k] = P[a:b, a:b] @ xt[a:b]
    full = P @ xt
    kb2 = float(torch.max(torch.abs(out.sum(dim=1) - full)) / torch.max(torch.abs(full)))
    cross = 0.0
    for i, (_, a, b) in enumerate(FIELDS):
        for _, c, d in FIELDS[i + 1:]:
            cross = max(cross, float(torch.max(torch.abs(P[a:b, c:d]))))
    return out, kb2, cross


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    out = {"label": "probe; the closed-world bias taken apart by the prior's terms", "smoke": SMOKE, "terms": list(TERMS), "names": SP.NAMES, "priors": {}}
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    for ch in (chz, chj):
        ch.point("truth")
    blocks = M.build_blocks(chz, chj)
    xt = S2.truth_vector(chz)
    M.set_model(blocks, M.MAIN, "truth")
    d0 = R.pseudo(blocks, 2, "line", None)
    A = SP.functionals()
    for kind in ("old", "wide"):
        SP.install(kind)
        x, parts, pr, H, P, n = S2.solve(blocks, d0, ND.ELL, iters=R.ITERS, tol=1e-5)
        vec, kb2, cross = term_vectors(kind, P, xt)
        sd = torch.sqrt(torch.diagonal(A @ torch.linalg.solve(H, A.T)))
        comp = -(A @ torch.linalg.solve(H, vec)) / sd[:, None]                    # (48, 6), in posterior errors
        actual = (A @ (x - xt)) / sd
        resid = actual - comp.sum(dim=1)
        n_ = lambda t: [float(v) for v in t.cpu().numpy()]
        out["priors"][kind] = {"iterations": n, "prior_term": pr, "sd": n_(sd), "actual_in_errors": n_(actual), "sum_of_terms_in_errors": n_(comp.sum(dim=1)),
                               "residual_in_errors": n_(resid), "by_term_in_errors": {t: n_(comp[:, k]) for k, t in enumerate(TERMS)},
                               "KB1_largest_residual": float(torch.max(torch.abs(resid))), "KB2_relative": kb2, "KB2_largest_cross_block_element": cross}
        log("%s prior: %d iterations, prior term %.1f, KB1 largest |actual - sum| %.4f errors, KB2 %.2e, cross blocks %.1e   (%.0f s)"
            % (kind, n, pr, float(torch.max(torch.abs(resid))), kb2, cross, time.time() - t0))
        c = comp.cpu().numpy()
        for lab, a, b in (("scale", 0, 8), ("K", 16, 24), ("L", 24, 32), ("common scale", 40, 41)):
            log("   %-12s actual %s" % (lab, R.fmt(actual.cpu().numpy()[a:b], "%+.3f")))
            for k, t in enumerate(TERMS):
                log("   %-12s %-6s %s" % ("", t, R.fmt(c[a:b, k], "%+.3f")))
        del x, H, P, vec
        torch.cuda.empty_cache()
        json.dump(out, open(os.path.join(HERE, "sp_bias%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    T = out["tests"] = {}
    o, w = out["priors"]["old"], out["priors"]["wide"]
    T["KB1"] = {"largest_residual_in_errors": {"old": o["KB1_largest_residual"], "wide": w["KB1_largest_residual"]},
                "pass": bool(max(o["KB1_largest_residual"], w["KB1_largest_residual"]) < 0.05)}
    T["KB2"] = {"relative": {"old": o["KB2_relative"], "wide": w["KB2_relative"]}, "cross": {"old": o["KB2_largest_cross_block_element"], "wide": w["KB2_largest_cross_block_element"]},
                "pass": bool(max(o["KB2_relative"], w["KB2_relative"]) < 1e-10 and o["KB2_largest_cross_block_element"] == 0.0 and w["KB2_largest_cross_block_element"] == 0.0)}
    g = lambda p, t: np.array(p["by_term_in_errors"][t])
    share = [float(g(w, "L")[b] / np.array(w["actual_in_errors"])[b]) for b in (1, 6)]
    T["PB1"] = {"share_of_term_L_in_bins_1_and_6": share, "hit": bool(min(share) >= 0.70)}
    big = [TERMS[int(np.argmax([abs(g(o, t)[b]) for t in TERMS]))] for b in (1, 2, 5, 6)]
    T["PB2"] = {"largest_term_in_bins_1_2_5_6": big, "hit": bool(all(t == "step" for t in big))}
    lv, ll = float(g(o, "level")[40]), float(g(o, "L")[40])
    T["PB3"] = {"level": lv, "L": ll, "hit": bool(lv * ll < 0 and abs(lv + ll) < 0.4 * max(abs(lv), abs(ll)))}
    ko = [float(np.max(np.abs(g(w, t)[0:8]))) for t in ("K", "O")]
    T["PB4"] = {"largest_K_and_O_terms_in_scale_bins": ko, "hit": bool(max(ko) < 0.05)}
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "sp_bias%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    log("tests: " + json.dumps(T))


if __name__ == "__main__":
    main()
