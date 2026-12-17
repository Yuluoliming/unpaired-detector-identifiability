# -*- coding: utf-8 -*-
"""World F and the kernel's own worlds: the field configuration solved on a Z block alone (probe; GPU).
DESIGN.md, part B, piece 4.  Simulation only.

Model: the chain of seed 0 (nt_model.ChainT: bare kernel, direction term on, split on), weights 1, no pass weight.
Rows of a world: CACHE/rows<TAG>/nd_data_Z_kf<world>.npz (kf_rows.py), read through nd_step2.BlockD exactly as data
rows are (window 2 sigma_68; valid phi rows and group rows by the data's rules; same-sign factor 0).
Prior: the present one (sp_prior "wide") plus the 48 unknowns of L pinned to zero (precision 1e10 added).
Solve: the two passes of the data procedure (rows at the kernel's random part, then at the first pass's solution),
Gauss-Newton with the bookkeeping of 2026-12-10 (sb_solve; valve 0.05 posterior errors at the end point).
Worlds: F ; K1..K<NREP> ; "centre": noise-free rows of the model's own chain at its truth, with world F's row weights.
Stored per world: the 216 readings of section 8.5 and their posterior errors, the chi2 of the three row classes, the
rows used, the iterations, the full step at the end point, and the slope of the fitted O's cell averages on the map's.

KB3 (chain against the engine) is checked here on the cache of seed 0 before any solve.

usage: [KF_SMOKE=1] [KF_SAMPLE=vt|all] python -B kf_run.py -> kf_run<TAG>.json, CACHE/kf_fields<TAG>.npz
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import kf_common as C  # noqa: E402

for _p in ("2026-12-10_solver_bookkeeping", "2026-12-09_field_validation_sandbox"):
    sys.path.insert(0, os.path.join(C.PROBES, _p))
import torch  # noqa: E402
import vp_worlds as VW  # noqa: E402
import sb_solve as SB  # noqa: E402

M, ND, SP = VW.M, VW.ND, VW.SP
S2 = ND.S2
T64, NU, OFF, NG, NEg = VW.T64, S2.NU, S2.OFF, S2.NG, S2.NEg
ROWS = os.path.join(C.CACHE, "rows" + C.TAG)
WI = 2
L_PIN = 1e10                                 # posterior error of L 1e-5 GeV: 2e-7 in the scale at 45 GeV


def n(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def block(ch, world):
    saved = ND.HERE
    ND.HERE = ROWS
    try:
        return VW.BlockV("Z", chain=ch, var="_kf" + world)
    finally:
        ND.HERE = saved


def kb3(ch):
    """The chain's mass against the engine's, direction term off: no field -> m_off ; the map as the field O -> m_on."""
    z = np.load(os.path.join(C.CACHE, "kf_chain%s_s0.npz" % C.TAG))
    mode = ch.mode
    ch.mode = "off"
    d0 = d1 = 0.0
    with torch.no_grad():
        for a in range(0, ch.n, S2.CHUNK):
            sl = slice(a, min(a + S2.CHUNK, ch.n))
            d0 += float(((ch.mass(None, sl) - T64(z["m_off"][sl])) ** 2).sum())
            d1 += float(((ch.mass(ch.vals_of("truth", sl), sl) - T64(z["m_on"][sl])) ** 2).sum())
    ch.mode = mode
    r0, r1 = float(np.sqrt(d0 / ch.n)), float(np.sqrt(d1 / ch.n))
    return {"rms_no_field_GeV": r0, "rms_with_the_map_GeV": r1, "pass": bool(r0 < 1e-9 and r1 < 1e-5)}


def main():
    t0 = time.time()
    log = lambda s: print(s, flush=True)
    SB.install_gn(VW)
    jpath = os.path.join(HERE, "kf_run%s.json" % C.TAG)
    out = {"label": "probe; world F (full simulation) and the kernel's own worlds, Z block alone; simulation only", "sample": C.SAMPLE, "smoke": C.SMOKE,
           "window": ND.WNAME[WI], "L_pinned_with_precision": L_PIN, "valve": SB.VALVE, "tests": {}, "worlds": {}}
    dump = lambda: json.dump(out, open(jpath, "w", encoding="utf-8"), indent=1)

    maps = M.load_map()
    ch = M.ChainT(os.path.join(C.CACHE, "kf_chain%s_s0.npz" % C.TAG), maps, M.MAIN, True)
    out["tests"]["KB3"] = kb3(ch)
    log("KB3: " + json.dumps(out["tests"]["KB3"]))
    if not out["tests"]["KB3"]["pass"]:
        dump()
        raise SystemExit("KB3 did not pass: no solve")
    ch.mode = M.MAIN
    ch.set_split(True)
    ch.point(None)
    SP.install("wide")
    P = S2.prior(ND.ELL)
    iL = torch.arange(OFF["L"], OFF["L"] + NEg, device=P.device)
    P[iL, iL] += L_PIN
    A = SB.readings216()
    zero = torch.zeros(NU, dtype=P.dtype, device=P.device)
    x_map = S2.truth_vector(ch)
    a_map = (A @ x_map).cpu().numpy()
    cen = lambda v: (np.asarray(v)[120:216].reshape(8, 12) - np.asarray(v)[120:216].reshape(8, 12).mean(axis=1, keepdims=True)).reshape(-1)
    slope = lambda v: float(cen(v) @ cen(a_map) / (cen(a_map) @ cen(a_map)))
    out["map_readings"] = n(a_map)
    fields = {}

    def solve(B, data, label):
        t1 = time.time()
        blocks = [B]
        SB.RECORDS[:] = []
        M.set_model(blocks, M.MAIN, None)
        xa, _, _, n1, _ = VW.gn(blocks, data, P, zero)
        M.set_model(blocks, M.MAIN, xa)
        x0, parts, pr, n2, step = VW.gn(blocks, data, P, xa)
        del xa
        H, jac = VW.normal(blocks, data, x0, P)
        del jac
        chol = torch.linalg.cholesky(H)
        del H
        sd = torch.sqrt(torch.diagonal(A @ torch.cholesky_solve(A.T.contiguous(), chol)))
        del chol
        recs, SB.RECORDS[:] = list(SB.RECORDS), []
        ends = [r["end_point"]["full_step_in_posterior_errors"] for r in recs if "end_point" in r]
        est = n(A @ x0)
        w = {"est": est, "sd": n(sd), "chi2": parts[0], "prior_term": pr, "iterations": [n1, n2], "last_step": step,
             "phi_rows": int(B.nrow), "groups": int(B.G), "group_rows_used": int(data[0]["info"]["groups_used"]),
             "pairs_in_window": float(data[0]["info"]["pairs_in_window"]),
             "full_step_at_the_end_points": ends, "usable": bool(ends and max(ends) < SB.VALVE), "slope_of_O_on_the_map": slope(est)}
        log("   %-7s %d + %d iterations ; phi rows %d in %d groups, group rows %d ; chi2 %s ; common scale %+.4e ; K inner %+.4f outer %+.4f ; O slope %.3f ; end step %s   (%.0f s)"
            % (label, n1, n2, B.nrow, B.G, w["group_rows_used"], " ".join("%.1f" % v for v in parts[0]), float(np.mean(est[0:8])),
               float(np.mean(est[10:14])), float(np.mean(est[8:10] + est[14:16])), w["slope_of_O_on_the_map"],
               ("%.4f" % max(ends)) if ends else "none", time.time() - t1))
        fields[label] = x0.cpu().numpy()
        del x0
        torch.cuda.empty_cache()
        return w

    worlds = ["F"] + ["K%d" % r for r in range(1, C.NREP + 1)]
    BF = None
    for wname in worlds:
        ch.point(None)
        B = block(ch, wname)
        out["worlds"][wname] = solve(B, [B.data(WI, kss=0.0)], wname)
        dump()
        if wname == "F":
            BF = B
        else:
            del B
    # the expected centre: noise-free rows of the model's own chain at its truth (the map), world F's weights and rows
    BF.truth_x = None
    M.set_model([BF], M.MAIN, "truth")
    d0 = VW.clean_rows([BF], False)
    out["worlds"]["centre"] = solve(BF, d0, "centre")
    out["wall_s"] = time.time() - t0
    dump()
    np.savez(os.path.join(C.CACHE, "kf_fields%s.npz" % C.TAG), **fields)
    log("done   (%.0f s)" % (time.time() - t0))


if __name__ == "__main__":
    main()
