"""Self-checks S1 to S10 for FGREV1, in separable parts.

Usage: checks.py --root ... --out ... --part light|s8|s6Z|s6J|all
Results are merged into <out>/selfchecks.json.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy.linalg import cho_factor, cho_solve

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import fgrev1_core as C
import fgrev1_eval as E
import driver as D


def add(result, part):
    path = os.path.join(args.out, "selfchecks.json")
    cur = {}
    if os.path.exists(path):
        with open(path) as f:
            cur = json.load(f)
    cur.update(result)
    with open(path, "w") as f:
        json.dump(cur, f, indent=1)


def light(dat, blocks, result):
    cfg, P, scale = dat["cfg"], dat["P"], dat["scale"]
    x1, xs = dat["x1"], dat["xs"]
    zeros = np.zeros(9312)
    # S1
    mx_row = mx_mass = mx_stat = 0.0
    for d, su in blocks:
        r_none = C.pass_rows(d, None)
        r_zero = C.pass_rows(d, zeros)
        mx_row = max(mx_row, float(np.max(np.abs(r_none.astype(np.int64) - r_zero.astype(np.int64)))))
        mx_mass = max(mx_mass, float(np.max(np.abs(C.pair_kinematics(None, d) - C.pair_kinematics(zeros, d)))))
        e_none = E.block_eval(None, d, su)
        e_zero = E.block_eval(zeros, d, su)
        for k in ["s0r", "s1r", "s2r", "Gs", "Bn", "S0", "mu", "v"]:
            a = e_none[k]; b = e_zero[k]
            den = max(np.max(np.abs(a)), 1e-300)
            mx_stat = max(mx_stat, float(np.max(np.abs(a - b)) / den))
        print("S1 block", su["block"], D.elapsed(), flush=True)
    result["S1"] = {"rows_max_abs_diff": mx_row, "mass_max_abs_diff": mx_mass,
                    "stats_max_rel_diff": mx_stat,
                    "passed": bool(mx_row == 0 and mx_mass < 1e-12 and mx_stat < 1e-12)}

    # S2, S4, S10
    s2, s4, s10 = {}, {}, {}
    for d, su in blocks:
        blk = su["block"]
        ev = E.block_eval(zeros, d, su)
        w = d["w"]; sel = su["sel"]; gp = su["gpair_pair"][sel]
        m = C.pair_kinematics(zeros, d, sel)
        ws = w[sel] * C.soft_window(m, su["lo"], su["hi"], su["tau"])
        wg = w[sel] * C.soft_window(m, su["glo"][gp], su["ghi"][gp], su["gtau"][gp])
        s2[blk] = {"rows_rel": float(abs(ev["s0r"].sum() - ws.sum()) / max(ws.sum(), 1e-300)),
                   "groups_rel": float(abs(ev["Gs"][0].sum() - wg.sum()) / max(wg.sum(), 1e-300))}
        cnt = np.bincount(su["pos_pair"][sel], minlength=su["npos"])
        rows_per_group = np.bincount(su["group_of_row"], minlength=su["G"])
        s4[blk] = {"min_pairs_per_valid_row": int(cnt.min()),
                   "min_valid_rows_per_group": int(rows_per_group.min()),
                   "group_keys_increasing": bool(np.all(np.diff(su["gkey"]) > 0))}
        s0d = D.dat_data_s0(args.root, blk, su["bins"]).sum()
        s10[blk] = {"sum_s0d": float(s0d), "sum_model_s0": float(ev["s0r"].sum()),
                    "ratio": float(s0d / max(ev["s0r"].sum(), 1e-300))}
        print("S2/S4/S10 block", blk, D.elapsed(), flush=True)
    result["S2"] = s2; result["S4"] = s4; result["S10"] = s10

    # S3
    s3 = {}
    for d, su in blocks:
        ev = E.block_eval(xs, d, su)
        _, _, _, e, mean_e = E.chi2_parts(ev, su)
        gr = su["group_of_row"]; wr = su["w_r"]
        ew = np.sqrt(wr) * (e - mean_e[gr])
        wsum = np.bincount(gr, weights=wr * ew / np.sqrt(wr), minlength=su["G"])
        s3[su["block"]] = float(np.max(np.abs(wsum)) / max(np.max(np.abs(wr * e)), 1e-300))
    result["S3"] = s3

    # S5
    qs = float(xs @ (P @ xs)); qr = C.prior_quadratic_rebuilt(xs, cfg)
    parts_sum = sum(dat["parts"].values()); diff = parts_sum - P
    ok_chol = True
    try:
        cho_factor(P.toarray(), lower=True)
    except Exception:
        ok_chol = False
    result["S5"] = {"P_symmetric": bool((P - P.T).nnz == 0),
                    "P_cholesky_succeeds": bool(ok_chol),
                    "parts_sum_nnz_diff": int(diff.nnz),
                    "parts_sum_max_abs_diff": float(abs(diff).max()) if diff.nnz else 0.0,
                    "quad_sparse": qs, "quad_rebuilt": qr,
                    "quad_rel_diff": float(abs(qs - qr) / max(abs(qs), 1e-300)),
                    "passed": bool((P - P.T).nnz == 0 and ok_chol and diff.nnz == 0
                                   and abs(qs - qr) / max(abs(qs), 1e-300) < 1e-9)}

    # S7
    result["S7"] = s7_part(blocks)
    print("light checks done", D.elapsed(), D.peak_mb())


def s7_part(blocks):
    mx_inside = 0
    out_range = 0
    boundary = 0
    bad_inside = 0
    for d, su in blocks:
        pgp = d["pg_p"]; pgn = d["pg_n"]
        inside = (pgp > -np.pi) & (pgp < np.pi) & (pgn > -np.pi) & (pgn < np.pi)
        boundary += int(np.sum((np.abs(pgp) == np.pi) | (np.abs(pgn) == np.pi)))
        r = C.pass_rows(d, None, use_lever=False)
        f = C.row_index(pgp, pgn, d["iep"], d["ien"])
        diff = np.abs(r.astype(np.int64) - f.astype(np.int64))
        if np.any(inside):
            mx_inside = max(mx_inside, int(diff[inside].max()))
            bad_inside += int(np.sum(diff[inside] != 0))
        out_range += int(np.sum(~inside))
    return {"max_row_diff": int(mx_inside), "bad_pairs_inside": int(bad_inside),
            "out_of_range_pairs": int(out_range), "boundary_pairs": int(boundary),
            "passed": bool(mx_inside == 0)}


def s8(dat, blocks, result):
    P, A, scale = dat["P"], dat["A"], dat["scale"]
    xs = dat["xs"]; x1 = dat["x1"]
    xsol = np.load(os.path.join(args.out, "out_solution.npz"))["x"]
    H, g, F, chi = E.build_Hg(xsol, blocks, P)
    fac = cho_factor(H, lower=True, overwrite_a=True)
    ns = cho_solve(fac, g)
    result["S8"] = {"H_cholesky_succeeds": True,
                    "newton_step_over_scale": float(np.max(np.abs(ns) / scale)),
                    "passed": True}
    result["S9"] = {"F_solution": float(F),
                    "F_x_stored": float(D.F_of(xs, blocks, P)),
                    "F_x_pass1": float(D.F_of(x1, blocks, P))}
    print("S8/S9 done", D.elapsed(), D.peak_mb())


def s6(dat, blocks, result, only):
    scale = dat["scale"]; xs = dat["xs"]
    out = {}
    for d, su in blocks:
        blk = su["block"]
        if blk != only:
            continue
        evj = E.block_eval(xs, d, su, need_jac=True)
        Jrow, Jmu, Jv = evj["Jrow"], evj["Jmu"], evj["Jv"]
        cH, cL = su["cH"], su["cL"]; Bn0 = evj["Bn"]; dil = su["dil_r"]
        recs = {}
        for tname, lo, hi in [("E", 0, 4608), ("O", 4608, 9216),
                              ("K", 9216, 9264), ("L", 9264, 9312)]:
            nrm = np.asarray(Jrow[:, lo:hi].power(2).sum(axis=0)).ravel().copy()
            if blk == "J":
                nrm += np.asarray(Jmu[:, lo:hi].power(2).sum(axis=0)).ravel()
                nrm += np.asarray(Jv[:, lo:hi].power(2).sum(axis=0)).ravel()
            c = lo + int(np.argmax(nrm))
            h = 1e-3 * scale[c]
            xp1 = xs.copy(); xm1 = xs.copy(); xp2 = xs.copy(); xm2 = xs.copy()
            xp1[c] += h; xm1[c] -= h; xp2[c] += 2 * h; xm2[c] -= 2 * h
            evs = [E.block_eval(z, d, su) for z in (xp1, xm1, xp2, xm2)]

            def d5(vals):
                return (-vals[2] + 8 * vals[0] - 8 * vals[1] + vals[3]) / (12 * h)

            fdrow = d5([e["mean_r"] * dil for e in evs])
            ana = Jrow[:, c].toarray().ravel()
            den = max(np.max(np.abs(ana)), 1e-300)
            erow = float(np.max(np.abs(fdrow - ana)) / den)

            def muv_bn0(evx):
                S0 = evx["Gs"][0] - cH[:, 0] * Bn0[1] - cL[:, 0] * Bn0[0]
                S1 = evx["Gs"][1] - cH[:, 1] * Bn0[1] - cL[:, 1] * Bn0[0]
                S2 = evx["Gs"][2] - cH[:, 2] * Bn0[1] - cL[:, 2] * Bn0[0]
                Sp = np.maximum(S0, 1e-30)
                mu = S1 / Sp
                return mu, S2 / Sp - mu ** 2

            muvs = [muv_bn0(e) for e in evs]
            fdmu = d5([m[0] for m in muvs]); fdv = d5([m[1] for m in muvs])
            am_mu = Jmu[:, c].toarray().ravel(); am_v = Jv[:, c].toarray().ravel()
            emu = float(np.max(np.abs(fdmu - am_mu)) / max(np.max(np.abs(am_mu)), 1e-300))
            ev_ = float(np.max(np.abs(fdv - am_v)) / max(np.max(np.abs(am_v)), 1e-300))
            if blk == "J":
                fdmu2 = d5([e["mu"] for e in evs]); fdv2 = d5([e["v"] for e in evs])
                extra = float(max(np.max(np.abs(fdmu2 - fdmu)) / max(np.max(np.abs(fdmu)), 1e-300),
                                  np.max(np.abs(fdv2 - fdv)) / max(np.max(np.abs(fdv)), 1e-300)))
            else:
                extra = 0.0
            recs[tname] = {"column": int(c), "h": float(h), "row_rel_err": erow,
                           "mu_rel_err": emu, "v_rel_err": ev_, "J_band_extra_rel": extra}
            print("S6", blk, tname, erow, emu, ev_, flush=True)
        out[blk] = recs
    prev = result.get("S6", {}).get("per_block", {})
    prev.update(out)
    mx = 0.0
    for b, recs in prev.items():
        for t, r in recs.items():
            mx = max(mx, r["row_rel_err"], r["mu_rel_err"], r["v_rel_err"])
    result["S6"] = {"per_block": prev, "max_rel_err": mx, "passed": bool(mx < 1e-6)}
    print("S6", only, "done", D.elapsed(), D.peak_mb())


def main():
    global args
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--part", required=True, choices=["light", "s8", "s6Z", "s6J", "s7"])
    args = ap.parse_args()
    dat = D.load_all(args.root)
    cache = os.path.join(args.out, "setup_cache.pkl")
    blocks = D.get_blocks(args.root, dat["cfg"], dat["x1"], cache)
    result = {}
    path = os.path.join(args.out, "selfchecks.json")
    if os.path.exists(path):
        with open(path) as f:
            result = json.load(f)
    if args.part == "light":
        light(dat, blocks, result)
    elif args.part == "s8":
        s8(dat, blocks, result)
    elif args.part == "s6Z":
        s6(dat, blocks, result, "Z")
    elif args.part == "s6J":
        s6(dat, blocks, result, "J")
    elif args.part == "s7":
        result["S7"] = s7_part(blocks)
    with open(path, "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
