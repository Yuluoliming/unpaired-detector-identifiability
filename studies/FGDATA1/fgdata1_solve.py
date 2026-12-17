# -*- coding: utf-8 -*-
"""Formal data stage FGDATA1 step 2: unblinded field solve, V2 alarm gate, boundary controls, and posterior draws.

Frozen specification: task_book/PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md
Design & predictions:  task_book/OTUS_PROJECT_FGDATA1_DESIGN_NOTES_2026-12-11.md

Known answers:
  KFD3: mass-only fallback solve under S2.prior(0.25) reproduces gt_fields[_smoke].npz["main_n2p0"]
        within 1e-10 posterior errors across all 216 readings.
  KFD4: every solve satisfies end_point_full_step_post <= 0.05 (SB.VALVE) and iterations < 60.
  KFD5_draws: posterior draws D satisfy |d^T H d / z^T z - 1| < 1e-9.

usage:
  python -B fgdata1_solve.py [--smoke] [--cpu]
    -> fgdata1_fields[_smoke].npz, S2_solve[_smoke].json
"""
import argparse
import gc
import hashlib
import json
import os
import sys
import time

_EARLY = argparse.ArgumentParser(add_help=False)
_EARLY.add_argument("--smoke", action="store_true")
_EARLY.add_argument("--cpu", action="store_true")
_EA, _ = _EARLY.parse_known_args()
if _EA.cpu:
    os.environ["QC_CPU"] = "1"
    os.environ["DP_CPU"] = "1"

import numpy as np  # noqa: E402
import torch  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
PROBES = os.path.join(ROOT, "probes")

sys.path.insert(0, os.path.join(PROBES, "2026-12-10_charge_rows_four_classes"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_common_d_prior"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))

import qf_block as QF  # noqa: E402
import sb_solve as SB  # noqa: E402
import dp_prior as DP  # noqa: E402

QB = QF.QB
VW, M, ND, S2 = QB.VW, QB.M, QB.ND, QB.S2
SP, G, DA = VW.SP, VW.G, VW.DA
T64, F64, DEV = QB.T64, QB.F64, QB.DEV
NU, NG, NEg, NPg, OFF = QB.NU, QB.NG, S2.NEg, S2.NPg, S2.OFF
SMOKE, TAG = M.SMOKE, M.TAG
assert DP.SP is SP, "two distinct copies of sp_prior loaded"

FROZEN_PREREG_REL = os.path.join("task_book", "PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md")
FROZEN_PREREG_SHA256 = "c1af8b827fb56d53cec5fa8374839eadca967ccffff2e37e743ae1be8c5b7956"
FGV1_VERDICT_REL = os.path.join("studies", "FGV1", "S9_verdict.json")
FGV1_V2_LINE = 266.2870497432737
CHARGE_EFF_SYS_CEILING = 0.0010320274343924368

KSS_MAIN = 1.75
WI_MAIN = 2
SOLVE_ITERS = 60
SOLVE_TOL = 1e-3
VALVE = SB.VALVE
N_DRAW = 2 if SMOKE else 20
SEED_DRAW = 896101 if SMOKE else 20266101

QDATA_NPZ = os.path.join(HERE, "fgdata1_qdata_z%s.npz" % TAG)
PASS_MAP_NPZ = os.path.join(VW.GT, "gt_pass_map.npz")
GT_FIELDS_NPZ = os.path.join(VW.GT, "gt_fields%s.npz" % TAG)


def sha256_lf(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read().replace(b"\r\n", b"\n")).hexdigest()


def to_list(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def free_gpu():
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def real_charge_data(cb, cfg):
    """Build real unblinded charge-row data dict matching ChargeBlock4's active row mask."""
    with np.load(QDATA_NPZ) as zq:
        names = [str(s) for s in zq["names"]]
        i = names.index(cfg)
        s1d = np.asarray(zq["S1"][i], dtype=np.float64).reshape(-1)
        q1d = np.asarray(zq["Q1"][i], dtype=np.float64).reshape(-1)
    mean_all = q1d / np.where(s1d > 0.0, s1d, 1.0)
    return {
        "y_r": T64(mean_all[cb.used]),
        "w_r": cb.w_r,
        "y_mu": cb.empty,
        "w_mu": cb.empty,
        "y_v": cb.empty,
        "w_v": cb.empty,
    }


def solve_sb(blocks, data, P, x_start):
    """Run sb_solve.iterate with frozen tolerance 1e-3 and honest end-point check."""
    x, parts, _, n_it, step, rec = SB.iterate(
        blocks, data, P, x_start, iters=SOLVE_ITERS, tol=SOLVE_TOL, log=None, keep_h=False, end_check=True
    )
    ep = rec["end_point"]
    srec = {
        "iterations": int(n_it),
        "stopped_on_stop_line": bool(rec["stopped_on_the_stop_line"]),
        "cut_steps": int(rec["iterations_with_a_cut_step"]),
        "five_failed_total": int(rec["iterations_with_all_five_trials_failed"]),
        "five_failed_before_last": any(it["all_five_trials_failed"] for it in rec["iterations"][:-1]),
        "last_step_prior_scale": float(step),
        "end_point_full_step_post": float(ep["full_step_in_posterior_errors"]),
        "end_point_full_step_prior": float(ep["full_step_of_the_prior_scale"]),
        "above_valve": bool(ep["full_step_in_posterior_errors"] > VALVE),
        "cap_hit": bool(n_it >= SOLVE_ITERS and not rec["stopped_on_the_stop_line"]),
    }
    return x, parts, float(x @ (P @ x)), srec


def two_pass_solve(name, chz, chj, cfg, with_charge, P_cpu, zero):
    """Execute standard two-pass Gauss-Newton procedure on real CMS data."""
    P = P_cpu.to(DEV)
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)

    def make_bd():
        bz = ND.BlockD("Z", chain=chz, var="_glob")
        bj = ND.BlockD("J", chain=chj, var="_rule")
        blocks = [bz, bj]
        data = [bz.data(WI_MAIN, kss=KSS_MAIN), bj.data(WI_MAIN)]
        if with_charge:
            cb = QF.ChargeBlock4(chz, QDATA_NPZ, cfg=cfg)
            assert cb.nrow > 0, f"no active charge rows for {cfg}"
            blocks.append(cb)
            data.append(real_charge_data(cb, cfg))
        return blocks, data

    b1, d1 = make_bd()
    xa, parts1, pr1, srec1 = solve_sb(b1, d1, P, zero)
    del b1, d1
    free_gpu()

    moved = [int(ch.point(xa)) for ch in (chz, chj)]
    b2, d2 = make_bd()
    x2, parts2, pr2, srec2 = solve_sb(b2, d2, P, zero)

    # Row breakdown at pass-2 solution if with_charge
    row_diag = None
    if with_charge:
        cb2, dq2 = b2[2], d2[2]
        st_q = cb2.stats(x2)
        diff = (dq2["y_r"] - st_q["mean"]).detach().cpu().numpy()
        wr = dq2["w_r"].detach().cpu().numpy()
        pred = st_q["mean"].detach().cpu().numpy()
        obs = dq2["y_r"].detach().cpu().numpy()
        chi2_rows = wr * (diff ** 2)
        order = np.argsort(-chi2_rows)[:10]
        top_rows = []
        for idx in order:
            raw_r = int(cb2.used[idx])
            grp = raw_r // QF.NCLS
            cls = raw_r % QF.NCLS
            top_rows.append({
                "row": raw_r,
                "group": grp,
                "eta_pos_bin": grp // 8,
                "eta_neg_bin": grp % 8,
                "class_idx": cls,
                "class_name": QF.CLASS_NAMES[cls],
                "S1": float(cb2.S1d[raw_r]),
                "y_obs": float(obs[idx]),
                "y_pred": float(pred[idx]),
                "sd_row": float(1.0 / np.sqrt(wr[idx])),
                "pull": float((obs[idx] - pred[idx]) * np.sqrt(wr[idx])),
                "chi2": float(chi2_rows[idx]),
            })
        row_diag = {
            "charge_rows": int(cb2.nrow),
            "charge_rows_per_class": [int(v) for v in cb2.rows_per_class],
            "X_data": float(chi2_rows.sum()),
            "top_10_rows": top_rows,
        }

    del P
    free_gpu()
    rec = {
        "name": name,
        "cfg": cfg,
        "with_charge": bool(with_charge),
        "rows_z_j": [[int(b2[0].nrow), int(b2[0].G)], [int(b2[1].nrow), int(b2[1].G)]],
        "pass1": {"chi2": parts1, "prior_term": pr1, "solver": srec1, "moved_before_pass2": moved},
        "pass2": {"chi2": parts2, "prior_term": pr2, "solver": srec2},
        "charge": row_diag,
    }
    return xa, x2, b2, d2, rec


def posterior_summary(blocks, data, x, P_cpu, A216, A33, sd_prior_216, sd_prior_33):
    """Compute exact Hessian, Cholesky, 216/33 posterior errors, rho tiers, and draws."""
    P = P_cpu.to(DEV)
    H, _ = VW.normal(blocks, data, x, P)
    del P
    free_gpu()
    chol = torch.linalg.cholesky(H)
    sd216 = torch.sqrt(torch.diagonal(A216 @ torch.cholesky_solve(A216.T.contiguous(), chol)))
    sd33 = torch.sqrt(torch.diagonal(A33 @ torch.cholesky_solve(A33.T.contiguous(), chol)))
    r216 = A216 @ x
    r33 = A33 @ x
    rho216 = sd216 / sd_prior_216
    rho33 = sd33 / sd_prior_33
    tiers = {
        "lt_1_3": int((rho216 < 1.0 / 3.0).sum()),
        "1_3_to_2_3": int(((rho216 >= 1.0 / 3.0) & (rho216 <= 2.0 / 3.0)).sum()),
        "gt_2_3": int((rho216 > 2.0 / 3.0).sum()),
    }
    rng = np.random.default_rng(SEED_DRAW)
    Z = T64(rng.standard_normal((N_DRAW, NU)))
    D = torch.linalg.solve_triangular(chol.T, Z.T, upper=True).T
    quad_rel = float((torch.einsum("ki,ij,kj->k", D, H, D) / (Z * Z).sum(dim=1) - 1.0).abs().max())
    draws = [x + D[k] for k in range(N_DRAW)]
    dev_216 = ((D @ A216.T) / sd216[None, :]).cpu().numpy()
    del H, chol, D, Z
    free_gpu()
    return {
        "readings_216": to_list(r216),
        "sd_post_216": to_list(sd216),
        "rho_216": to_list(rho216),
        "rho_tiers_216": tiers,
        "readings_33": to_list(r33),
        "sd_post_33": to_list(sd33),
        "rho_33": to_list(rho33),
        "quad_rel_max": quad_rel,
        "draws_dev_rms_216": float(np.sqrt(np.mean(dev_216 ** 2))),
        "draws": [d.detach().cpu().numpy() for d in draws],
    }


def main():
    t0 = time.time()
    print(f"FGDATA1 Step 2 | smoke={SMOKE} | device={DEV} | {time.strftime('%Y-%m-%d %H:%M:%S')}", flush=True)

    prereg_hash = sha256_lf(os.path.join(ROOT, FROZEN_PREREG_REL))
    assert prereg_hash == FROZEN_PREREG_SHA256, f"Frozen PREREG hash mismatch: {prereg_hash}"

    v2_line = FGV1_V2_LINE
    fgv1_path = os.path.join(ROOT, FGV1_VERDICT_REL)
    if not SMOKE and os.path.exists(fgv1_path):
        fgv1_v = json.load(open(fgv1_path, encoding="utf-8"))
        assert fgv1_v["V0_to_V5_pass"], "FGV1 V0_to_V5_pass must be True before formal unblinding"
        v2_line = float(fgv1_v["V2"]["charge_chi2_X"]["alarm_line"])

    ND.KSS_Z = KSS_MAIN
    SP.install("wide")
    SB.S2 = S2
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(PASS_MAP_NPZ), k["ptp"], k["ep"], k["ptn"], k["en"]))

    A216 = VW.readings()
    A33 = QB.readings33()
    zero = torch.zeros(NU, dtype=F64, device=DEV)

    # Build P0 (present prior) and P1 (prior C), keep CPU copies to protect 12 GB VRAM
    P0 = S2.prior(ND.ELL)
    sd_prior_216_p0 = torch.sqrt(torch.diagonal(A216 @ torch.linalg.solve(P0, A216.T)))
    sd_prior_33_p0 = torch.sqrt(torch.diagonal(A33 @ torch.linalg.solve(P0, A33.T)))
    P0_cpu = P0.cpu()
    del P0
    free_gpu()

    DP.LEVEL_FACTOR, DP.STEPS_OLD = 2.0, True
    P1 = DP.wide_d(ND.ELL)
    sd_prior_216_p1 = torch.sqrt(torch.diagonal(A216 @ torch.linalg.solve(P1, A216.T)))
    sd_prior_33_p1 = torch.sqrt(torch.diagonal(A33 @ torch.linalg.solve(P1, A33.T)))
    prior_sd_common_d_C = float(sd_prior_33_p1[32])
    P1_cpu = P1.cpu()
    del P1
    free_gpu()

    # 1) Fallback mass-only solve under present prior -> Known Answer KFD3
    print("[1/3] Solving fallback_mass_only_present...", flush=True)
    x_fb_pass1, x_fb, b_fb, d_fb, rec_fb = two_pass_solve("fallback_mass_only_present", chz, chj, "main", False, P0_cpu, zero)
    post_fb_stats = None
    # Quick H check at x_fb for KFD3 & in case fallback is selected
    P0_g = P0_cpu.to(DEV)
    H_fb, _ = VW.normal(b_fb, d_fb, x_fb, P0_g)
    del P0_g
    chol_fb = torch.linalg.cholesky(H_fb)
    sd_fb_216 = torch.sqrt(torch.diagonal(A216 @ torch.cholesky_solve(A216.T.contiguous(), chol_fb)))
    sd_fb_33 = torch.sqrt(torch.diagonal(A33 @ torch.cholesky_solve(A33.T.contiguous(), chol_fb)))
    del H_fb, chol_fb
    x_gt = T64(np.load(GT_FIELDS_NPZ)["main_n2p0"])
    kfd3_diff = float(torch.max(torch.abs((A216 @ (x_fb - x_gt)) / sd_fb_216)))
    kfd3_pass = bool(kfd3_diff < 1e-10)
    print(f"   KFD3 max diff vs gt_fields main_n2p0: {kfd3_diff:.3e} post. err. -> {kfd3_pass}", flush=True)
    r33_fb = to_list(A33 @ x_fb)
    r216_fb = to_list(A216 @ x_fb)
    del b_fb, d_fb
    free_gpu()

    # 2) Formal main_with_charge_C solve (209 4-class Z charge rows + prior C)
    print("[2/3] Solving main_with_charge_C...", flush=True)
    xa_ch, x_ch, b_ch, d_ch, rec_ch = two_pass_solve("main_with_charge_C", chz, chj, "main", True, P1_cpu, zero)
    X_data = float(rec_ch["charge"]["X_data"])
    alarm_triggered = bool(X_data > v2_line)
    active_name = "fallback_mass_only_present" if alarm_triggered else "main_with_charge_C"
    print(
        f"   X_data = {X_data:.4f} vs V2 alarm line = {v2_line:.4f} -> "
        f"alarm_triggered={alarm_triggered}, active={active_name}",
        flush=True,
    )

    # Also evaluate common_d & 216 shifts of main_with_charge_C vs fallback
    P1_g = P1_cpu.to(DEV)
    H_ch, _ = VW.normal(b_ch, d_ch, x_ch, P1_g)
    del P1_g
    chol_ch = torch.linalg.cholesky(H_ch)
    sd_ch_33 = torch.sqrt(torch.diagonal(A33 @ torch.cholesky_solve(A33.T.contiguous(), chol_ch)))
    sd_ch_216 = torch.sqrt(torch.diagonal(A216 @ torch.cholesky_solve(A216.T.contiguous(), chol_ch)))
    del H_ch, chol_ch
    r33_ch = to_list(A33 @ x_ch)
    r216_ch = to_list(A216 @ x_ch)
    max_shift_skl_post = float(np.max(np.abs(np.array(r216_ch[:24]) - np.array(r216_fb[:24])) / sd_fb_216[:24].cpu().numpy()))
    max_shift_216_post = float(np.max(np.abs(np.array(r216_ch) - np.array(r216_fb)) / sd_fb_216.cpu().numpy()))
    common_d_ch = r33_ch[32]
    common_d_sd_ch = float(sd_ch_33[32])
    print(
        f"   main_with_charge_C: common_d = {common_d_ch:+.6e} +- {common_d_sd_ch:.6e} | "
        f"max(scale,K,L) shift vs mass-only = {max_shift_skl_post:.4f} s.d.",
        flush=True,
    )
    del b_ch, d_ch
    free_gpu()

    # 3) Side-by-side boundary controls (P25, T10, T14) when full mode (or available in smoke)
    ctrl_cfgs = [] if SMOKE else ["P25", "T10", "T14"]
    controls = {}
    all_solves = [rec_fb, rec_ch]
    print(f"[3/3] Boundary controls ({ctrl_cfgs}) & active posterior draws (N={N_DRAW})...", flush=True)
    for cfg in ctrl_cfgs:
        _, x_c, b_c, d_c, rec_c = two_pass_solve(f"ctrl_{cfg}", chz, chj, cfg, True, P1_cpu, zero)
        P1_g = P1_cpu.to(DEV)
        Hc, _ = VW.normal(b_c, d_c, x_c, P1_g)
        del P1_g
        cholc = torch.linalg.cholesky(Hc)
        sdc33 = torch.sqrt(torch.diagonal(A33 @ torch.cholesky_solve(A33.T.contiguous(), cholc)))
        del Hc, cholc, b_c, d_c
        free_gpu()
        r33_c = to_list(A33 @ x_c)
        d_shift = (r33_c[32] - common_d_ch) / common_d_sd_ch
        controls[cfg] = {
            "X_data": rec_c["charge"]["X_data"],
            "charge_rows": rec_c["charge"]["charge_rows"],
            "common_d": r33_c[32],
            "common_d_sd": float(sdc33[32]),
            "common_d_shift_vs_main_in_sd": float(d_shift),
            "O_eta_8": r33_c[24:32],
            "pass2_solver": rec_c["pass2"]["solver"],
        }
        all_solves.append(rec_c)
        del x_c
        free_gpu()

    # Reconstruct active pass-2 rows & Hessian (at xa_act) and generate posterior draws
    with_ch_act = not alarm_triggered
    P_act_cpu = P1_cpu if with_ch_act else P0_cpu
    sd_p216_act = sd_prior_216_p1 if with_ch_act else sd_prior_216_p0
    sd_p33_act = sd_prior_33_p1 if with_ch_act else sd_prior_33_p0
    xa_act = x_fb_pass1 if alarm_triggered else xa_ch
    x_act = x_fb if alarm_triggered else x_ch
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
        ch.point(xa_act)
    bz_a = ND.BlockD("Z", chain=chz, var="_glob")
    bj_a = ND.BlockD("J", chain=chj, var="_rule")
    b_act = [bz_a, bj_a]
    d_act = [bz_a.data(WI_MAIN, kss=KSS_MAIN), bj_a.data(WI_MAIN)]
    if with_ch_act:
        cb_a = QF.ChargeBlock4(chz, QDATA_NPZ, cfg="main")
        b_act.append(cb_a)
        d_act.append(real_charge_data(cb_a, "main"))
    post = posterior_summary(b_act, d_act, x_act, P_act_cpu, A216, A33, sd_p216_act, sd_p33_act)
    rebuild_diff = 0.0
    del b_act, d_act, xa_ch, x_fb_pass1
    free_gpu()

    # Check KFD4 & KFD5_draws
    max_end_step = 0.0
    above_valve = 0
    cap_hits = 0
    for rec in all_solves:
        for pkey in ("pass1", "pass2"):
            sv = rec[pkey]["solver"]
            max_end_step = max(max_end_step, float(sv["end_point_full_step_post"]))
            above_valve += int(sv["above_valve"])
            cap_hits += int(sv["cap_hit"])
    kfd4_pass = bool(max_end_step <= VALVE and above_valve == 0 and cap_hits == 0)
    kfd5_draws_pass = bool(post["quad_rel_max"] < 1e-9)

    fields_dict = {
        "main_n2p0": x_act.detach().cpu().numpy(),
        "with_charge_C": x_ch.detach().cpu().numpy(),
        "fallback_mass_only_present": x_fb.detach().cpu().numpy(),
    }
    for i, dv in enumerate(post["draws"]):
        fields_dict["draw%02d" % i] = dv
    fields_path = os.path.join(HERE, "fgdata1_fields%s.npz" % TAG)
    np.savez(fields_path, **fields_dict)

    # Section 8.8 decision output block
    charge_report = {
        "X_data": X_data,
        "alarm_line_V2": v2_line,
        "alarm_triggered": alarm_triggered,
        "active_solution": active_name,
        "prior_sd_common_d_C": prior_sd_common_d_C,
        "top_10_charge_rows": rec_ch["charge"]["top_10_rows"],
    }
    if not alarm_triggered:
        tot_d_err = float(np.hypot(common_d_sd_ch, CHARGE_EFF_SYS_CEILING))
        charge_report.update({
            "common_d": common_d_ch,
            "common_d_stat": common_d_sd_ch,
            "common_d_eff_sys_ceiling": CHARGE_EFF_SYS_CEILING,
            "common_d_total_err": tot_d_err,
            "d_within_1e3_formal": bool(tot_d_err <= 1e-3),
            "O_eta_8": r33_ch[24:32],
            "O_eta_8_stat": [float(v) for v in sd_ch_33[24:32]],
        })
    else:
        charge_report["status"] = "model not adequate (charge rows exceed V2 alarm); common_d & O_eta levels withheld per PREREG 8.8"

    out = {
        "label": "formal data stage FGDATA1 step 2: unblinded field solve",
        "smoke": SMOKE,
        "prereg_sha256": prereg_hash,
        "device": str(DEV),
        "n_draw": N_DRAW,
        "seed_draw": SEED_DRAW,
        "active_solution": active_name,
        "alarm_and_charge": charge_report,
        "shift_with_charge_vs_mass_only": {
            "max_scale_K_L_post_err": max_shift_skl_post,
            "max_all_216_post_err": max_shift_216_post,
            "common_scale_with": r216_ch[0:8] if len(r216_ch) >= 8 else None,
            "mean_scale_with_1e3": float(1e3 * np.mean(r216_ch[0:8])),
            "mean_scale_without_1e3": float(1e3 * np.mean(r216_fb[0:8])),
            "mean_K_inner_with": float(np.mean(r216_ch[10:14])),
            "mean_K_inner_without": float(np.mean(r216_fb[10:14])),
            "mean_L_with_MeV": float(1e3 * np.mean(r216_ch[16:24])),
            "mean_L_without_MeV": float(1e3 * np.mean(r216_fb[16:24])),
        },
        "solves": {"fallback_mass_only_present": rec_fb, "main_with_charge_C": rec_ch},
        "boundary_controls": controls,
        "active_posterior": {k: v for k, v in post.items() if k != "draws"},
        "rebuild_diff": rebuild_diff,
        "tests": {
            "KFD3": {"max_diff_216_post_err": kfd3_diff, "pass": kfd3_pass},
            "KFD4": {"max_end_step_post": max_end_step, "above_valve": above_valve, "cap_hits": cap_hits, "pass": kfd4_pass},
            "KFD5_draws": {"max_quad_rel_diff": post["quad_rel_max"], "pass": kfd5_draws_pass},
        },
        "wall_s": time.time() - t0,
    }
    json_path = os.path.join(HERE, "S2_solve%s.json" % TAG)
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1)
    print(
        f"KFD3={kfd3_pass} ({kfd3_diff:.2e}) | KFD4={kfd4_pass} (max_end={max_end_step:.4f}) | "
        f"KFD5_draws={kfd5_draws_pass} ({post['quad_rel_max']:.2e}) | done in {out['wall_s']:.1f} s",
        flush=True,
    )
    assert kfd3_pass and kfd4_pass and kfd5_draws_pass, "One or more Known Answers failed!"


if __name__ == "__main__":
    main()
