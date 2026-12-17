# -*- coding: utf-8 -*-
"""Formal closed-world validation V0-V6 of the frozen field configuration (FGV1).

Frozen specification: task_book/PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md
Design & predictions:  task_book/OTUS_PROJECT_FGV1_DESIGN_NOTES_2026-12-11.md

Strict invariants:
  - Reads NO charge-signed data quantities anywhere (ChargeBlock4 loads only S1, S2, Q2).
  - Read-only imports from existing probes/ modules; writes only under --out (default: script dir).
  - Resumable step-by-step execution via --step <STEP>, each step <= ~6 min on RTX 4080.
  - Formal seeds NEVER overlap sandbox seeds.

usage:
  python -B fgv1.py --step <STEP> [--out <DIR>] [--smoke] [--cpu]
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time

# ---------------------------------------------------------------------------
# Early CLI handling BEFORE importing torch / qc_block / dp_prior
# (qc_block reads "--smoke" in sys.argv and QC_CPU=1 at import time.)
# ---------------------------------------------------------------------------
_EARLY = argparse.ArgumentParser(add_help=False)
_EARLY.add_argument("--step", required=True)
_EARLY.add_argument("--out", default="")
_EARLY.add_argument("--smoke", action="store_true")
_EARLY.add_argument("--cpu", action="store_true")
_EA, _ = _EARLY.parse_known_args()
if _EA.cpu:
    os.environ["QC_CPU"] = "1"
    os.environ["DP_CPU"] = "1"

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", ".."))
if os.path.basename(SCRIPT_DIR) == "FGV1_payload":
    # Wait: if invoked directly from payload without --out in smoke, require explicit --out in formal/smoke
    pass
OUT_DIR = os.path.abspath(_EA.out) if _EA.out else SCRIPT_DIR
PROBES = os.path.join(ROOT, "probes")

sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_charge_rows_four_classes"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_common_d_prior"))
sys.path.insert(0, os.path.join(PROBES, "2026-12-10_solver_bookkeeping"))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402
import torch  # noqa: E402
import qf_block as QF  # noqa: E402
import sb_solve as SB  # noqa: E402
import dp_prior as DP  # noqa: E402
import taskkit as TK  # noqa: E402

QB = QF.QB
VW, M, ND, S2 = QB.VW, QB.M, QB.ND, QB.S2
SP, G, DA = VW.SP, VW.G, VW.DA
T64, F64, DEV = QB.T64, QB.F64, QB.DEV
NU, NG, NEg, NPg, OFF = QB.NU, QB.NG, S2.NEg, S2.NPg, S2.OFF
SMOKE, TAG = M.SMOKE, M.TAG

assert DP.SP is SP, "two distinct copies of sp_prior loaded"

# ---------------------------------------------------------------------------
# Constants, frozen hyperparameters & fresh seed bases
# ---------------------------------------------------------------------------
FROZEN_PREREG_REL = os.path.join("task_book", "PREREG_v1_SECTIONS_7_TO_9_FROZEN_2026-12-11.md")
FROZEN_PREREG_SHA256 = "c1af8b827fb56d53cec5fa8374839eadca967ccffff2e37e743ae1be8c5b7956"

KSS_MAIN = 1.75
WI_MAIN = 2                   # m0 +- 2 sigma68
SOLVE_ITERS = 60
SOLVE_TOL = 1e-3              # PREREG section 8.5: stop when actual step < 1e-3 of prior scale
VALVE = SB.VALVE              # 0.05 posterior errors
INJ_O = 1e-3
INJ_D = 1e-3
V6_SPECS = {"slope": 0.0410, "endcap": 0.0532, "step40": 0.0313}

N_WORLD = 2 if SMOKE else 200
N_V4 = 2 if SMOKE else 50
N_V6 = 2 if SMOKE else 50
BATCH_MAIN = 5                # V1, V2, V5, V6 batch size (5 copies ~ 5.3 min)
BATCH_V2W = 2                 # V2W batch size (2 copies x 2 windows = 4 solves ~ 4 min)
BATCH_V4 = 2                  # V4 batch size (2 copies x 3 windows = 6 solves ~ 6 min)

SEED_BASE = 895101 if SMOKE else 20265101
SEED_TAIL = 895499 if SMOKE else 20265499
SEED_NULL_R = 895901 if SMOKE else 20265901
M_NULL_DRAW = 20000

T_TESTS = 654
JOINT_PROB = 0.997
ALPHA_PER_TEST = 1.0 - JOINT_PROB ** (1.0 / T_TESTS)
P0_NORM = math.erf(1.0 / math.sqrt(2.0))
LINE_E_CHI2_208 = float(stats.chi2.isf(ALPHA_PER_TEST, 208))

DATA4_PATH = os.path.join(PROBES, "2026-12-10_charge_rows_four_classes", "qf_data_z%s.npz" % TAG)
PASS_MAP_PATH = os.path.join(VW.GT, "gt_pass_map.npz")
GT_FIELDS_PATH = os.path.join(VW.GT, "gt_fields%s.npz" % TAG)
GT_RUN_PATH = os.path.join(VW.GT, "gt_run%s.json" % TAG)

PARTS_DIR = os.path.join(OUT_DIR, "parts")
LOG_PATH = os.path.join(OUT_DIR, "run.log")


# ---------------------------------------------------------------------------
# Plumbing helpers
# ---------------------------------------------------------------------------
def sha256_lf(path):
    """LF-normalized sha256 to handle Windows CRLF vs Linux LF consistently."""
    with open(path, "rb") as fh:
        raw = fh.read().replace(b"\r\n", b"\n")
    return hashlib.sha256(raw).hexdigest()


def to_list(t):
    return [float(v) for v in (t.detach().cpu().numpy() if torch.is_tensor(t) else np.asarray(t)).reshape(-1)]


def part_path(name):
    return os.path.join(PARTS_DIR, name)


def log_line(msg):
    os.makedirs(OUT_DIR, exist_ok=True)
    ts = time.strftime("%Y-%m-%d %H:%M:%S")
    line = "[%s] %s" % (ts, msg)
    print(line, flush=True)
    with open(LOG_PATH, "a", encoding="utf-8", newline="\n") as fh:
        fh.write(line + "\n")


def save_data_npz(path, blocks_data, extra=None):
    """Atomically save a list of block data dicts plus extra tensors/arrays into an npz."""
    arrs = {}
    for bi, d in enumerate(blocks_data):
        for k in ("y_r", "w_r", "y_mu", "w_mu", "y_v", "w_v"):
            arrs["b%d_%s" % (bi, k)] = d[k].detach().cpu().numpy()
    if extra:
        for k, v in extra.items():
            arrs[k] = v.detach().cpu().numpy() if torch.is_tensor(v) else np.asarray(v)
    tmp = path + ".tmp.npz"
    np.savez(tmp, **arrs)
    os.replace(tmp, path)


def load_data_npz(path, nblocks=3):
    """Load saved block data dicts + remaining arrays from npz onto DEV."""
    z = np.load(path)
    data = []
    for bi in range(nblocks):
        d = {k: T64(z["b%d_%s" % (bi, k)]) for k in ("y_r", "w_r", "y_mu", "w_mu", "y_v", "w_v")}
        data.append(d)
    rest = {k: z[k] for k in z.files if not (k.startswith("b") and "_" in k and k[1].isdigit())}
    return data, rest


def parse_batch(step, prefix, n_total, bsize):
    idx = int(step[len(prefix):])
    lo = idx * bsize
    if lo >= n_total:
        return idx, 0, 0
    return idx, lo, min(lo + bsize, n_total)


# ---------------------------------------------------------------------------
# Model / chain / prior context
# ---------------------------------------------------------------------------
def build_ctx():
    """Initialize chains, blocks, prior (C), base prior P0, and reading operators."""
    ND.KSS_Z = KSS_MAIN
    SP.install("wide")
    SB.S2 = S2
    maps = M.load_map()
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    chz.w = chz.w * T64(G.pair_pass(G.load_map(PASS_MAP_PATH), k["ptp"], k["ep"], k["ptn"], k["en"]))
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    bz = QF.BlockZShape("Z", chain=chz, var="_glob")
    bj = VW.BlockV("J", chain=chj, var="_rule")
    zj = [bz, bj]
    cb = QF.ChargeBlock4(chz, DATA4_PATH, cfg="main")
    assert cb.nrow > 0, "no active charge rows"
    allb = zj + [cb]

    P0 = S2.prior(ND.ELL)
    DP.LEVEL_FACTOR, DP.STEPS_OLD = 2.0, True
    P1 = DP.wide_d(ND.ELL)

    A216 = VW.readings()
    A217 = torch.cat([A216, A216[120:216].mean(dim=0, keepdim=True)], dim=0)
    zero = torch.zeros(NU, dtype=P1.dtype, device=P1.device)
    sd_prior = torch.sqrt(torch.diagonal(A217 @ torch.linalg.solve(P1, A217.T)))
    sd_prior_p0 = torch.sqrt(torch.diagonal(A217 @ torch.linalg.solve(P0, A217.T)))

    x_data = T64(np.load(GT_FIELDS_PATH)["main_n2p0"])
    sd_data = np.asarray(TK.load_json(GT_RUN_PATH)["runs"]["main_n2.0"]["sd"], dtype=np.float64)
    return {"chz": chz, "chj": chj, "bz": bz, "bj": bj, "zj": zj, "cb": cb, "allb": allb,
            "P0": P0, "P1": P1, "A216": A216, "A217": A217, "zero": zero,
            "sd_prior": sd_prior, "sd_prior_p0": sd_prior_p0, "x_data": x_data, "sd_data": sd_data}


def build_inj_vector(ctx):
    """V5 injection vector: +-3 sd scale & K per eta bin, 1e-3 cos(phi) on O, + 1e-3 common d."""
    sd_data = ctx["sd_data"]
    dx = np.zeros(NU, dtype=np.float64)
    sign = np.where(np.arange(8) % 2 == 0, 1.0, -1.0)
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        dx[cells] += sign[be] * 3.0 * sd_data[be]
        dx[OFF["K"] + rows] += -sign[be] * 3.0 * sd_data[16 + be]
    phi96 = -math.pi + (np.arange(NPg) + 0.5) * 2.0 * math.pi / NPg
    dx[NG:2 * NG] += np.tile(INJ_O * np.cos(phi96), NEg) + INJ_D
    return T64(dx)


def solve_sb(blocks, data, P, x_start, keep_h=False):
    """Run sb_solve.iterate with frozen tolerance 1e-3 and end-point check."""
    x, parts, H, n_it, step, rec = SB.iterate(
        blocks, data, P, x_start, iters=SOLVE_ITERS, tol=SOLVE_TOL, log=None, keep_h=keep_h, end_check=True
    )
    ep = rec["end_point"]
    srec = {
        "iterations": int(n_it),
        "stopped_on_stop_line": bool(rec["stopped_on_the_stop_line"]),
        "cut_steps": int(rec["iterations_with_a_cut_step"]),
        "five_failed_total": int(rec["iterations_with_all_five_trials_failed"]),
        "five_failed_before_last": any(it["all_five_trials_failed"] for it in rec["iterations"][:-1]),
        "last_step_prior_scale": float(step) if math.isfinite(step) else None,
        "end_point_full_step_post": float(ep["full_step_in_posterior_errors"]),
        "end_point_full_step_prior": float(ep["full_step_of_the_prior_scale"]),
        "above_valve": bool(ep["full_step_in_posterior_errors"] > VALVE),
    }
    return x, parts, float(x @ (P @ x)), H, srec


def set_window_blocks(zj, wi):
    """Ensure mass blocks have exact window parameters and dilution for wi (1, 2, or 3)."""
    for B in zj:
        B.data(wi)


def make_clean_data(ctx, truth, wi=WI_MAIN, tail=False, shape=None, amp=0.0):
    """Generate noise-free pseudo-data [Z, J, ChargeBlock4] at world truth without touching signed data."""
    zj, bz, cb = ctx["zj"], ctx["bz"], ctx["cb"]
    for B in zj:
        B.truth_x = truth
    bz.shape = shape or "slope"
    bz.eff_amp = float(amp)
    M.set_model(zj, M.MAIN, "truth" if truth is None else truth)
    d_mass = []
    tail_seed = SEED_TAIL if tail else None
    for B in zj:
        d = B.pseudo(wi, "line", None, None, tail_seed if (tail_seed is not None and B.res == "J") else None)
        r = B.data(wi)
        d["ok"], d["S0"] = r["ok"], r["S0"]
        d_mass.append(d)
    bz.eff_amp = 0.0

    cb.truth_x = truth
    cb.shape = shape or "slope"
    cb.eff_amp = float(amp)
    dq = cb.pseudo(truth)
    cb.eff_amp = 0.0
    return d_mass + [dq]


def add_noise_std(d0_list, stream_idx, kk):
    """Standard full-noise replica data (Z, J, ChargeBlock4)."""
    s0 = SEED_BASE + 10000 * stream_idx + 10 * kk
    return [VW.add_noise(d, s0 + bi) for bi, d in enumerate(d0_list)]


def add_noise_window(d0_list, stream_phi, stream_grp, kk):
    """Replica for alternate window wi: exact same phi/charge noise as stream_phi, independent group noise."""
    s_phi = SEED_BASE + 10000 * stream_phi + 10 * kk
    s_grp = SEED_BASE + 10000 * stream_grp + 10 * kk
    out = []
    for bi, d0 in enumerate(d0_list):
        dn = dict(d0)
        rng_r = np.random.default_rng(s_phi + bi)
        sd_r = torch.where(d0["w_r"] > 0, 1.0 / torch.sqrt(torch.clamp(d0["w_r"], min=1e-300)), torch.zeros_like(d0["w_r"]))
        dn["y_r"] = d0["y_r"] + T64(rng_r.standard_normal(sd_r.numel())) * sd_r
        rng_g = np.random.default_rng(s_grp + bi)
        for k, wk in (("y_mu", "w_mu"), ("y_v", "w_v")):
            sd = torch.where(d0[wk] > 0, 1.0 / torch.sqrt(torch.clamp(d0[wk], min=1e-300)), torch.zeros_like(d0[wk]))
            dn[k] = d0[k] + T64(rng_g.standard_normal(sd.numel())) * sd
        out.append(dn)
    return out


# ---------------------------------------------------------------------------
# Step implementations
# ---------------------------------------------------------------------------
def step_s0_ka(ctx):
    """V0 chain checks, ChargeBlock4 known answers KP0-KP2, Prior (C) KD_PRIOR, and input hashes."""
    t0 = time.time()
    chz, chj, cb, P0, P1, x_data = ctx["chz"], ctx["chj"], ctx["cb"], ctx["P0"], ctx["P1"], ctx["x_data"]
    zero = ctx["zero"]

    # V0_M: chain mass at B (without/with simulated map) vs cached engine m_off / m_on (direction term off)
    v0_m = {}
    for lab, ch in (("Z", chz), ("J", chj)):
        saved = ch.mode
        ch.mode = "off"
        m_on_ref = T64(np.load(ND.NJ.RES[lab]["cache"])["m_on"])
        d_off = 0.0
        d_on = 0.0
        with torch.no_grad():
            for a in range(0, ch.n, S2.CHUNK):
                sl = slice(a, min(a + S2.CHUNK, ch.n))
                d_off = max(d_off, float(torch.max(torch.abs(ch.mass(ch.truth(sl, with_map=False), sl) - ch.m_off[sl]))))
                d_on = max(d_on, float(torch.max(torch.abs(ch.mass(ch.truth(sl, with_map=True), sl) - m_on_ref[sl]))))
        del m_on_ref
        ch.mode = saved
        lim_off = 3.7e-12 if lab == "Z" else 1e-11
        v0_m[lab] = {
            "max_abs_off_GeV": d_off, "limit_off_GeV": lim_off,
            "max_abs_on_GeV": d_on, "limit_on_GeV": 1e-4,
            "pass": bool(d_off <= lim_off and d_on <= 1e-4),
        }

    # V0_GRAD: analytic derivative via stats_and_jac vs central difference (h=1e-5) on Z soft phi rows
    bz = ctx["bz"]
    M.set_model(ctx["zj"], M.MAIN, None)
    set_window_blocks(ctx["zj"], WI_MAIN)
    bz.truth_x = None
    d_z = bz.pseudo(WI_MAIN, "line", None, None, None)
    xp = 0.5 * x_data
    rng = np.random.default_rng(55)
    phi96 = -math.pi + (np.arange(NPg) + 0.5) * 2.0 * math.pi / NPg
    eta48 = np.asarray(S2.ETA_ROW, dtype=np.float64)
    v_np = np.zeros(NU, dtype=np.float64)
    v_np[:NG] = np.outer(eta48 / 2.4, 1e-3 * np.sin(2.0 * phi96)).reshape(-1)
    v_np[NG:2 * NG] = np.outer(1.0 + 0.3 * eta48, 2e-3 * np.cos(phi96 + 0.3)).reshape(-1)
    v_np[OFF["K"]:OFF["K"] + NEg] = 1e-2 * (eta48 / 2.4)
    v_np[OFF["L"]:OFF["L"] + NEg] = 1e-4 * np.cos(eta48)
    v_dir = T64(v_np)

    st, Jr, _, _ = bz.stats_and_jac(xp)
    res_w = bz.white(st["mean"] - d_z["y_r"], d_z["w_r"])
    j_v = bz.white(Jr @ v_dir, d_z["w_r"])
    ana = float(2.0 * torch.sum(res_w * j_v))
    del Jr, res_w, j_v

    def phi_chi2(x):
        return bz.chi2(bz.stats(x), d_z)[0]

    h = 1e-5
    fd = (phi_chi2(xp + h * v_dir) - phi_chi2(xp - h * v_dir)) / (2.0 * h)
    rel_grad = abs(ana - fd) / max(abs(fd), 1e-30)
    v0_grad = {"analytic": ana, "central_diff": fd, "h": h, "rel_diff": rel_grad, "limit": 1.6e-6, "pass": bool(rel_grad <= 1.6e-6)}
    bz.truth_x = None

    # KP0, KP1, KP2 (exact match to qf_run.py)
    xr = T64(rng.normal(0.0, 1e-3, NU))
    sl = slice(0, min(chz.n, 400000))
    MM = QB.M_MU * QB.M_MU
    with torch.no_grad():
        val = cb.vals(xr, sl)
        pt, _ = cb.muons(val, sl)
        ptll = cb.pair_pt(val, sl, pt)
        e1 = torch.sqrt(pt[0] ** 2 * chz.ch_p[sl] ** 2 + MM)
        e2 = torch.sqrt(pt[1] ** 2 * chz.ch_n[sl] ** 2 + MM)
        pz = pt[0] * chz.sh_p[sl] + pt[1] * chz.sh_n[sl]
        m_id = torch.sqrt(torch.clamp((e1 + e2) ** 2 - pz ** 2 - ptll ** 2, min=0.0))
        kp0_w = float(torch.max(torch.abs(m_id - chz.mass(val, sl))))
    kp0 = {"largest_diff_GeV": kp0_w, "pairs": int(sl.stop), "pass": bool(kp0_w < 1e-8)}

    v_o = zero.clone()
    v_o[NG:2 * NG] = 1.0
    sd_row = 1.0 / torch.sqrt(cb.w_r)
    cb.hold = True
    _, Jh, _, _ = cb.stats_and_jac(xp)
    cb.hold = False
    kp1_rel = float(torch.max(torch.abs((Jh @ v_o) / (2.0 / 45.0) - 1.0)))
    kp1 = {"largest_rel_diff_from_2_over_45": kp1_rel, "rows": int(cb.nrow), "pass": bool(kp1_rel < 1e-6)}
    del Jh

    _, Ja, _, _ = cb.stats_and_jac(xp)
    ad = Ja @ v_o
    fd_cb = (cb.stats(xp + h * v_o)["mean"] - cb.stats(xp - h * v_o)["mean"]) / (2.0 * h)
    err = torch.abs(ad - fd_cb) * 1e-3
    line = torch.maximum(0.02 * torch.abs(ad) * 1e-3, 0.02 * sd_row)
    kp2 = {"largest_err_over_line": float(torch.max(err / line)), "pass": bool(torch.all(err <= line))}
    del Ja

    # KD_PRIOR: prior (C) symmetry, PD, common-d prior width, O phi-oscillating mode unchanged
    sym_err = float(torch.max(torch.abs(P1 - P1.T)))
    pd_ok = True
    try:
        torch.linalg.cholesky(P1)
    except RuntimeError:
        pd_ok = False
    v_cd = np.zeros(NU, dtype=np.float64)
    v_cd[NG:2 * NG] = 1.0
    v_cdt = T64(v_cd)
    w_p0 = float(1.0 / torch.sqrt(v_cdt @ (P0 @ v_cdt)))
    w_p1 = float(1.0 / torch.sqrt(v_cdt @ (P1 @ v_cdt)))
    e_osc = rng.normal(0.0, 1e-3, (NEg, NPg))
    e_osc -= e_osc.mean(axis=1, keepdims=True)
    x_osc = np.zeros(NU, dtype=np.float64)
    x_osc[NG:2 * NG] = e_osc.reshape(-1)
    x_osct = T64(x_osc)
    a0, a1 = float(x_osct @ (P0 @ x_osct)), float(x_osct @ (P1 @ x_osct))
    osc_rel = abs(a0 - a1) / max(abs(a0), 1e-30)
    kd_prior = {
        "sym_err": sym_err, "pd_ok": pd_ok, "common_d_width_P0": w_p0, "common_d_width_P1": w_p1,
        "osc_rel_diff": osc_rel,
        "pass": bool(sym_err < 1e-12 and pd_ok and 1.95e-3 <= w_p1 <= 2.05e-3 and osc_rel < 1e-10),
    }

    prereg_sha = sha256_lf(os.path.join(ROOT, FROZEN_PREREG_REL))
    prereg_ok = (prereg_sha == FROZEN_PREREG_SHA256)
    input_hashes = {
        FROZEN_PREREG_REL: prereg_sha,
        "qf_data_z": sha256_lf(DATA4_PATH),
        "gt_pass_map": TK.sha256_file(PASS_MAP_PATH),
        "gt_fields": TK.sha256_file(GT_FIELDS_PATH),
        "gt_run": sha256_lf(GT_RUN_PATH),
    }

    all_pass = all([
        v0_m["Z"]["pass"], v0_m["J"]["pass"], v0_grad["pass"],
        kp0["pass"], kp1["pass"], kp2["pass"], kd_prior["pass"], prereg_ok,
    ])
    out = {
        "step": "S0_KA", "smoke": SMOKE, "device": str(DEV),
        "rows": {"Z_phi": int(ctx["bz"].nrow), "Z_G": int(ctx["bz"].G),
                 "J_phi": int(ctx["bj"].nrow), "J_G": int(ctx["bj"].G),
                 "charge": int(cb.nrow), "charge_per_class": cb.rows_per_class},
        "V0_M": v0_m, "V0_GRAD": v0_grad, "KP0": kp0, "KP1": kp1, "KP2": kp2,
        "KD_PRIOR": kd_prior, "prereg_sha_ok": prereg_ok, "input_hashes": input_hashes,
        "all_pass": bool(all_pass), "wall_s": time.time() - t0,
    }
    os.makedirs(PARTS_DIR, exist_ok=True)
    TK.write_json(part_path("S0_ka.json"), out)
    if not all_pass:
        raise RuntimeError("S0_KA failed: " + json.dumps(out))
    log_line("STEP_OK S0_KA | Z=%d/%d J=%d/%d Q=%d (%s) | grad_rel=%.2e KP1=%.2e KP2=%.3f w_d=%.4e (%.1f s)" % (
        ctx["bz"].nrow, ctx["bz"].G, ctx["bj"].nrow, ctx["bj"].G, cb.nrow,
        cb.rows_per_class, rel_grad, kp1_rel, kp2["largest_err_over_line"], w_p1, out["wall_s"]
    ))


def compute_pooled_c_null(R_np, widx, n_copies):
    """Compute 20,000-draw N(0,R) null band for test (c) pooled |pull|<1 count."""
    vals, vecs = np.linalg.eigh(R_np)
    rank = int(np.sum(vals > 1e-8))
    vals = np.clip(vals, 0.0, None)
    L_T = torch.as_tensor((vecs * np.sqrt(vals)[None, :]).T, dtype=F64, device=DEV)

    rng = np.random.default_rng(SEED_NULL_R + widx)
    z_std = torch.as_tensor(rng.standard_normal((M_NULL_DRAW, 216)), dtype=F64, device=DEV)
    draws = z_std @ L_T
    c_m = torch.sum(torch.abs(draws) < 1.0, dim=1).to(torch.float64)
    mu_c = float(c_m.mean())
    sd_c = float(c_m.std(unbiased=True))
    z_crit = float(stats.norm.isf(ALPHA_PER_TEST / 2.0))
    lo_clt = int(math.floor(n_copies * mu_c - z_crit * math.sqrt(n_copies) * sd_c))
    hi_clt = int(math.ceil(n_copies * mu_c + z_crit * math.sqrt(n_copies) * sd_c))

    # Direct GPU empirical N-copy sum check (20,000 draws of sum of n_copies correlated C_n)
    sums = []
    # Index sampling from M_NULL_DRAW replicates gives a fast non-parametric N-copy distribution check,
    # and we also draw 5,000 fresh independent N-copy sums chunked on GPU for zero reuse bias.
    n_emp = 5000
    chunk = 100
    emp_list = []
    gen = torch.Generator(device=DEV).manual_seed(int(SEED_NULL_R + 100 + widx))
    for i in range(0, n_emp, chunk):
        b = min(chunk, n_emp - i)
        g = torch.randn((b, n_copies, 216), generator=gen, dtype=F64, device=DEV)
        z = g @ L_T
        s = torch.sum(torch.abs(z) < 1.0, dim=(1, 2)).cpu().numpy()
        emp_list.append(s)
    emp = np.concatenate(emp_list)
    del L_T, z_std, draws, c_m
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "rank": rank,
        "M_draws": M_NULL_DRAW,
        "mu_C_analytic": 216.0 * P0_NORM,
        "mu_C_20k": mu_c,
        "sd_C_20k": sd_c,
        "z_crit": z_crit,
        "band_clt": [lo_clt, hi_clt],
        "emp_5k_Ncopy": {
            "mean": float(emp.mean()),
            "sd": float(emp.std(ddof=1)),
            "sd_clt": float(math.sqrt(n_copies) * sd_c),
            "min": int(emp.min()),
            "max": int(emp.max()),
        },
    }


def solve_centre_world(ctx, name, truth, wi=WI_MAIN, tail=False, shape=None, amp=0.0, need_c_null=None):
    """Run two-pass expected centre, covariance H, R, and optional 20k N(0,R) null band."""
    zj, allb, P1, A217, zero = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"], ctx["zero"]
    d0 = make_clean_data(ctx, truth, wi=wi, tail=tail, shape=shape, amp=amp)

    # Pass 1: rows from None
    M.set_model(zj, M.MAIN, None)
    set_window_blocks(zj, wi)
    xa, _, _, n1, srec1 = solve_sb(allb, d0, P1, zero, keep_h=False)
    # Pass 2: rows from xa (held here for H and all noisy copies)
    moved = M.set_model(zj, M.MAIN, xa)
    set_window_blocks(zj, wi)
    x0, parts0, pr0, _, srec2 = solve_sb(allb, d0, P1, xa, keep_h=False)

    H, _ = VW.normal(allb, d0, x0, P1)
    chol = torch.linalg.cholesky(H)
    del H
    X = torch.cholesky_solve(A217.T.contiguous(), chol)
    Cpost = A217 @ X
    Crep = Cpost - X.T @ (P1 @ X)
    sdp = torch.sqrt(torch.diagonal(Cpost))
    sdr = torch.sqrt(torch.clamp(torch.diagonal(Crep), min=1e-300))
    Rc = (Crep[:216, :216] / (sdr[:216, None] * sdr[None, :216])).cpu().numpy()
    R_pinv = np.linalg.pinv(Rc, rcond=1e-8, hermitian=True)

    xt = ctx["chz"].truth(slice(None), with_map=True) if truth is None else None
    xt_vec = S2.truth_vector(ctx["chz"]) if truth is None else truth
    del xt

    centre_v = A217 @ x0
    truth_v = A217 @ xt_vec
    lin_prior = -(X.T @ (P1 @ xt_vec))

    out = {
        "name": name, "wi": wi, "n1": n1, "n2": int(srec2["iterations"]),
        "moved_pass2": moved, "srec1": srec1, "srec2": srec2,
        "chi2_noise_free": parts0, "prior_term": pr0,
        "centre": to_list(centre_v), "truth": to_list(truth_v),
        "sd_post": to_list(sdp), "sd_rep": to_list(sdr),
        "centre_minus_truth_in_post": to_list((centre_v - truth_v) / sdp),
        "lin_prior_in_post": to_list(lin_prior / sdp),
        "xa": xa, "x0": x0, "d0": d0, "sdp": sdp, "sdr": sdr, "R_pinv": R_pinv,
    }
    if need_c_null is not None:
        out["c_null"] = compute_pooled_c_null(Rc, need_c_null, N_WORLD)
    del chol, X, Cpost, Crep
    return out


def step_cen_empty(ctx):
    t0 = time.time()
    os.makedirs(PARTS_DIR, exist_ok=True)
    res_w2 = solve_centre_world(ctx, "empty_w2", ctx["zero"], wi=2, need_c_null=0)
    res_w1 = solve_centre_world(ctx, "empty_w1", ctx["zero"], wi=1)
    res_w3 = solve_centre_world(ctx, "empty_w3", ctx["zero"], wi=3)
    kv1_w2 = float(np.max(np.abs(np.array(res_w2["centre"]) / np.array(res_w2["sd_post"]))))
    kv1_w1 = float(np.max(np.abs(np.array(res_w1["centre"]) / np.array(res_w1["sd_post"]))))
    kv1_w3 = float(np.max(np.abs(np.array(res_w3["centre"]) / np.array(res_w3["sd_post"]))))
    kv1_pass = bool(max(kv1_w2, kv1_w1, kv1_w3) < 1e-6)
    if not kv1_pass:
        raise RuntimeError("KV1 failed: %.3e %.3e %.3e" % (kv1_w2, kv1_w1, kv1_w3))

    save_data_npz(part_path("cen_empty_w2.npz"), res_w2["d0"], {
        "xa": res_w2["xa"], "x0": res_w2["x0"], "sdr": res_w2["sdr"], "sdp": res_w2["sdp"], "R_pinv": res_w2["R_pinv"]
    })
    save_data_npz(part_path("cen_empty_w1.npz"), res_w1["d0"], {"xa": res_w1["xa"], "x0": res_w1["x0"]})
    save_data_npz(part_path("cen_empty_w3.npz"), res_w3["d0"], {"xa": res_w3["xa"], "x0": res_w3["x0"]})
    meta = {k: v for k, v in res_w2.items() if k not in ("xa", "x0", "d0", "sdp", "sdr", "R_pinv")}
    meta["KV1"] = {"w2": kv1_w2, "w1": kv1_w1, "w3": kv1_w3, "pass": kv1_pass}
    TK.write_json(part_path("cen_empty.json"), meta)
    log_line("STEP_OK CEN_empty | KV1=%.2e c_null=%s (%.1f s)" % (
        kv1_w2, meta["c_null"]["band_clt"], time.time() - t0
    ))


def step_cen_M(ctx):
    t0 = time.time()
    os.makedirs(PARTS_DIR, exist_ok=True)
    res = solve_centre_world(ctx, "M", None, wi=2, need_c_null=1)

    # V3: compare 24 eta-reading 3-tier counts using H at centre vs H at truth
    zj, allb, P1, A217, sd_p = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"], ctx["sd_prior"]
    xt_vec = S2.truth_vector(ctx["chz"])
    M.set_model(zj, M.MAIN, "truth")
    set_window_blocks(zj, WI_MAIN)
    H_tr, _ = VW.normal(allb, res["d0"], xt_vec, P1)
    chol_tr = torch.linalg.cholesky(H_tr)
    del H_tr
    X_tr = torch.cholesky_solve(A217[:24].T.contiguous(), chol_tr)
    sd_post_tr = torch.sqrt(torch.diagonal(A217[:24] @ X_tr))
    del chol_tr, X_tr

    rho_cen = np.array(res["sd_post"][:24]) / sd_p[:24].cpu().numpy()
    rho_tru = sd_post_tr.cpu().numpy() / sd_p[:24].cpu().numpy()

    def tiers(r):
        return [int(np.sum(r <= 0.316)), int(np.sum((r > 0.316) & (r < 0.949))), int(np.sum(r >= 0.949))]

    tc_cen, tc_tru = tiers(rho_cen), tiers(rho_tru)
    v3_match = bool(tc_cen == tc_tru)

    save_data_npz(part_path("cen_M.npz"), res["d0"], {
        "xa": res["xa"], "x0": res["x0"], "sdr": res["sdr"], "sdp": res["sdp"], "R_pinv": res["R_pinv"]
    })
    meta = {k: v for k, v in res.items() if k not in ("xa", "x0", "d0", "sdp", "sdr", "R_pinv")}
    meta["V3"] = {
        "rho_centre": [float(v) for v in rho_cen],
        "rho_truth": [float(v) for v in rho_tru],
        "tier_counts_centre": tc_cen,
        "tier_counts_truth": tc_tru,
        "tiers_match": v3_match,
        "centre_minus_truth_raw_24": [float(a - b) for a, b in zip(res["centre"][:24], res["truth"][:24])],
        "centre_minus_truth_in_post_24": meta["centre_minus_truth_in_post"][:24],
    }
    TK.write_json(part_path("cen_M.json"), meta)
    if meta["srec2"]["above_valve"]:
        raise RuntimeError("CEN_M centre exceeded valve: %.4f" % meta["srec2"]["end_point_full_step_post"])
    log_line("STEP_OK CEN_M | chi2 Q=%.2f V3 tiers=%s match=%s c_null=%s (%.1f s)" % (
        meta["chi2_noise_free"][2][0], tc_cen, v3_match, meta["c_null"]["band_clt"], time.time() - t0
    ))


def step_cen_inj(ctx):
    t0 = time.time()
    os.makedirs(PARTS_DIR, exist_ok=True)
    x_data = ctx["x_data"]
    inj = build_inj_vector(ctx)
    res0 = solve_centre_world(ctx, "inj0", x_data, wi=2)
    res1 = solve_centre_world(ctx, "inj1", x_data + inj, wi=2, need_c_null=2)

    d_kv2 = np.abs(np.array(res0["centre_minus_truth_in_post"]) - np.array(res0["lin_prior_in_post"]))
    kv2_max = float(d_kv2[:216].max())
    kv2_d = float(d_kv2[216])
    kv2_pass = bool(max(kv2_max, kv2_d) < 0.05)

    # Injection recovery ratios (inj1 - inj0 vs true inj)
    got = np.array(res1["centre"]) - np.array(res0["centre"])
    want = (ctx["A217"] @ inj).cpu().numpy()
    amp_cos = lambda v: (2.0 / 12.0) * (np.array(v)[120:216].reshape(8, 12) * np.cos(VW.PHI12)[None, :]).sum(axis=1)
    recov = {
        "scale_ratio": [float(x) for x in got[0:8] / want[0:8]],
        "K_ratio": [float(x) for x in got[8:16] / want[8:16]],
        "O_cos_ratio": [float(x) for x in amp_cos(got) / amp_cos(want)],
        "common_d_ratio": float(got[216] / want[216]),
    }

    save_data_npz(part_path("cen_inj1.npz"), res1["d0"], {
        "xa": res1["xa"], "x0": res1["x0"], "sdr": res1["sdr"], "sdp": res1["sdp"], "R_pinv": res1["R_pinv"]
    })
    meta0 = {k: v for k, v in res0.items() if k not in ("xa", "x0", "d0", "sdp", "sdr", "R_pinv")}
    meta1 = {k: v for k, v in res1.items() if k not in ("xa", "x0", "d0", "sdp", "sdr", "R_pinv")}
    out = {
        "inj0": meta0, "inj1": meta1,
        "KV2": {"max_216_in_post": kv2_max, "common_d_in_post": kv2_d, "pass": kv2_pass},
        "recovery": recov,
    }
    TK.write_json(part_path("cen_inj.json"), out)
    if not kv2_pass:
        raise RuntimeError("KV2 failed: %.4f" % max(kv2_max, kv2_d))
    log_line("STEP_OK CEN_inj | KV2=%.4f d_recov=%.4f K_recov=[%.3f,%.3f] c_null=%s (%.1f s)" % (
        max(kv2_max, kv2_d), recov["common_d_ratio"], min(recov["K_ratio"]), max(recov["K_ratio"]),
        meta1["c_null"]["band_clt"], time.time() - t0
    ))


def step_cen_tail(ctx):
    t0 = time.time()
    os.makedirs(PARTS_DIR, exist_ok=True)
    meta = {}
    for wi, tag in ((2, "w2"), (1, "w1"), (3, "w3")):
        res = solve_centre_world(ctx, "tail_" + tag, None, wi=wi, tail=True)
        save_data_npz(part_path("cen_tail_%s.npz" % tag), res["d0"], {"xa": res["xa"], "x0": res["x0"]})
        meta[tag] = {k: v for k, v in res.items() if k not in ("xa", "x0", "d0", "sdp", "sdr", "R_pinv")}
    TK.write_json(part_path("cen_tail.json"), meta)
    log_line("STEP_OK CEN_tail | J_w2_chi2=%s dK_centre=[%.4f..%.4f] (%.1f s)" % (
        [round(x, 1) for x in meta["w2"]["chi2_noise_free"][1]],
        float(np.min(np.array(meta["w3"]["centre"][8:16]) - np.array(meta["w1"]["centre"][8:16]))),
        float(np.max(np.array(meta["w3"]["centre"][8:16]) - np.array(meta["w1"]["centre"][8:16]))),
        time.time() - t0,
    ))


def step_cen_v6(ctx):
    t0 = time.time()
    os.makedirs(PARTS_DIR, exist_ok=True)
    x_data = ctx["x_data"]
    meta = {}
    for sh, amp in V6_SPECS.items():
        res = solve_centre_world(ctx, "v6_" + sh, x_data, wi=2, shape=sh, amp=amp)
        save_data_npz(part_path("cen_v6_%s.npz" % sh), res["d0"], {"xa": res["xa"], "x0": res["x0"]})
        meta[sh] = {k: v for k, v in res.items() if k not in ("xa", "x0", "d0", "sdp", "sdr", "R_pinv")}
        meta[sh]["shape"] = sh
        meta[sh]["amp"] = amp
        meta[sh]["X_centre"] = float(res["chi2_noise_free"][2][0])
        meta[sh]["faked_d"] = float(res["centre"][216])
    TK.write_json(part_path("cen_v6.json"), meta)
    log_line("STEP_OK CEN_v6 | %s (%.1f s)" % (
        " ".join("%s:X=%.1f,d=%.2e" % (s, meta[s]["X_centre"], meta[s]["faked_d"]) for s in V6_SPECS),
        time.time() - t0,
    ))


def step_replica_batch(ctx, world_tag, cen_npz, stream_idx, lo, hi, b_idx):
    """Run batch [lo, hi) of noisy copies at WI=2 for V2, V1, or V5."""
    t0 = time.time()
    d0, arr = load_data_npz(part_path(cen_npz), nblocks=3)
    xa, x0, sdr = T64(arr["xa"]), T64(arr["x0"]), T64(arr["sdr"])
    zj, allb, P1, A217 = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"]
    M.set_model(zj, M.MAIN, xa)
    set_window_blocks(zj, WI_MAIN)

    copies = []
    for kk in range(lo, hi):
        dk = add_noise_std(d0, stream_idx, kk)
        xk, pk, prk, _, srec = solve_sb(allb, dk, P1, x0, keep_h=False)
        pull = to_list((A217 @ (xk - x0)) / sdr)
        copies.append({
            "kk": int(kk),
            "pull": pull,
            "chi2": pk,
            "X_charge": float(pk[2][0]),
            "prior_term": prk,
            "solver": srec,
        })
        del xk, dk

    bpath = part_path("%s_b%02d.json" % (world_tag.lower(), b_idx))
    TK.write_json(bpath, {"step": "%s_%02d" % (world_tag, b_idx), "world": world_tag,
                          "lo": lo, "hi": hi, "copies": copies, "wall_s": time.time() - t0})
    cap_hits = sum(not c["solver"]["stopped_on_stop_line"] for c in copies)
    valve_hits = sum(c["solver"]["above_valve"] for c in copies)
    log_line("STEP_OK %s_%02d | [%d,%d) rms=%.3f cap=%d valve=%d (%.1f s)" % (
        world_tag, b_idx, lo, hi,
        float(np.sqrt(np.mean(np.square([c["pull"][:216] for c in copies])))),
        cap_hits, valve_hits, time.time() - t0
    ))


def step_v1_kv3(ctx):
    """KV3: full two-pass solve from zero on first 2 copies of V1 vs saved shortcut."""
    t0 = time.time()
    d0, arr = load_data_npz(part_path("cen_M.npz"), nblocks=3)
    sdr = T64(arr["sdr"])
    x0 = T64(arr["x0"])
    zj, allb, P1, A217, zero = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"], ctx["zero"]
    b0 = TK.load_json(part_path("v1_b00.json"))

    diffs = []
    for kk in (0, 1):
        dk = add_noise_std(d0, 1, kk)
        M.set_model(zj, M.MAIN, None)
        set_window_blocks(zj, WI_MAIN)
        xb, _, _, _, s1 = solve_sb(allb, dk, P1, zero, keep_h=False)
        M.set_model(zj, M.MAIN, xb)
        set_window_blocks(zj, WI_MAIN)
        x2, _, _, _, s2 = solve_sb(allb, dk, P1, xb, keep_h=False)
        pull_two = np.array(to_list((A217 @ (x2 - x0)) / sdr))[:216]
        pull_sc = np.array(b0["copies"][kk]["pull"])[:216]
        diffs.append({"kk": kk, "max_diff_spreads": float(np.max(np.abs(pull_two - pull_sc))), "s1": s1, "s2": s2})
        del xb, x2, dk

    worst = max(d["max_diff_spreads"] for d in diffs)
    kv3_pass = bool(worst < 0.05)
    out = {"step": "V1_KV3", "diffs": diffs, "largest_diff_in_spreads": worst, "limit": 0.05, "pass": kv3_pass, "wall_s": time.time() - t0}
    TK.write_json(part_path("v1_kv3.json"), out)
    if not kv3_pass:
        raise RuntimeError("KV3 failed: %.4f >= 0.05" % worst)
    log_line("STEP_OK V1_KV3 | largest_diff=%.4f spreads -> pass (%.1f s)" % (worst, out["wall_s"]))


def step_v6_batch(ctx, shape, stream_idx, lo, hi, b_idx):
    t0 = time.time()
    d0, arr = load_data_npz(part_path("cen_v6_%s.npz" % shape), nblocks=3)
    xa, x0 = T64(arr["xa"]), T64(arr["x0"])
    zj, allb, P1, A217 = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"]
    M.set_model(zj, M.MAIN, xa)
    set_window_blocks(zj, WI_MAIN)

    copies = []
    for kk in range(lo, hi):
        dk = add_noise_std(d0, stream_idx, kk)
        xk, pk, prk, _, srec = solve_sb(allb, dk, P1, x0, keep_h=False)
        d_val = float((A217[216] @ xk))
        copies.append({"kk": int(kk), "X_charge": float(pk[2][0]), "common_d": d_val, "chi2": pk, "solver": srec})
        del xk, dk

    bpath = part_path("v6_%s_b%02d.json" % (shape, b_idx))
    TK.write_json(bpath, {"step": "V6_%s_%d" % (shape, b_idx), "shape": shape, "lo": lo, "hi": hi, "copies": copies, "wall_s": time.time() - t0})
    log_line("STEP_OK V6_%s_%d | [%d,%d) X=[%.1f..%.1f] (%.1f s)" % (
        shape, b_idx, lo, hi, min(c["X_charge"] for c in copies), max(c["X_charge"] for c in copies), time.time() - t0
    ))


def step_v2w_batch(ctx, lo, hi, b_idx):
    """Solve empty world at WI=1 and WI=3 on [lo, hi) sharing V2's phi/charge noise."""
    t0 = time.time()
    d0_w1, arr_w1 = load_data_npz(part_path("cen_empty_w1.npz"), nblocks=3)
    d0_w3, arr_w3 = load_data_npz(part_path("cen_empty_w3.npz"), nblocks=3)
    xa1, x01 = T64(arr_w1["xa"]), T64(arr_w1["x0"])
    xa3, x03 = T64(arr_w3["xa"]), T64(arr_w3["x0"])
    zj, allb, P1, A217 = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"]

    copies = []
    for kk in range(lo, hi):
        M.set_model(zj, M.MAIN, xa1)
        set_window_blocks(zj, 1)
        dk1 = add_noise_window(d0_w1, 0, 6, kk)
        xk1, _, _, _, sr1 = solve_sb(allb, dk1, P1, x01, keep_h=False)
        K15 = np.array(to_list(A217[8:16] @ xk1))
        del xk1, dk1

        M.set_model(zj, M.MAIN, xa3)
        set_window_blocks(zj, 3)
        dk3 = add_noise_window(d0_w3, 0, 7, kk)
        xk3, _, _, _, sr3 = solve_sb(allb, dk3, P1, x03, keep_h=False)
        K25 = np.array(to_list(A217[8:16] @ xk3))
        del xk3, dk3

        copies.append({
            "kk": int(kk),
            "K_15": [float(v) for v in K15],
            "K_25": [float(v) for v in K25],
            "dK": [float(v) for v in (K25 - K15)],
            "solver_w1": sr1, "solver_w3": sr3,
        })

    bpath = part_path("v2w_b%02d.json" % b_idx)
    TK.write_json(bpath, {"step": "V2W_%02d" % b_idx, "lo": lo, "hi": hi, "copies": copies, "wall_s": time.time() - t0})
    log_line("STEP_OK V2W_%02d | [%d,%d) max|dK|=%.4f (%.1f s)" % (
        b_idx, lo, hi, max(max(abs(v) for v in c["dK"]) for c in copies), time.time() - t0
    ))


def step_v4_batch(ctx, lo, hi, b_idx):
    """Solve tail world at WI=2, 1, 3 on [lo, hi) sharing phi/charge noise across windows."""
    t0 = time.time()
    d0_w2, arr_w2 = load_data_npz(part_path("cen_tail_w2.npz"), nblocks=3)
    d0_w1, arr_w1 = load_data_npz(part_path("cen_tail_w1.npz"), nblocks=3)
    d0_w3, arr_w3 = load_data_npz(part_path("cen_tail_w3.npz"), nblocks=3)
    xa2, x02 = T64(arr_w2["xa"]), T64(arr_w2["x0"])
    xa1, x01 = T64(arr_w1["xa"]), T64(arr_w1["x0"])
    xa3, x03 = T64(arr_w3["xa"]), T64(arr_w3["x0"])
    zj, allb, P1, A217 = ctx["zj"], ctx["allb"], ctx["P1"], ctx["A217"]

    copies = []
    for kk in range(lo, hi):
        M.set_model(zj, M.MAIN, xa2)
        set_window_blocks(zj, 2)
        dk2 = add_noise_std(d0_w2, 8, kk)
        xk2, pk2, _, _, sr2 = solve_sb(allb, dk2, P1, x02, keep_h=False)
        del xk2, dk2

        M.set_model(zj, M.MAIN, xa1)
        set_window_blocks(zj, 1)
        dk1 = add_noise_window(d0_w1, 8, 9, kk)
        xk1, _, _, _, sr1 = solve_sb(allb, dk1, P1, x01, keep_h=False)
        K15 = np.array(to_list(A217[8:16] @ xk1))
        del xk1, dk1

        M.set_model(zj, M.MAIN, xa3)
        set_window_blocks(zj, 3)
        dk3 = add_noise_window(d0_w3, 8, 10, kk)
        xk3, _, _, _, sr3 = solve_sb(allb, dk3, P1, x03, keep_h=False)
        K25 = np.array(to_list(A217[8:16] @ xk3))
        del xk3, dk3

        copies.append({
            "kk": int(kk),
            "chi2_w2": pk2,
            "mass_blocks_chi2": [float(pk2[0][0]), float(pk2[0][1]), float(pk2[0][2]),
                                 float(pk2[1][0]), float(pk2[1][1]), float(pk2[1][2])],
            "K_15": [float(v) for v in K15],
            "K_25": [float(v) for v in K25],
            "dK": [float(v) for v in (K25 - K15)],
            "solver_w2": sr2, "solver_w1": sr1, "solver_w3": sr3,
        })

    bpath = part_path("v4_b%02d.json" % b_idx)
    TK.write_json(bpath, {"step": "V4_%02d" % b_idx, "lo": lo, "hi": hi, "copies": copies, "wall_s": time.time() - t0})
    log_line("STEP_OK V4_%02d | [%d,%d) J_v=%.1f max|dK|=%.4f (%.1f s)" % (
        b_idx, lo, hi, copies[0]["chi2_w2"][1][2], max(max(abs(v) for v in c["dK"]) for c in copies), time.time() - t0
    ))


# ---------------------------------------------------------------------------
# Final Verdict Assembly
# ---------------------------------------------------------------------------
def gather_batches(prefix, n_batches, expected_total):
    copies = []
    for i in range(n_batches):
        p = part_path("%s_b%02d.json" % (prefix, i))
        if not os.path.exists(p):
            raise RuntimeError("Missing batch file: " + p)
        copies.extend(TK.load_json(p)["copies"])
    assert len(copies) == expected_total, "%s expected %d copies, got %d" % (prefix, expected_total, len(copies))
    assert [c["kk"] for c in copies] == list(range(expected_total)), "%s indices mismatch" % prefix
    return copies


def binom_band_alpha(n, alpha, p=P0_NORM):
    lo = next(k for k in range(n + 1) if stats.binom.cdf(k, n, p) > alpha / 2.0)
    hi = next(k for k in range(n, -1, -1) if stats.binom.sf(k - 1, n, p) > alpha / 2.0)
    return int(lo), int(hi)


def eval_world_tests(cen_json, cen_npz, copies, v2_flag=False, cen_subkey=None):
    meta = TK.load_json(part_path(cen_json))
    if cen_subkey:
        meta = meta[cen_subkey]
    _, arr = load_data_npz(part_path(cen_npz), nblocks=3)
    R_pinv = arr["R_pinv"]
    N = len(copies)
    pl216 = np.array([c["pull"][:216] for c in copies], dtype=np.float64)
    pl_d = np.array([c["pull"][216] for c in copies], dtype=np.float64)
    pbar = pl216.mean(axis=0)

    e_val = float(N * pbar @ R_pinv @ pbar)
    e_pass = bool(e_val <= LINE_E_CHI2_208)

    counts_b = np.sum(np.abs(pl216) < 1.0, axis=0)
    lo_b, hi_b = binom_band_alpha(N, ALPHA_PER_TEST)
    out_b = [int(i) for i in np.flatnonzero((counts_b < lo_b) | (counts_b > hi_b))]
    b_pass = bool(len(out_b) == 0)

    pooled_c = int(np.sum(np.abs(pl216) < 1.0))
    lo_c, hi_c = meta["c_null"]["band_clt"]
    c_pass = bool(lo_c <= pooled_c <= hi_c)

    groups = {}
    for g, (a, b) in VW.GROUPS.items():
        groups[g] = float(np.sqrt(np.mean(pl216[:, a:b] ** 2)))
    groups["all_216"] = float(np.sqrt(np.mean(pl216 ** 2)))
    groups["common_d"] = float(np.sqrt(np.mean(pl_d ** 2)))

    X_arr = np.array([c["X_charge"] for c in copies], dtype=np.float64)
    mu0 = float(X_arr.mean())
    sd_emp = float(X_arr.std(ddof=1)) if N > 1 else 0.0
    sd_pois = float(math.sqrt(2.0 * max(mu0, 0.0)))
    w_alarm = max(sd_emp, sd_pois)
    solvers = [c["solver"] for c in copies]
    res = {
        "N": N,
        "a_e": {"value": e_val, "line": LINE_E_CHI2_208, "pass": e_pass},
        "b_per_reading": {"band": [lo_b, hi_b], "min_count": int(counts_b.min()), "max_count": int(counts_b.max()),
                          "out_of_band_indices": out_b, "pass": b_pass},
        "c_pooled": {"count": pooled_c, "band": [lo_c, hi_c], "expected": float(N * 216 * P0_NORM), "pass": c_pass},
        "pull_rms": groups,
        "common_d_pull_mean": float(pl_d.mean()),
        "charge_chi2_X": {"mean": mu0, "sd_emp": sd_emp, "sqrt_2mean": sd_pois, "w": w_alarm,
                          "alarm_line": float(mu0 + 3.0 * w_alarm) if v2_flag else None,
                          "min": float(X_arr.min()), "max": float(X_arr.max())},
        "solver": {
            "solves": N,
            "cap_hits": int(sum(not s["stopped_on_stop_line"] for s in solvers)),
            "above_valve": int(sum(s["above_valve"] for s in solvers)),
            "five_failed_before_last": int(sum(s["five_failed_before_last"] for s in solvers)),
            "largest_end_point_post": float(max(s["end_point_full_step_post"] for s in solvers)),
        },
        "all_pass": bool(e_pass and b_pass and c_pass),
    }
    return res


def step_verdict(ctx):
    t0 = time.time()
    n_main_b = 1 if SMOKE else math.ceil(N_WORLD / BATCH_MAIN)
    n_v2w_b = 1 if SMOKE else math.ceil(N_WORLD / BATCH_V2W)
    n_v4_b = 1 if SMOKE else math.ceil(N_V4 / BATCH_V4)
    n_v6_b = 1 if SMOKE else math.ceil(N_V6 / BATCH_MAIN)

    s0 = TK.load_json(part_path("S0_ka.json"))
    cen_e = TK.load_json(part_path("cen_empty.json"))
    cen_m = TK.load_json(part_path("cen_M.json"))
    cen_inj = TK.load_json(part_path("cen_inj.json"))
    cen_tail = TK.load_json(part_path("cen_tail.json"))
    cen_v6 = TK.load_json(part_path("cen_v6.json"))
    kv3 = TK.load_json(part_path("v1_kv3.json"))

    v2_c = gather_batches("v2", n_main_b, N_WORLD)
    v1_c = gather_batches("v1", n_main_b, N_WORLD)
    v5_c = gather_batches("v5", n_main_b, N_WORLD)

    V2 = eval_world_tests("cen_empty.json", "cen_empty_w2.npz", v2_c, v2_flag=True)
    V1 = eval_world_tests("cen_M.json", "cen_M.npz", v1_c)
    V5 = eval_world_tests("cen_inj.json", "cen_inj1.npz", v5_c, cen_subkey="inj1")

    alarm_line = V2["charge_chi2_X"]["alarm_line"]
    v2_X = np.array([c["X_charge"] for c in v2_c], dtype=np.float64)
    v5_X = np.array([c["X_charge"] for c in v5_c], dtype=np.float64)
    V2["charge_chi2_X"]["false_alarm_count"] = int(np.sum(v2_X > alarm_line))
    V2["charge_chi2_X"]["false_alarm_rate"] = float(np.mean(v2_X > alarm_line))
    V5["charge_chi2_X"]["above_v2_alarm_count"] = int(np.sum(v5_X > alarm_line))

    # V6
    V6 = {}
    for sh in V6_SPECS:
        c6 = gather_batches("v6_" + sh, n_v6_b, N_V6)
        x6 = np.array([c["X_charge"] for c in c6], dtype=np.float64)
        d6 = np.array([c["common_d"] for c in c6], dtype=np.float64)
        sol6 = [c["solver"] for c in c6]
        n_above = int(np.sum(x6 > alarm_line))
        frac = float(n_above / len(c6))
        V6[sh] = {
            "amp": V6_SPECS[sh], "N": len(c6), "above_alarm": n_above, "fraction": frac,
            "below_0p77_optimistic_flag": bool(frac < 0.77),
            "X_mean": float(x6.mean()), "X_sd": float(x6.std(ddof=1)) if len(x6) > 1 else 0.0,
            "common_d_mean": float(d6.mean()),
            "cap_hits": int(sum(not s["stopped_on_stop_line"] for s in sol6)),
            "above_valve": int(sum(s["above_valve"] for s in sol6)),
        }

    # V4 against V2 99.7% empirical quantiles
    v2w_c = gather_batches("v2w", n_v2w_b, N_WORLD)
    v4_c = gather_batches("v4", n_v4_b, N_V4)
    v2_blk = np.array([[c["chi2"][0][0], c["chi2"][0][1], c["chi2"][0][2],
                        c["chi2"][1][0], c["chi2"][1][1], c["chi2"][1][2]] for c in v2_c], dtype=np.float64)
    v4_blk = np.array([c["mass_blocks_chi2"] for c in v4_c], dtype=np.float64)
    v2_dk = np.array([c["dK"] for c in v2w_c], dtype=np.float64)
    v4_dk = np.array([c["dK"] for c in v4_c], dtype=np.float64)

    q997_blk = np.quantile(v2_blk, 0.997, axis=0)
    q997_dk_abs = np.quantile(np.abs(v2_dk), 0.997, axis=0)
    max_blk = v2_blk.max(axis=0)
    max_dk_abs = np.abs(v2_dk).max(axis=0)

    hit_q997_any = ((v4_blk > q997_blk[None, :]).any(axis=1)) | ((np.abs(v4_dk) > q997_dk_abs[None, :]).any(axis=1))
    hit_max_any = ((v4_blk > max_blk[None, :]).any(axis=1)) | ((np.abs(v4_dk) > max_dk_abs[None, :]).any(axis=1))
    frac_v4 = float(np.mean(hit_q997_any))
    blk_names = ["Z_phi", "Z_mu", "Z_v", "J_phi", "J_mu", "J_v"]
    V4 = {
        "N_v4": len(v4_c), "N_v2_null": len(v2_c),
        "v2_q997_blocks": {k: float(v) for k, v in zip(blk_names, q997_blk)},
        "v2_max_blocks": {k: float(v) for k, v in zip(blk_names, max_blk)},
        "v2_q997_abs_dK": [float(v) for v in q997_dk_abs],
        "v4_detect_frac_q997": frac_v4,
        "v4_detect_count_q997": int(hit_q997_any.sum()),
        "v4_detect_frac_gt_max": float(np.mean(hit_max_any)),
        "per_block_frac_q997": {k: float(np.mean(v4_blk[:, i] > q997_blk[i])) for i, k in enumerate(blk_names)},
        "per_eta_dK_frac_q997": [float(np.mean(np.abs(v4_dk[:, b]) > q997_dk_abs[b])) for b in range(8)],
        "v4_target_ge_0p90_reached": bool(frac_v4 >= 0.90),
    }

    # Global gate for V0-V5
    v0_ok = bool(s0["all_pass"])
    v1_ok = bool(V1["all_pass"] and kv3["pass"])
    v2_ok = bool(V2["all_pass"] and cen_e["KV1"]["pass"])
    v3_ok = bool(cen_m["V3"]["tiers_match"])
    v5_ok = bool(V5["all_pass"] and cen_inj["KV2"]["pass"])
    v0_to_v5_pass = bool(v0_ok and v1_ok and v2_ok and v3_ok and v5_ok)

    verdict = {
        "step": "VERDICT", "smoke": SMOKE,
        "V0_to_V5_pass": v0_to_v5_pass,
        "gates": {"V0": v0_ok, "V1": v1_ok, "V2": v2_ok, "V3": v3_ok, "V5": v5_ok,
                  "V4_detected_ge_90pct": V4["v4_target_ge_0p90_reached"]},
        "known_answers": {
            "V0_M_Z": s0["V0_M"]["Z"], "V0_M_J": s0["V0_M"]["J"], "V0_GRAD": s0["V0_GRAD"],
            "KP0": s0["KP0"], "KP1": s0["KP1"], "KP2": s0["KP2"], "KD_PRIOR": s0["KD_PRIOR"],
            "KV1": cen_e["KV1"], "KV2": cen_inj["KV2"], "KV3": kv3,
        },
        "V1": V1, "V2": V2, "V3": cen_m["V3"], "V4": V4, "V5": V5, "V6": V6,
        "V5_recovery": cen_inj["recovery"],
        "V4_noise_free": cen_tail["w2"]["chi2_noise_free"],
        "V6_noise_free": {k: {"X_centre": cen_v6[k]["X_centre"], "faked_d": cen_v6[k]["faked_d"]} for k in V6_SPECS},
        "wall_s": time.time() - t0,
    }
    TK.write_json(os.path.join(OUT_DIR, "S9_verdict.json"), verdict)

    # Closing block
    lines = [
        "=== FGV1 CLOSING BLOCK ===",
        "smoke=%s | V0_to_V5_pass=%s | gates=%s" % (SMOKE, v0_to_v5_pass, json.dumps(verdict["gates"])),
        "V2 (empty):  e=%.2f (<=%.1f, %s) | (b) [%d,%d] out=%d | (c) %d in %s | rms=%.3f | X mu0=%.2f sd=%.2f w=%.2f alarm=%.2f FA=%d/%d" % (
            V2["a_e"]["value"], LINE_E_CHI2_208, V2["a_e"]["pass"], V2["b_per_reading"]["min_count"],
            V2["b_per_reading"]["max_count"], len(V2["b_per_reading"]["out_of_band_indices"]),
            V2["c_pooled"]["count"], V2["c_pooled"]["band"], V2["pull_rms"]["all_216"],
            V2["charge_chi2_X"]["mean"], V2["charge_chi2_X"]["sd_emp"], V2["charge_chi2_X"]["w"],
            alarm_line, V2["charge_chi2_X"]["false_alarm_count"], N_WORLD,
        ),
        "V1 (worldM): e=%.2f (%s) | (b) [%d,%d] out=%d | (c) %d in %s | rms=%.3f | V3_match=%s | KV3=%.4f" % (
            V1["a_e"]["value"], V1["a_e"]["pass"], V1["b_per_reading"]["min_count"],
            V1["b_per_reading"]["max_count"], len(V1["b_per_reading"]["out_of_band_indices"]),
            V1["c_pooled"]["count"], V1["c_pooled"]["band"], V1["pull_rms"]["all_216"],
            cen_m["V3"]["tiers_match"], kv3["largest_diff_in_spreads"],
        ),
        "V5 (inj1):   e=%.2f (%s) | (b) [%d,%d] out=%d | (c) %d in %s | rms=%.3f | d_recov=%.4f | X mu=%.2f sd=%.2f" % (
            V5["a_e"]["value"], V5["a_e"]["pass"], V5["b_per_reading"]["min_count"],
            V5["b_per_reading"]["max_count"], len(V5["b_per_reading"]["out_of_band_indices"]),
            V5["c_pooled"]["count"], V5["c_pooled"]["band"], V5["pull_rms"]["all_216"],
            cen_inj["recovery"]["common_d_ratio"], V5["charge_chi2_X"]["mean"], V5["charge_chi2_X"]["sd_emp"],
        ),
        "V4 (tail):   detected=%d/%d (%.3f, >max %.3f) | J_v=%.3f max_dK=%.3f" % (
            V4["v4_detect_count_q997"], V4["N_v4"], V4["v4_detect_frac_q997"], V4["v4_detect_frac_gt_max"],
            V4["per_block_frac_q997"]["J_v"], max(V4["per_eta_dK_frac_q997"]),
        ),
        "V6 (alarm):  " + " | ".join("%s=%d/%d (%.3f)" % (s, V6[s]["above_alarm"], V6[s]["N"], V6[s]["fraction"]) for s in V6_SPECS),
        "S9_verdict.json sha256=%s" % TK.sha256_file(os.path.join(OUT_DIR, "S9_verdict.json")),
        "=== END FGV1 CLOSING BLOCK ===",
    ]
    cb_text = "\n".join(lines) + "\n"
    cb_path = os.path.join(OUT_DIR, "FGV1_CLOSING_BLOCK.txt")
    with open(cb_path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(cb_text)
    print(cb_text, flush=True)
    log_line("STEP_OK VERDICT | V0_to_V5_pass=%s | alarm_line=%.2f (%.1f s)" % (
        v0_to_v5_pass, alarm_line, time.time() - t0
    ))


def dispatch(step):
    ctx = build_ctx()
    if step == "S0_KA":
        return step_s0_ka(ctx)
    if step == "CEN_empty":
        return step_cen_empty(ctx)
    if step == "CEN_M":
        return step_cen_M(ctx)
    if step == "CEN_inj":
        return step_cen_inj(ctx)
    if step == "CEN_tail":
        return step_cen_tail(ctx)
    if step == "CEN_v6":
        return step_cen_v6(ctx)
    if step == "V1_KV3":
        return step_v1_kv3(ctx)
    if step == "VERDICT":
        return step_verdict(ctx)

    for wtag, npz_name, sidx in (("V2_", "cen_empty_w2.npz", 0), ("V1_", "cen_M.npz", 1), ("V5_", "cen_inj1.npz", 2)):
        if step.startswith(wtag):
            bidx, lo, hi = parse_batch(step, wtag, N_WORLD, BATCH_MAIN)
            return step_replica_batch(ctx, wtag[:-1], npz_name, sidx, lo, hi, bidx)

    for sh, sidx in (("slope", 3), ("endcap", 4), ("step40", 5)):
        pref = "V6_%s_" % sh
        if step.startswith(pref):
            bidx, lo, hi = parse_batch(step, pref, N_V6, BATCH_MAIN)
            return step_v6_batch(ctx, sh, sidx, lo, hi, bidx)

    if step.startswith("V2W_"):
        bidx, lo, hi = parse_batch(step, "V2W_", N_WORLD, BATCH_V2W)
        return step_v2w_batch(ctx, lo, hi, bidx)

    if step.startswith("V4_"):
        bidx, lo, hi = parse_batch(step, "V4_", N_V4, BATCH_V4)
        return step_v4_batch(ctx, lo, hi, bidx)

    raise ValueError("Unknown --step %r" % step)


if __name__ == "__main__":
    try:
        dispatch(_EA.step)
    except Exception as exc:
        log_line("STEP_FAIL %s | %s" % (_EA.step, exc))
        raise
