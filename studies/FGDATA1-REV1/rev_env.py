# -*- coding: utf-8 -*-
"""FGDATA1-REV1: common setup (paths, constants, base operators that are reused unchanged).

Clean-room second implementation of the data stage of PREREG_v1 sections 7 to 9 (frozen 2026-12-11).
What is reused unchanged (pre-freeze base operators, interfaces only):
  nt_model (chains with the direction term), nd_step2.BlockD (mass rows of 8.4; second implementations FGREV1/2),
  ns_step2 (NU, OFF, SCALE, ELL, functionals), sp_prior (present prior "wide"), dp_prior (prior (C) of 8.8),
  gt_common (Z pass map), fd_forward.DA (model kinematics), gi_model / ni_fit (templates and spectrum fit; TMREV, HOREV).
What is written here from the frozen text: the data-side charge rows (s1_qdata.py), the charge-row block
(rev_charge.py), the Gauss-Newton loop with the bookkeeping and the safety valve (rev_solver.py), the alarm and the
verdict of 8.8 (s2_solve.py), the posterior draws and the G4 assembly of 8.7 (s9_*.py).

Environment
  REV_CPU=1    map torch's CUDA device to the CPU before the base modules are imported (CPU-only steps; also set
               CUDA_VISIBLE_DEVICES=-1 there)
  NC_SMOKE=1   the small model pools of the base modules (wiring only)
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
PROBES = os.path.join(ROOT, "probes")
GT = os.path.join(PROBES, "2026-12-09_global_track_rule")
PY = os.path.join(ROOT, ".venv", "Scripts", "python.exe")
sys.stdout.reconfigure(encoding="utf-8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

if os.environ.get("REV_CPU") == "1":
    _dev = torch.device
    torch.device = lambda *a, **k: _dev("cpu") if (a and a[0] == "cuda") else _dev(*a, **k)

for p in (GT, os.path.join(PROBES, "2026-12-04_scale_prior"), os.path.join(PROBES, "2026-12-04_network_step2_direction_term"),
          os.path.join(PROBES, "2026-12-10_common_d_prior")):
    if p not in sys.path:
        sys.path.insert(0, p)

import dp_prior as DP  # noqa: E402  (imports sp_prior -> nt_model -> fd_forward -> nd_step2 -> ns_step2)
import gt_common as G  # noqa: E402

SP = DP.SP
M = SP.M
FF, ND, S2 = M.FF, M.ND, M.S2
DA = FF.DA
DEV, F64 = S2.DEV, S2.F64
NEg, NPg, NG, NU, OFF = S2.NEg, S2.NPg, S2.NG, S2.NU, S2.OFF
SMOKE = os.environ.get("NC_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
T64 = lambda a: torch.as_tensor(np.ascontiguousarray(a), dtype=F64, device=DEV)

# ---- the frozen numbers this implementation uses (frozen text section and line)
ELL = 0.25                      # 8.3 correlation length
WI = 2                          # 8.4 group rows: m0 +- 2 sigma68 (ND.WNAME index 2)
KSS = 1.75                      # 8.4 Z same-sign factor under the rule
CAP = 60                        # 8.5 iteration cap
TOL = 1e-3                      # 8.5 stop: step taken < 1e-3 of the prior scale
VALVE = 0.05                    # 8.5 safety valve: full step at the end point, posterior errors
ALARM_LINE = 266.2870           # 8.8 alarm line, locked by V2 upstream (the one outside number given to this task)
CHARGE_CFG = {"main": (30.0, 0.5, 12.0, 1.0), "P25": (25.0, 0.5, 12.0, 1.0), "T10": (30.0, 0.5, 10.0, 1.0), "T14": (30.0, 0.5, 14.0, 1.0)}
CHARGE_WINDOW = (81.0, 101.0, 0.25)   # 8.8 / DESIGN of 2026-12-09: soft mass window of the charge rows (GeV)
MIN_N = 400.0                   # 8.8 rows enter when the data's sum s c and the model's effective number are >= 400
D_LINE, D_EFF_ROW = 1e-3, 1.03e-3     # 8.8 line of d and the efficiency row (largest of the shapes tried)


def prior(kind):
    """'present': the prior of the main configuration without charge rows (sp_prior 'wide');
    'C': 8.8 (C), only the level of the phi-average of O per eta bin widened (factor 2, steps unchanged)."""
    SP.install("wide")                          # also points S2.functionals at the 48 functionals
    if kind == "present":
        return SP.wide(ELL)
    assert kind == "C"
    DP.LEVEL_FACTOR, DP.STEPS_OLD = 2.0, True
    return DP.wide_d(ELL)


def readings216():
    """8.5: scale, K, L per coarse eta bin (8 each) and the 8 x 12 coarse-cell averages of E and of O."""
    A = np.zeros((216, NU))
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        A[be, cells] = 1.0 / cells.size
        A[8 + be, OFF["K"] + rows] = 1.0 / 6.0
        A[16 + be, OFF["L"] + rows] = 1.0 / 6.0
        for bp in range(12):
            c = (rows[:, None] * NPg + np.arange(bp * 8, bp * 8 + 8)[None, :]).reshape(-1)
            A[24 + be * 12 + bp, c] = 1.0 / c.size
            A[120 + be * 12 + bp, NG + c] = 1.0 / c.size
    return T64(A)


def readings_d():
    """8.8: the phi-average of O in each coarse eta bin (8) and the common d (their mean); plus the common scale."""
    A = np.zeros((10, NU))
    for be in range(8):
        rows = np.arange(be * 6, be * 6 + 6)
        cells = (rows[:, None] * NPg + np.arange(NPg)[None, :]).reshape(-1)
        A[be, NG + cells] = 1.0 / cells.size
        A[9, cells] = 1.0 / (8 * cells.size)
    A[8] = A[0:8].mean(axis=0)
    return T64(A)


def build_chains(maps=None):
    """Z and J/psi chains in the main mode (direction term 'all', split on); Z weight times the Z pass map (8.2)."""
    maps = M.load_map() if maps is None else maps
    chz, chj = M.build_chain("Z", maps), M.build_chain("J", maps)
    k = DA.model_kinematics(ND.NJ.RES["Z"]["cache"])
    pw = G.pair_pass(G.load_map(os.path.join(GT, "gt_pass_map.npz")), k["ptp"], k["ep"], k["ptn"], k["en"])
    chz.w = chz.w * T64(pw)
    for ch in (chz, chj):
        ch.mode = M.MAIN
        ch.set_split(True)
        ch.point(None)
    return chz, chj, pw
