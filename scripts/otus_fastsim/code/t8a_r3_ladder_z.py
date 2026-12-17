#!/usr/bin/env python
"""T8a-r3 Y4.3 Z (dimuon) identity ladder driver.

Walks the Z closure chain from the identity step (Z0, which must reproduce the
O chain bin by bin) to the nominal E chain (Z4) one change at a time:

    O   : generator four-vector pair -> B0 copies -> acceptance -> D48 cell
    Z0  : same pair rebuilt at its own generator mass -> B0 -> ... (identity)
    Z1  : + mass resampled from the Pythia pre-radiation line shape (QED=off)
    Z2a : + FSR kernel energy part only (delta-theta = 0)
    Z2b : + FSR kernel direction part
    Z3a : keep only pairs whose rep-0 pseudo-data copy R passes acceptance
    Z3b : donor kinematics = R
    Z4  : keep only R with mass in [81, 101) GeV  (nominal E)

All random draws are keyed by (event id, repetition, purpose) through
otus_fastsim.closure.keyed_rng (R18).  Outputs:

    work/z_ladder/step_<name>_<tag>.npz   histograms / bootstrap matrix per step
    work/z_ladder/progress_<tag>.json     progress + timing
    verify/T8a-r3/Y4_ladder_z.json        the deliverable (written incrementally)

Usage:
    python code/t8a_r3_ladder_z.py [--limit N] [--central-only] [--boot-only]
                                   [--n-boot N] [--out PATH] [--tag NAME]
"""
from __future__ import annotations

import argparse
import ctypes
import gc
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, os.pardir))
SRC = os.path.join(ROOT, "repo", "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import torch  # noqa: E402

# The B0 model is a tiny lookup-table network; one thread avoids the OpenMP
# oversubscription pathology (with 24 threads a single 20k-row call took ~0.5 s
# on this machine, ~100x slower than with one thread).
torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass

from otus_fastsim.anchors import cells as cellgrid  # noqa: E402
from otus_fastsim.anchors import fit as anchorfit  # noqa: E402
from otus_fastsim.closure.chains import (  # noqa: E402
    ChainAccumulator,
    cell_labels,
    mass_from_kin,
)
from otus_fastsim.closure.keyed_rng import event_key, uniforms  # noqa: E402
from otus_fastsim.closure.keyedchain import (  # noqa: E402
    four_array,
    four_dict,
    run_chain,
    sample_entries_keyed,
)
from otus_fastsim.closure.ladder import pseudo_copy  # noqa: E402
from otus_fastsim.closure.pseudo import load_b0  # noqa: E402
from otus_fastsim.truth.fsr_kernel import FsrKernel  # noqa: E402
from otus_fastsim.truth.rebuild import (  # noqa: E402
    mass_of,
    muons_from_kinematics,
    rebuild_at_mass_4vec,
)

# ---------------------------------------------------------------------------
# pre-registered settings (task book Y4.1 / Y4.3)
# ---------------------------------------------------------------------------
SEED_RNG = 20261110
SEED_BOOT = 20271801
N_OS = 50
CAP_PER_CELL = 100000
USABLE_CELLS = (4, 8, 9, 13, 14, 19)
EXCLUDED_CELLS = (3, 18)
SIGMA0S = (0.5, 1.0, 1.5, 2.0, 3.0)
S_VALUES = (-1.0, -0.9, -0.75, -0.5, -0.25, 0.0, 0.1)
# Z4 scan repeats the pre-registered values and adds s=-0.1 (Lead request,
# Y6(a) nominal-E width difference between s=-0.1 and +0.1). The Z2b scan
# itself is unchanged.
S_VALUES_Z4 = (-1.0, -0.9, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1)
# Z2b scan: pre-registered set plus s=-0.1 on explicit Lead request (m00673).
S_VALUES_Z2B = (-1.0, -0.9, -0.75, -0.5, -0.25, -0.1, 0.0, 0.1)
BOOT_BIN = 0.1
# Ladder histogram grid (0.02 GeV, N_BINS=2000). The Z0 identity near-edge
# test must use the same grid as the ladder histograms, not the 0.1 GeV
# bootstrap grid (a 0.1 GeV subset would understate the bin-flip risk).
HIST_BIN = 0.02
N_BOOT_MAX = 100
N_BOOT_REDUCED = 20
BOOT_TIME_BUDGET_S = 1200.0
NEAR_TOL = 1e-4
N_BINS = 2000

Z_WINDOW = (70.0, 110.0)
N_BINS01 = int(round((Z_WINDOW[1] - Z_WINDOW[0]) / BOOT_BIN))
EDGES01 = Z_WINDOW[0] + BOOT_BIN * np.arange(N_BINS01 + 1)

CZ_PATH = os.path.join(ROOT, "work", "closure", "cz_pseudo_val.npz")
V2_DIR = os.path.join(ROOT, "work", "priors", "fsr_v2")
KERNEL_V2 = os.path.join(V2_DIR, "fsr_kernel_v2.npz")
KERNEL_V1 = os.path.join(V2_DIR, "fsr_kernel_v1.npz")
MASS_V2 = os.path.join(V2_DIR, "z_mass_table_v2.npz")
B0_PARAMS = os.path.join(ROOT, "repo", "artifacts", "b0_gauss_params_v2.json")

GEN_FIELDS = ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2", "q1", "q2")
MU_FIELDS = ("px", "py", "pz", "e")


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------
class _MEMSTATUSEX(ctypes.Structure):
    _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]


def mem_status():
    """Machine-wide free physical memory and free commit (GB)."""
    try:
        st = _MEMSTATUSEX()
        st.dwLength = ctypes.sizeof(_MEMSTATUSEX)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
        return {"avail_phys_gb": st.ullAvailPhys / 2.0 ** 30,
                "avail_commit_gb": st.ullAvailPageFile / 2.0 ** 30}
    except Exception:  # noqa: BLE001 - diagnostic only
        return {"avail_phys_gb": -1.0, "avail_commit_gb": -1.0}


def wait_for_memory(tag, min_phys_gb=2.0, min_commit_gb=5.0, max_wait_s=2700.0,
                    confirm_s=15.0):
    """Block while the machine has no headroom (other jobs spike and free memory).

    Headroom must hold for confirm_s seconds before the gate opens, so a
    momentary lull between two big allocations of another job does not let a
    step start.
    """
    t0 = time.time()
    while True:
        st = mem_status()
        ok = (st["avail_phys_gb"] < 0
              or (st["avail_phys_gb"] >= min_phys_gb
                  and st["avail_commit_gb"] >= min_commit_gb))
        if ok and confirm_s > 0:
            time.sleep(confirm_s)
            st2 = mem_status()
            ok = (st2["avail_phys_gb"] < 0
                  or (st2["avail_phys_gb"] >= min_phys_gb
                      and st2["avail_commit_gb"] >= min_commit_gb))
            st = st2
        if ok:
            return st
        if time.time() - t0 > max_wait_s:
            return st
        print("[mem] %s: waiting, avail_phys %.1f GB avail_commit %.1f GB"
              % (tag, st["avail_phys_gb"], st["avail_commit_gb"]), flush=True)
        time.sleep(20.0)


def now():
    return datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")


def relpath(path):
    return os.path.relpath(path, ROOT).replace(os.sep, "/")


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            h.update(block)
    return h.hexdigest()


def clean_json(obj):
    """Recursively map numpy scalars / non-finite floats to strict JSON types."""
    if isinstance(obj, dict):
        return {str(k): clean_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean_json(v) for v in obj]
    if isinstance(obj, (bool, np.bool_)):
        return bool(obj)
    if isinstance(obj, (int, np.integer)):
        return int(obj)
    if isinstance(obj, (float, np.floating)):
        v = float(obj)
        return v if np.isfinite(v) else None
    return obj


def write_json(path, obj):
    parent = os.path.dirname(path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(clean_json(obj), fh, indent=2, sort_keys=False, allow_nan=False)
    os.replace(tmp, path)


def fit_summary(res):
    p = np.asarray(res.params, dtype=np.float64)
    e = np.asarray(res.errors, dtype=np.float64)
    extra = res.extra if isinstance(res.extra, dict) else {}
    try:
        sigma0_best = float(extra.get("sigma0_best", float("nan")))
    except Exception:  # noqa: BLE001
        sigma0_best = None
    return {
        "params": [float(x) for x in p],
        "errors": [float(x) for x in e],
        "mu": float(p[1]),
        "mu_err": float(e[1]),
        "sigma": float(p[2]),
        "sigma_err": float(e[2]),
        "chi2": float(res.chi2),
        "ndf": int(res.ndf),
        "chi2_ndf": float(res.chi2_ndf),
        "converged": bool(res.converged),
        "at_bound": bool(res.at_bound),
        "objective": float(res.objective),
        "sigma0_best": sigma0_best,
        "errors_valid": bool(np.all(np.isfinite(e))),
    }


def fit_20(counts, sumw2):
    return anchorfit.multi_start(anchorfit.fit_weighted_sim, counts, sumw2, "z",
                                 background="exponential", sigma0s=SIGMA0S)


# ---------------------------------------------------------------------------
# recording accumulator
# ---------------------------------------------------------------------------
class RecAcc(ChainAccumulator):
    """ChainAccumulator that also records entries and near-edge masses."""

    def __init__(self, region, edges01, near_tol=0.0, store_mass=False):
        super().__init__(region)
        self.edges01 = np.asarray(edges01, dtype=np.float64)
        self.n01 = int(self.edges01.size - 1)
        self.near_tol = float(near_tol)
        self.store_mass = bool(store_mass)
        self.rec_m = []
        self.rec_ev = []
        self.rec_cell = []
        self.rec_b01 = []
        self.rec_w = []
        self.near_ev = []
        self.near_cell = []
        self.near_b01 = []
        self.near_m = []
        self.near_dist = []

    def add(self, m, cell, weight, event_index):
        n = super().add(m, cell, weight, event_index)
        m = np.asarray(m, dtype=np.float64)
        cell = np.asarray(cell, dtype=np.int64)
        ev = np.asarray(event_index, dtype=np.int64)
        w = np.asarray(weight, dtype=np.float64)
        keep = (cell >= 0) & (m >= self.edges[0]) & (m < self.edges[-1])
        if not np.any(keep):
            return n
        mm = m[keep]
        b = np.searchsorted(self.edges01, mm, side="right") - 1
        b = np.clip(b, 0, self.n01 - 1)
        self.rec_ev.append(ev[keep].astype(np.int32))
        self.rec_cell.append(cell[keep].astype(np.int8))
        self.rec_b01.append(b.astype(np.int16))
        self.rec_w.append(w[keep].astype(np.float32))
        if self.store_mass:
            self.rec_m.append(mm)
        dist = np.minimum(mm - self.edges01[b], self.edges01[b + 1] - mm)
        near = (dist < self.near_tol) if self.near_tol > 0 else np.zeros(dist.shape, dtype=bool)
        if np.any(near):
            self.near_ev.append(ev[keep][near].astype(np.int64))
            self.near_cell.append(cell[keep][near].astype(np.int16))
            self.near_b01.append(b[near].astype(np.int16))
            self.near_m.append(mm[near])
            self.near_dist.append(dist[near])
        return n

    def arrays(self):
        def cat(chunks, dtype):
            if not chunks:
                return np.zeros(0, dtype=dtype)
            return np.concatenate(chunks)

        rec = {
            "ev": cat(self.rec_ev, np.int32),
            "cell": cat(self.rec_cell, np.int8),
            "b01": cat(self.rec_b01, np.int16),
            "w": cat(self.rec_w, np.float32),
            "m": cat(self.rec_m, np.float64),
        }
        near = {
            "ev": cat(self.near_ev, np.int64),
            "cell": cat(self.near_cell, np.int16),
            "b01": cat(self.near_b01, np.int16),
            "m": cat(self.near_m, np.float64),
            "dist": cat(self.near_dist, np.float64),
        }
        return rec, near

    def drop_records(self):
        self.rec_m = []
        self.rec_ev = []
        self.rec_cell = []
        self.rec_b01 = []
        self.rec_w = []
        self.near_ev = []
        self.near_cell = []
        self.near_b01 = []
        self.near_m = []
        self.near_dist = []


def histograms(acc):
    d = acc.finish()
    glob = d["global_bin"].astype(np.int64)
    w = d["weight"]
    flat = np.bincount(glob, weights=w, minlength=20 * N_BINS)
    s2 = np.bincount(glob, weights=w * w, minlength=20 * N_BINS)
    return flat.reshape(20, N_BINS), s2.reshape(20, N_BINS)


def merged(h20):
    return h20[list(USABLE_CELLS)].sum(axis=0)


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def build_world(limit=0):
    d = np.load(CZ_PATH)
    event_id = np.asarray(d["event_id"], dtype=np.int64)
    gen = {k: np.asarray(d["gen_" + k]) for k in GEN_FIELDS}
    reco = {k: np.asarray(d["reco_" + k]) for k in GEN_FIELDS}
    n = event_id.size
    mgen = mass_from_kin(gen["pt1"], gen["eta1"], gen["phi1"],
                         gen["pt2"], gen["eta2"], gen["phi2"])
    cell_gen = cell_labels(gen["pt1"], gen["eta1"], gen["pt2"], gen["eta2"])
    cell_reco = cell_labels(reco["pt1"], reco["eta1"], reco["pt2"], reco["eta2"])

    counts_all = {int(c): int(np.count_nonzero(cell_gen == c)) for c in range(20)}
    keep = np.zeros(n, dtype=bool)
    kept_per_cell = {}
    usable_pre_cap = {}
    for c in USABLE_CELLS:
        idx = np.flatnonzero(cell_gen == c)
        take = idx[:CAP_PER_CELL]
        keep[take] = True
        kept_per_cell[int(c)] = int(take.size)
        usable_pre_cap[int(c)] = int(idx.size)
    world = np.flatnonzero(keep)
    if limit:
        world = world[:limit]
        kept_per_cell = {int(c): int(np.count_nonzero(cell_gen[world] == c))
                         for c in USABLE_CELLS}
    return {
        "event_id": event_id,
        "gen": gen,
        "reco": reco,
        "mgen": mgen,
        "cell_gen": cell_gen,
        "cell_reco": cell_reco,
        "world": world,
        "counts_all": counts_all,
        "kept_per_cell": kept_per_cell,
        "usable_pre_cap": usable_pre_cap,
        "n_events_file": int(n),
    }


def sample_masses(keys, table_path):
    tab = np.sort(np.asarray(np.load(table_path)["onia_m"], dtype=np.float64))
    u = uniforms(keys, 0, "mass", 1)[:, 0]
    idx = np.minimum((u * tab.size).astype(np.int64), tab.size - 1)
    return tab[idx]


# ---------------------------------------------------------------------------
# chains
# ---------------------------------------------------------------------------
def step_defs():
    steps = [
        dict(name="O", label="O chain: generator four-vectors, no rebuild, no kernel",
             donor="gen4vec", mass=None, kernel=None, subset="all"),
        dict(name="Z0", label="Z0 identity: rebuild at own gen mass, no kernel",
             donor="genkin", mass="gen", kernel=None, subset="all"),
        dict(name="Z1", label="Z1: mass resampled from the pre-radiation table, no kernel",
             donor="genkin", mass="table", kernel=None, subset="all"),
        dict(name="Z2a", label="Z2a: + kernel energy part only (dth=0)",
             donor="genkin", mass="table",
             kernel=dict(kern="v2", s=0.0, dtheta=False), subset="all"),
        dict(name="Z2b", label="Z2b: + kernel direction part (full entries)",
             donor="genkin", mass="table",
             kernel=dict(kern="v2", s=0.0, dtheta=True), subset="all"),
        dict(name="Z3a", label="Z3a: keep pairs whose rep-0 pseudo data R passes acceptance",
             donor="genkin", mass="table",
             kernel=dict(kern="v2", s=0.0, dtheta=True), subset="accR"),
        dict(name="Z3b", label="Z3b: donor kinematics = R",
             donor="rkin", mass="table",
             kernel=dict(kern="v2", s=0.0, dtheta=True), subset="accR"),
        dict(name="Z4", label="Z4: keep only R with mass in [81, 101) GeV (nominal E)",
             donor="rkin", mass="table",
             kernel=dict(kern="v2", s=0.0, dtheta=True), subset="rwin"),
    ]
    for s in S_VALUES_Z2B:
        if s == 0.0:
            continue
        steps.append(dict(name="Z2b_s%+g" % s,
                          label="Z2b s_FSR scan point s=%g (dth kept)" % s,
                          donor="genkin", mass="table",
                          kernel=dict(kern="v2", s=float(s), dtheta=True), subset="all"))
    steps.append(dict(name="Z2b_s-1_nodth",
                      label="Z2b s=-1 with dth=0 (implementation test: must equal Z1)",
                      donor="genkin", mass="table",
                      kernel=dict(kern="v2", s=-1.0, dtheta=False), subset="all"))
    for s in S_VALUES_Z4:
        if s == 0.0:
            continue
        steps.append(dict(name="Z4_s%+g" % s,
                          label="Z4 s_FSR scan point s=%g (dth kept)" % s,
                          donor="rkin", mass="table",
                          kernel=dict(kern="v2", s=float(s), dtheta=True), subset="rwin"))
    steps.append(dict(name="Z4_oldkernel",
                      label="Z4 with the old Z-QEDon kernel (fsr_kernel_v1.npz)",
                      donor="rkin", mass="table",
                      kernel=dict(kern="v1", s=0.0, dtheta=True), subset="rwin"))
    return steps


EXPECTATIONS = {
    "O": "reference: the absolute O fit is the denominator of every deviation",
    "Z0": "identical to O bin by bin (blocking); mu and sigma equal far below 1e-6 relative",
    "Z1": "narrower than O: the pre-radiation line shape has no detector smearing, "
          "so sigma_Z1 < sigma_O",
    "Z2a": "the kernel energy loss broadens Z1 and moves mu slightly down, recovering "
           "part of the O width",
    "Z2b": "the direction part is second order in the mass; |Z2b - Z2a| should be tiny",
    "Z3a": "acceptance-only selection of the pseudo data: small effect on peak and width",
    "Z3b": "donor kinematics replaced by the reco-level R: mass resolution close to O",
    "Z4": "reco mass window [81, 101) GeV: tiny effect; Z4 is the nominal E chain",
    "Z2b_s-1": "at s=-1 the kernel is the identity apart from dth; with dth kept the "
               "width should sit close to Z1",
    "Z2b_s-1_nodth": "must equal Z1 exactly (root finder: kernel identity, "
                     "implementation test)",
    "scan_Z2b": "increasing s increases the energy loss: mu decreases and sigma "
                "increases monotonically with s",
    "scan_Z4": "same monotone s dependence at the nominal E point",
    "Z4_oldkernel": "the old v1 kernel has a similar mean energy loss (0.01843 vs "
                    "0.01815) but a larger dth tail; Z4_old should be close to Z4",
}


def kernel_ops(kern, s, dtheta):
    def sample(opt, skey, rep):
        return sample_entries_keyed(kern, opt, skey, rep, purpose="kernel",
                                    s=float(s), dtheta=bool(dtheta))

    return {"mode": "redraw", "entries": None, "sample": sample,
            "apply": kern.apply_entries}


def run_kwargs(step, ctx, idx):
    n = int(idx.size)
    kw = dict(q1=ctx["q1"][idx], q2=ctx["q2"][idx],
              weight=np.ones(n, dtype=np.float64),
              keys=ctx["keys"][idx], region="z", n_os=N_OS, model=ctx["model"])
    if step["donor"] == "gen4vec":
        kw["mu1"] = {k: ctx["g4_1"][k][idx] for k in MU_FIELDS}
        kw["mu2"] = {k: ctx["g4_2"][k][idx] for k in MU_FIELDS}
    else:
        src = ctx["rkin"] if step["donor"] == "rkin" else ctx["gen"]
        for f in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2"):
            kw[f] = src[f][idx]
    if step["mass"] == "gen":
        kw["mass"] = ctx["mgen"][idx]
    elif step["mass"] == "table":
        kw["mass"] = ctx["mtab"][idx]
    if step["kernel"] is not None:
        k = step["kernel"]
        kw["kernel"] = kernel_ops(ctx["kernels"][k["kern"]], k["s"], k["dtheta"])
    return kw


def run_step(step, ctx):
    idx = ctx["subsets"][step["subset"]]
    wait_for_memory("step " + step["name"], min_phys_gb=0.5, min_commit_gb=3.0)
    kw = run_kwargs(step, ctx, idx)
    for attempt in range(6):
        acc = RecAcc("z", ctx["edges01"], store_mass=(step["name"] == "Z0"))
        t0 = time.time()
        try:
            acc, diag = run_chain(acc=acc, **kw)
            break
        except MemoryError:
            del acc
            gc.collect()
            if attempt == 5:
                raise
            print("[mem] %s: MemoryError in chain, retry %d" % (step["name"], attempt + 1),
                  flush=True)
            wait_for_memory("retry " + step["name"], min_phys_gb=0.5, min_commit_gb=3.0,
                            max_wait_s=600.0)
            time.sleep(20.0 + 20.0 * attempt)
    wall = time.time() - t0
    rec, near = acc.arrays()
    rec["ev"] = idx[rec["ev"]]
    near["ev"] = idx[near["ev"]]
    h20, s2_20 = histograms(acc)
    acc.drop_records()
    return dict(rec=rec, near=near, h20=h20, s2_20=s2_20, diag=diag,
                wall_s=wall, n_pairs=int(idx.size))


# ---------------------------------------------------------------------------
# bootstrap
# ---------------------------------------------------------------------------
def boot_multiplicities(n_events, n_boot, rng, chunk=20):
    M = np.zeros((n_events, n_boot), dtype=np.uint8)
    p = np.full(n_events, 1.0 / n_events)
    for b0 in range(0, n_boot, chunk):
        b1 = min(b0 + chunk, n_boot)
        draws = rng.multinomial(n_events, p, size=b1 - b0).T
        if draws.size and draws.max() > 250:
            raise RuntimeError("bootstrap multiplicity overflow in uint8")
        M[:, b0:b1] = draws.astype(np.uint8)
    return M


def _boot_block(Hb, ev, b, ok, w, M, lo, hi, depth=0):
    """Bin one block of world events, splitting it on transient MemoryError."""
    if hi <= lo:
        return
    m = ok & (ev >= lo) & (ev < hi)
    if not m.any():
        return
    try:
        idx = (ev[m] - lo) * N_BINS01 + b[m]
        h = np.bincount(idx, weights=w[m], minlength=(hi - lo) * N_BINS01)
        Hb += h.reshape(hi - lo, N_BINS01).T @ M[lo:hi].astype(np.float64)
    except MemoryError:
        gc.collect()
        if depth >= 5 or (hi - lo) <= 64:
            raise
        mid = (lo + hi) // 2
        wait_for_memory("bootstrap block", min_phys_gb=0.4, min_commit_gb=2.0,
                        max_wait_s=300.0)
        time.sleep(5.0 + 5.0 * depth)
        _boot_block(Hb, ev, b, ok, w, M, lo, mid, depth + 1)
        _boot_block(Hb, ev, b, ok, w, M, mid, hi, depth + 1)


def accumulate_boot(rec, M, n_world, block=4000, attempts=4):
    """Per-step resampled 0.1 GeV histograms, memory-lean (no global sort).

    Entries are grouped by their (already world-indexed) event id in blocks, so
    each block touches only a few MB of temporaries even at full statistics.
    The whole accumulation is retried after a gated wait when the machine runs
    out of commit mid-way (other jobs on this box spike by tens of GB).
    """
    lut = np.zeros(129, dtype=bool)
    lut[list(USABLE_CELLS)] = True
    ev = rec["ev"]
    b = rec["b01"].astype(np.int32)
    w = rec["w"]
    nrep = M.shape[1]
    last = None
    for attempt in range(attempts):
        try:
            cells = rec["cell"].astype(np.int16)
            ok = lut[cells + 1]
            del cells
            Hb = np.zeros((N_BINS01, nrep), dtype=np.float64)
            for lo in range(0, n_world, block):
                hi = min(lo + block, n_world)
                _boot_block(Hb, ev, b, ok, w, M, lo, hi)
            return Hb
        except MemoryError as exc:  # transient, machine-wide commit exhaustion
            last = exc
            gc.collect()
            print("[mem] bootstrap accumulation attempt %d failed (%s)"
                  % (attempt + 1, exc), flush=True)
            wait_for_memory("bootstrap retry", min_phys_gb=0.6, min_commit_gb=3.5,
                            max_wait_s=3600.0)
            time.sleep(20.0 + 20.0 * attempt)
    raise last


def sumw2_01(h20, s2_20):
    return merged(s2_20).reshape(N_BINS01, 5).sum(axis=1)


def fit_boot_step(Hb, s2, n_reps):
    mus = np.full(n_reps, np.nan)
    sgs = np.full(n_reps, np.nan)
    conv = np.zeros(n_reps, dtype=bool)
    for b in range(n_reps):
        h = Hb[:, b]
        if h.sum() <= 0:
            continue
        try:
            fb = fit_20(h, s2)
            mus[b] = fb.params[1]
            sgs[b] = fb.params[2]
            conv[b] = bool(fb.converged)
        except Exception:  # noqa: BLE001 - reported as missing rep
            pass
    return mus, sgs, conv


def boot_block(Hb_map, s2_map, names, n_reps, o_name="O"):
    """Fit every resampled histogram; returns per-step arrays."""
    out = {}
    for nm in names:
        mus, sgs, conv = fit_boot_step(Hb_map[nm], s2_map[nm], n_reps)
        out[nm] = {"mu": mus, "sigma": sgs, "converged": conv}
    return out


def boot_report(fits, order, central, n_reps):
    o = fits["O"]
    o_mu, o_sg = o["mu"], o["sigma"]
    ok_o = np.isfinite(o_mu) & np.isfinite(o_sg)
    out = {"steps": {}, "increments": {}, "n_reps": int(n_reps)}
    for nm in order:
        f = fits[nm]
        ok = np.isfinite(f["mu"]) & np.isfinite(f["sigma"])
        block = {"n_ok": int(ok.sum()),
                 "n_converged": int(f["converged"].sum())}
        if ok.sum() > 1:
            block["mu_median"] = float(np.median(f["mu"][ok]))
            block["mu_err_boot"] = float(np.std(f["mu"][ok], ddof=1))
            block["sigma_median"] = float(np.median(f["sigma"][ok]))
            block["sigma_err_boot"] = float(np.std(f["sigma"][ok], ddof=1))
        both = ok & ok_o
        if both.sum() > 1 and nm != "O":
            rel_mu = 100.0 * (f["mu"][both] - o_mu[both]) / o_mu[both]
            rel_sg = 100.0 * (f["sigma"][both] - o_sg[both]) / o_sg[both]
            block["rel_mu_pct_boot_mean"] = float(np.mean(rel_mu))
            block["rel_mu_pct_boot_err"] = float(np.std(rel_mu, ddof=1))
            block["rel_sigma_pct_boot_mean"] = float(np.mean(rel_sg))
            block["rel_sigma_pct_boot_err"] = float(np.std(rel_sg, ddof=1))
        out["steps"][nm] = block

    for i in range(1, len(order)):
        nm, prev = order[i], order[i - 1]
        f, p = fits[nm], fits[prev]
        if nm == "O" or prev == "O":
            pass
        ok = (np.isfinite(f["mu"]) & np.isfinite(f["sigma"])
              & np.isfinite(p["mu"]) & np.isfinite(p["sigma"]) & ok_o)
        inc = {"vs_previous_step": prev,
               "n_pairs": int(ok.sum())}
        inc_mu = 100.0 * ((f["mu"][ok] - o_mu[ok]) / o_mu[ok]
                          - (p["mu"][ok] - o_mu[ok]) / o_mu[ok])
        inc_sg = 100.0 * ((f["sigma"][ok] - o_sg[ok]) / o_sg[ok]
                          - (p["sigma"][ok] - o_sg[ok]) / o_sg[ok])
        if ok.sum() > 1:
            inc["increment_mu_pp_mean"] = float(np.mean(inc_mu))
            inc["increment_mu_pp_err"] = float(np.std(inc_mu, ddof=1))
            inc["increment_sigma_pp_mean"] = float(np.mean(inc_sg))
            inc["increment_sigma_pp_err"] = float(np.std(inc_sg, ddof=1))
        # central-point increment and significance
        cm, cs = central.get((nm, "mu")), central.get((nm, "sigma"))
        pm, ps = central.get((prev, "mu")), central.get((prev, "sigma"))
        if None not in (cm, cs, pm, ps):
            d_mu = (cm - pm) / central[("O", "mu")] * 100.0
            d_sg = (cs - ps) / central[("O", "sigma")] * 100.0
            inc["increment_mu_pp_central"] = float(d_mu)
            inc["increment_sigma_pp_central"] = float(d_sg)
            if ok.sum() > 1 and inc["increment_sigma_pp_err"] > 0:
                inc["significance_sigma"] = float(d_sg / inc["increment_sigma_pp_err"])
            if ok.sum() > 1 and inc["increment_mu_pp_err"] > 0:
                inc["significance_mu"] = float(d_mu / inc["increment_mu_pp_err"])
            significant = (abs(d_sg) > 0.3 and ok.sum() > 1
                           and abs(d_sg) > 3.0 * inc["increment_sigma_pp_err"])
            inc["significant_contribution"] = bool(significant)
        out["increments"][nm] = inc
    return out


# ---------------------------------------------------------------------------
# identity
# ---------------------------------------------------------------------------
def rebuild_identity(world, idx_world, gen, mgen):
    j1 = muons_from_kinematics(gen["pt1"], gen["eta1"], gen["phi1"])
    j2 = muons_from_kinematics(gen["pt2"], gen["eta2"], gen["phi2"])
    r1, r2 = rebuild_at_mass_4vec(gen["pt1"], gen["eta1"], gen["phi1"],
                                  gen["pt2"], gen["eta2"], gen["phi2"], mgen)
    p1 = np.sqrt(j1["px"] ** 2 + j1["py"] ** 2 + j1["pz"] ** 2)
    p2 = np.sqrt(j2["px"] ** 2 + j2["py"] ** 2 + j2["pz"] ** 2)
    q1 = np.sqrt(r1["px"] ** 2 + r1["py"] ** 2 + r1["pz"] ** 2)
    q2 = np.sqrt(r2["px"] ** 2 + r2["py"] ** 2 + r2["pz"] ** 2)
    rel1 = np.abs(q1 - p1) / np.maximum(p1, 1e-12)
    rel2 = np.abs(q2 - p2) / np.maximum(p2, 1e-12)
    m_reb = mass_of({k: r1[k] + r2[k] for k in MU_FIELDS})
    dm = np.abs(m_reb - mgen)
    ev = world["event_id"][idx_world]
    am1 = int(np.argmax(rel1))
    am2 = int(np.argmax(rel2))
    amm = int(np.argmax(dm))
    return {
        "definition": "rebuild_at_mass_4vec(gen kinematics, per-pair gen mass) vs "
                      "muons_from_kinematics(gen kinematics)",
        "n_pairs": int(idx_world.size),
        "max_rel_p_diff_mu1": float(rel1[am1]),
        "max_rel_p_diff_mu2": float(rel2[am2]),
        "max_rel_p_diff": float(max(rel1.max(), rel2.max())),
        "argmax_event_id_mu1": int(ev[am1]),
        "argmax_event_id_mu2": int(ev[am2]),
        "criterion_rel_p": 1e-12,
        "pass_rel_p": bool(max(rel1.max(), rel2.max()) <= 1e-12),
        "max_abs_mass_diff_gev": float(dm[amm]),
        "argmax_mass_event_id": int(ev[amm]),
        "criterion_mass_diff_gev": 1e-6,
        "pass_mass_diff": bool(dm.max() <= 1e-6),
        "mass_diff_p999_gev": float(np.quantile(dm, 0.999)),
    }

# ---------------------------------------------------------------------------
# identity checks
# ---------------------------------------------------------------------------
def compare_entries(rec_o, rec_z0, h20_o, h20_z0, ev_ids):
    """Entry-level and histogram-level comparison of O against Z0."""
    out = {
        "n_entries_O": int(rec_o["ev"].size),
        "n_entries_Z0": int(rec_z0["ev"].size),
        "entry_sequence_identical": False,
        "n_differing_entries": -1,
        "n_differing_bins_20cells": -1,
        "merged_hist_identical": False,
        "per_cell_hist_identical": False,
    }
    if rec_o["ev"].size == rec_z0["ev"].size:
        same_seq = (np.array_equal(rec_o["ev"], rec_z0["ev"])
                    and np.array_equal(rec_o["cell"], rec_z0["cell"])
                    and np.array_equal(rec_o["w"], rec_z0["w"]))
        out["entry_sequence_identical"] = bool(same_seq)
        diff = rec_o["b01"] != rec_z0["b01"]
        ndiff = int(diff.sum())
        out["n_differing_entries"] = ndiff
        if rec_z0["m"].size:
            m = rec_z0["m"]
            # The identity histogram is the 0.02 GeV ladder grid, so the bin-flip
            # risk must be measured against 0.02 GeV edges (a subset of the
            # 0.1 GeV bootstrap edges would understate it).
            bw = float(HIST_BIN)
            frac = np.mod(m - Z_WINDOW[0], bw)
            dist = np.minimum(frac, bw - frac)
            dd = dist[diff]
            out["max_edge_distance_of_differing_gev"] = float(dd.max()) if ndiff else 0.0
            out["n_differing_within_1e_6_of_edge"] = int((dd <= 1e-6).sum())
            out["all_differing_within_1e_6_of_edge"] = bool(
                dd.size == 0 or np.all(dd <= 1e-6))
            near = dist <= 1e-6
            n_near = int(near.sum())
            out["n_entries_within_1e_6_of_edge"] = n_near
            out["edge_grid_gev"] = bw
            frac01 = np.mod(m - Z_WINDOW[0], float(BOOT_BIN))
            dist01 = np.minimum(frac01, float(BOOT_BIN) - frac01)
            out["n_entries_within_1e_6_of_edge_grid_0p1"] = int((dist01 <= 1e-6).sum())
            sel = np.flatnonzero(near)  # list every near-edge pair (criterion)
            pairs = []
            for j in sel:
                pairs.append({
                    "event_id": int(ev_ids[int(rec_z0["ev"][j])]),
                    "cell": int(rec_z0["cell"][j]),
                    "hist_bin": int(rec_z0["b01"][j]),
                    "reco_mass_gev": float(m[j]),
                    "distance_to_edge_gev": float(dist[j]),
                })
            out["near_edge_entries"] = pairs
            out["near_edge_listed_truncated"] = False
    out["merged_hist_identical"] = bool(np.array_equal(merged(h20_o), merged(h20_z0)))
    out["per_cell_hist_identical"] = bool(np.array_equal(h20_o, h20_z0))
    out["n_differing_bins_20cells"] = int(np.count_nonzero(h20_o != h20_z0))
    out["pass"] = bool(out["entry_sequence_identical"]
                       and out["all_differing_within_1e_6_of_edge"]
                       and out["merged_hist_identical"])
    return out


def compare_kernel_identity(h_z1, h_test, h20_z1, h20_test):
    d = np.abs(merged(h_z1) - merged(h_test))
    return {
        "definition": "Z2b with s=-1 and dth=0 vs Z1 (exact FSR kernel identity)",
        "merged_hist_identical": bool(np.array_equal(merged(h_z1), merged(h_test))),
        "per_cell_hist_identical": bool(np.array_equal(h20_z1, h20_test)),
        "max_abs_hist_diff": float(d.max()),
        "n_differing_bins": int(np.count_nonzero(d > 0)),
        "pass": bool(np.array_equal(merged(h_z1), merged(h_test))),
    }


# ---------------------------------------------------------------------------
# bootstrap driver
# ---------------------------------------------------------------------------
def fit_boot_arrays(Hb, s2, n_reps):
    mus, sgs, conv = fit_boot_step(Hb, s2, n_reps)
    return {"mu": mus, "sigma": sgs, "converged": conv}


def run_bootstrap(args, doc, Hb_map, s2_map, t_start):
    order = [nm for nm in doc.get("step_order", []) if nm in Hb_map]
    n_reps = int(args.n_boot)
    central = {}
    for nm in order:
        f = doc["steps"].get(nm, {}).get("fit_0p02")
        if f:
            central[(nm, "mu")] = f["mu"]
            central[(nm, "sigma")] = f["sigma"]
    old_win = anchorfit.WINDOWS["z"]
    anchorfit.WINDOWS["z"] = (Z_WINDOW[0], Z_WINDOW[1], BOOT_BIN)
    reduced = False
    try:
        t0 = time.time()
        fits = {}
        first = order[0]
        fits[first] = fit_boot_arrays(Hb_map[first][:, :n_reps], s2_map[first], n_reps)
        per_rep = (time.time() - t0) / max(n_reps, 1)
        projected = per_rep * n_reps * len(order)
        print("[boot] per-rep %.3f s, projected %.0f s for %d steps x %d reps"
              % (per_rep, projected, len(order), n_reps), flush=True)
        if projected > BOOT_TIME_BUDGET_S and n_reps > N_BOOT_REDUCED:
            n_reps = N_BOOT_REDUCED
            reduced = True
            fits = {}
            for nm in order:
                fits[nm] = fit_boot_arrays(Hb_map[nm][:, :n_reps], s2_map[nm], n_reps)
        else:
            for nm in order[1:]:
                fits[nm] = fit_boot_arrays(Hb_map[nm][:, :n_reps], s2_map[nm], n_reps)
        boot_wall = time.time() - t0
    finally:
        anchorfit.WINDOWS["z"] = old_win
    rep = boot_report(fits, order, central, n_reps)
    rep["reduced"] = bool(reduced)
    rep["n_reps_requested"] = int(args.n_boot)
    rep["bin_gev"] = BOOT_BIN
    rep["seed"] = SEED_BOOT
    rep["resampling"] = ("multinomial multiplicities of the world pairs, identical "
                         "for every step; sumw2 from the central histogram (Pearson "
                         "scale only); fits at 0.1 GeV with the same multi-start")
    rep["wall_s"] = float(boot_wall)
    rep["projected_full_s"] = float(projected)
    return rep


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------
def boot_only(args, suffix, t_start):
    with open(args.out, "r", encoding="utf-8") as fh:
        doc = json.load(fh)
    limit = int(doc.get("settings", {}).get("limit", 0))
    world = build_world(limit=limit)
    n_world = int(world["world"].size)
    Hb_map = {}
    s2_map = {}
    for nm in doc.get("step_order", []):
        path = os.path.join(args.work, "step_%s%s.npz" % (nm.replace("+", "p"), suffix))
        if not os.path.exists(path):
            print("[boot] missing", path, flush=True)
            continue
        z = np.load(path)
        Hb_map[nm] = z["Hb"]
        s2_map[nm] = (z["s2_01"] if "s2_01" in z.files
                      else merged(z["s2_20"]).reshape(N_BINS01, 5).sum(axis=1))
    doc["bootstrap"] = run_bootstrap(args, doc, Hb_map, s2_map, t_start)
    doc["status"] = "done"
    doc["finished_at"] = now()
    doc["wall_s"] = time.time() - t_start
    write_json(args.out, doc)
    print("bootstrap written: %s" % args.out, flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description="T8a-r3 Y4.3 Z identity ladder")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "verify", "T8a-r3", "Y4_ladder_z.json"))
    ap.add_argument("--work", default=os.path.join(ROOT, "work", "z_ladder"))
    ap.add_argument("--tag", default="")
    ap.add_argument("--central-only", action="store_true")
    ap.add_argument("--boot-only", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="skip steps already completed in --out and reuse their npz")
    ap.add_argument("--n-boot", type=int, default=N_BOOT_MAX)
    args = ap.parse_args(argv)
    suffix = ("_" + args.tag) if args.tag else ""
    os.makedirs(args.work, exist_ok=True)
    t_start = time.time()

    if args.boot_only:
        return boot_only(args, suffix, t_start)

    world = build_world(limit=args.limit)
    idx_world = world["world"]
    n_world = int(idx_world.size)
    ev_ids = world["event_id"][idx_world]

    model = load_b0()
    kern_v2 = FsrKernel.load(path=KERNEL_V2, state="z", variant="nominal")
    kern_v1 = FsrKernel.load(path=KERNEL_V1, state="z", variant="nominal")

    gen = {k: world["gen"][k][idx_world] for k in GEN_FIELDS}
    q1 = np.asarray(gen["q1"], dtype=np.int8)
    q2 = np.asarray(gen["q2"], dtype=np.int8)
    keys = event_key(ev_ids)
    mgen = world["mgen"][idx_world]
    mtab = sample_masses(keys, MASS_V2)

    g4_1 = muons_from_kinematics(gen["pt1"], gen["eta1"], gen["phi1"])
    g4_2 = muons_from_kinematics(gen["pt2"], gen["eta2"], gen["phi2"])
    g4_1 = {k: g4_1[k] for k in MU_FIELDS}
    g4_2 = {k: g4_2[k] for k in MU_FIELDS}
    onia_pt = np.hypot(gen["pt1"] * np.cos(gen["phi1"]) + gen["pt2"] * np.cos(gen["phi2"]),
                       gen["pt1"] * np.sin(gen["phi1"]) + gen["pt2"] * np.sin(gen["phi2"]))

    # R: rep-0 pseudo-data copy of the Z2b world (gen kinematics + sampled mass
    # + kernel entry rep 0) -- the acceptance/mass-window selector of Z3/Z4
    r1, r2 = rebuild_at_mass_4vec(gen["pt1"], gen["eta1"], gen["phi1"],
                                  gen["pt2"], gen["eta2"], gen["phi2"], mtab)
    ent0, nfb0 = sample_entries_keyed(kern_v2, onia_pt, keys, 0,
                                      purpose="kernel", s=0.0, dtheta=True)
    b1, b2 = kern_v2.apply_entries(four_array(r1), four_array(r2), ent0)
    R = pseudo_copy(four_dict(b1), four_dict(b2), q1, q2, keys, model, rep=0)
    accR = np.flatnonzero(R["accepted"])
    win_mask = (R["mass"] >= 81.0) & (R["mass"] < 101.0)
    rwin = np.flatnonzero(R["accepted"] & win_mask)
    subsets = {"all": np.arange(n_world), "accR": accR, "rwin": rwin}
    rkin = {k: R[k] for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2")}

    ctx = dict(model=model, gen=gen, q1=q1, q2=q2, keys=keys, mgen=mgen,
               mtab=mtab, g4_1=g4_1, g4_2=g4_2, rkin=rkin,
               kernels={"v2": kern_v2, "v1": kern_v1},
               edges01=EDGES01, subsets=subsets)

    doc = {
        "task": "T8a-r3 Y4.3 Z (dimuon) identity ladder",
        "driver": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_ladder_z.py",
        "status": "running",
        "started_at": now(),
        "settings": {
            "seed_rng": SEED_RNG, "seed_bootstrap": SEED_BOOT, "n_os": N_OS,
            "cap_per_cell": CAP_PER_CELL, "usable_cells": list(USABLE_CELLS),
            "excluded_cells": list(EXCLUDED_CELLS), "sigma0_starts": list(SIGMA0S),
            "s_values": list(S_VALUES), "s_values_z2b": list(S_VALUES_Z2B),
            "s_values_z4": list(S_VALUES_Z4),
            "s_values_note": ("the book set is s in (-1,-0.9,-0.75,-0.5,-0.25,0,+0.1); "
                              "both scans add one s=-0.1 point on Lead request (m00444, "
                              "m00673), so Z2b and Z4 each carry 8 points and the "
                              "pre-registered points are untouched"),
            "hist_bin_gev": HIST_BIN,
            "bootstrap_bin_gev": BOOT_BIN,
            "memory_gate": {"step_min_phys_gb": 0.5, "step_min_commit_gb": 3.0,
                            "note": ("implementation-only guard: the gate waits for machine "
                                     "headroom so tiny allocations do not fail when another "
                                     "job spikes commit; thresholds relaxed in this run "
                                     "because free PHYSICAL memory is normally 1-2 GB on "
                                     "this box while commit headroom is the real limit. "
                                     "physics settings unchanged")},
            "bootstrap_reps_requested": int(args.n_boot),
            "torch_threads": int(torch.get_num_threads()),
            "limit": int(args.limit),
        },
        "environment": {
            "python": sys.version.split()[0], "numpy": np.__version__,
            "torch": torch.__version__,
            "machine": os.environ.get("COMPUTERNAME", "unknown"),
            "date": now(),
        },
        "inputs": {
            "cz_pseudo_val.npz": {"path": relpath(CZ_PATH), "sha256": sha256(CZ_PATH)},
            "fsr_kernel_v2.npz": {"path": relpath(KERNEL_V2), "sha256": sha256(KERNEL_V2)},
            "fsr_kernel_v1.npz": {"path": relpath(KERNEL_V1), "sha256": sha256(KERNEL_V1)},
            "z_mass_table_v2.npz": {"path": relpath(MASS_V2), "sha256": sha256(MASS_V2)},
            "b0_gauss_params_v2.json": {"path": relpath(B0_PARAMS),
                                        "sha256": sha256(B0_PARAMS)},
        },
        "selection": {
            "rule": ("D48 Z cells = ieta x ipt with ipt in {3,4}; drop e0_p3 (cell 3) "
                     "and e3_p3 (cell 18) per the V3/W2 fallback; usable cells = "
                     "ieta*5+ipt for (ieta,ipt) in [(0,4),(1,3),(1,4),(2,3),(2,4),(3,4)]"),
            "usable_cells": list(USABLE_CELLS),
            "usable_cell_labels": ["e0_p4", "e1_p3", "e1_p4", "e2_p3", "e2_p4", "e3_p4"],
            "gen_cell_counts_all": {str(k): int(v) for k, v in world["counts_all"].items()},
            "usable_pre_cap": {str(k): int(v) for k, v in world["usable_pre_cap"].items()},
            "kept_per_cell": {str(k): int(v) for k, v in world["kept_per_cell"].items()},
            "n_events_file": int(world["n_events_file"]),
            "n_world_pairs": n_world,
            "cap_applied_cells": [int(c) for c in USABLE_CELLS
                                  if world["usable_pre_cap"][int(c)] > CAP_PER_CELL],
            "order": "first CAP_PER_CELL pairs per cell in event_id sort order",
        },
        "expectations": {k: {"expected": v, "recorded_at": now()}
                         for k, v in EXPECTATIONS.items()},
        "R_copy": {
            "definition": ("rep-0 pseudo-data copy of the Z2b world (gen kinematics + "
                           "sampled mass + kernel entry rep 0) with B0 rep 0"),
            "n_pairs": n_world,
            "n_accepted": int(accR.size),
            "acceptance_fraction": float(accR.size / max(n_world, 1)),
            "n_mass_window_81_101": int(rwin.size),
            "mass_window_fraction_of_accepted": float(rwin.size / max(accR.size, 1)),
            "n_kernel_fallback_bin": int(nfb0),
            "mass_median_gev": float(np.median(R["mass"])),
        },
        "steps": {},
        "step_order": [],
        "identity": {"rebuild": rebuild_identity(world, idx_world, gen, mgen)},
        "s_scan": {},
        "old_kernel_variant": {},
        "per_cell_fits": {},
        "bootstrap": {},
        "stop_conditions": {},
        "wall_s": None,
    }
    steps = step_defs()
    doc["step_order"] = [s["name"] for s in steps]
    if args.resume and os.path.exists(args.out):
        try:
            with open(args.out, "r", encoding="utf-8") as fh:
                old_doc = json.load(fh)
            reused = []
            for nm, e in (old_doc.get("steps") or {}).items():
                if nm in doc["step_order"] and e.get("fit_0p02") and not e.get("error"):
                    doc["steps"][nm] = e
                    reused.append(nm)
            if old_doc.get("identity"):
                doc["identity"] = old_doc["identity"]
                edge = (doc["identity"].get("histogram") or {}).get("edge_grid_gev")
                if edge != HIST_BIN:
                    # near-edge bookkeeping changed grid: redo O and Z0 so the
                    # identity section comes from the current code
                    for nm in ("O", "Z0"):
                        doc["steps"].pop(nm, None)
                    doc["identity"] = {"rebuild": doc["identity"].get("rebuild")}
                    print("[resume] identity edge grid %r != %r: O and Z0 will rerun"
                          % (edge, HIST_BIN), flush=True)
            print("[resume] carried over %d completed step(s) from %s: %s"
                  % (len(reused), os.path.basename(args.out), ",".join(reused)),
                  flush=True)
        except Exception as exc:  # noqa: BLE001 - a broken out file means a fresh run
            print("[resume] could not read %s (%s: %s); fresh run"
                  % (args.out, type(exc).__name__, exc), flush=True)
    write_json(args.out, doc)
    print("[init] n_world %d, R accepted %d, window %d, fallback %d (%.1fs)"
          % (n_world, accR.size, rwin.size, nfb0, time.time() - t_start), flush=True)

    rng = np.random.default_rng(SEED_BOOT)
    n_boot = int(args.n_boot)
    M = boot_multiplicities(n_world, n_boot, rng)

    Hb_map = {}
    s2_map = {}
    keep_rec = {}
    ok_steps = []
    resume_done = set()
    if args.resume:
        resume_done = {nm for nm, e in doc["steps"].items()
                       if e.get("fit_0p02") and not e.get("error")}
        print("[resume] %d step(s) already complete: %s"
              % (len(resume_done), ",".join(sorted(resume_done))), flush=True)
    for step in steps:
        name = step["name"]
        t0 = time.time()
        if name in resume_done:
            npath = os.path.join(args.work, "step_%s%s.npz"
                                 % (name.replace("+", "p"), suffix))
            try:
                z = np.load(npath)
                Hb_map[name] = z["Hb"]
                s2_map[name] = (z["s2_01"] if "s2_01" in z.files
                                else sumw2_01(z["h20"], z["s2_20"]))
                ok_steps.append(name)
                del z
                print("[resume] %-16s reused (%s)" % (name, os.path.basename(npath)),
                      flush=True)
                continue
            except Exception as exc:  # noqa: BLE001 - rerun this step
                print("[resume] %s npz unusable (%s: %s); rerunning"
                      % (name, type(exc).__name__, exc), flush=True)
                resume_done.discard(name)
        try:
            res = run_step(step, ctx)
            ok_steps.append(name)
            m2000 = merged(res["h20"])
            s2000 = merged(res["s2_20"])
            tfit = time.time()
            fit = fit_summary(fit_20(m2000, s2000))
            fit_wall = time.time() - tfit
            Hb = accumulate_boot(res["rec"], M, n_world)
            Hb_map[name] = Hb
            s2_map[name] = sumw2_01(res["h20"], res["s2_20"])
            np.savez_compressed(
                os.path.join(args.work, "step_%s%s.npz" % (name.replace("+", "p"), suffix)),
                h20=res["h20"], s2_20=res["s2_20"], merged=m2000, merged_sumw2=s2000,
                s2_01=s2_map[name], Hb=Hb)
            per_cell = {}
            for c in USABLE_CELLS:
                per_cell[str(int(c))] = {"counts_window": float(res["h20"][c].sum()),
                                         "sumw2_window": float(res["s2_20"][c].sum())}
            doc["steps"][name] = {
                "label": step["label"],
                "config": {
                    "donor": step["donor"], "mass": step["mass"],
                    "kernel": step["kernel"], "subset": step["subset"],
                    "n_pairs": int(res["n_pairs"]), "n_os": N_OS,
                    "keys": "event_key(event_id); rep index = copy index",
                },
                "run": {
                    "started_at": now(), "wall_s": float(res["wall_s"]),
                    "n_entries": int(res["diag"]["n_entries"]),
                    "n_fallback_bin": int(res["diag"]["n_fallback_bin"]),
                    "fit_wall_s": float(fit_wall),
                },
                "hist": {
                    "counts_total_window": float(m2000.sum()),
                    "sumw2_total_window": float(s2000.sum()),
                    "peak_bin_center": float(Z_WINDOW[0] + 0.02 * (np.argmax(m2000) + 0.5)),
                    "per_cell": per_cell,
                },
                "fit_0p02": fit,
            }
            if name in ("O", "Z0"):
                keep_rec[name] = res["rec"]
                if name == "Z0":
                    doc["identity"]["histogram"] = compare_entries(
                        keep_rec["O"], res["rec"],
                        np.load(os.path.join(args.work, "step_O%s.npz" % suffix))["h20"],
                        res["h20"], ev_ids)
                    keep_rec.pop("O", None)
                    keep_rec.pop("Z0", None)
            res.pop("rec", None)
            res.pop("near", None)
            doc["wall_s"] = time.time() - t_start
            write_json(args.out, doc)
            write_json(os.path.join(args.work, "progress%s.json" % suffix), {
                "last_step": name, "n_done": len(ok_steps), "wall_s": doc["wall_s"],
                "updated_at": now(),
            })
            print("[%7.1fs] %-16s entries %8d fit mu %9.4f sigma %7.4f chi2/ndf %6.2f (%.1fs)"
                  % (doc["wall_s"], name, res["diag"]["n_entries"], fit["mu"],
                     fit["sigma"], fit["chi2_ndf"], res["wall_s"]), flush=True)
        except Exception as exc:  # noqa: BLE001 - never drop a step silently
            doc["steps"][name] = {
                "label": step["label"], "config": step,
                "error": "%s: %s" % (type(exc).__name__, exc),
                "failed_at": now(),
            }
            doc["wall_s"] = time.time() - t_start
            write_json(args.out, doc)
            print("[%7.1fs] %-16s FAILED %s" % (doc["wall_s"], name, exc), flush=True)
            continue
        del res

    # ---- central deviations and increments --------------------------------
    ladder = ["Z0", "Z1", "Z2a", "Z2b", "Z3a", "Z3b", "Z4"]

    def fit_of(name):
        return doc["steps"].get(name, {}).get("fit_0p02")

    o = fit_of("O")
    if o:
        prev = None
        for name in ladder:
            f = fit_of(name)
            if not f:
                continue
            rmu = 100.0 * (f["mu"] - o["mu"]) / o["mu"]
            rsg = 100.0 * (f["sigma"] - o["sigma"]) / o["sigma"]
            doc["steps"][name]["deviation_vs_O"] = {
                "rel_mu_pct": float(rmu), "rel_sigma_pct": float(rsg),
                "reference": "O fit at 0.02 GeV",
            }
            inc = {"vs_previous_step": prev} if prev else {}
            pf = fit_of(prev) if prev else None
            if pf:
                inc["increment_mu_pp_central"] = float(
                    100.0 * ((f["mu"] - o["mu"]) - (pf["mu"] - o["mu"])) / o["mu"])
                inc["increment_sigma_pp_central"] = float(
                    100.0 * ((f["sigma"] - o["sigma"]) - (pf["sigma"] - o["sigma"])) / o["sigma"])
            doc["steps"][name]["increment"] = inc
            prev = name

    # ---- s scan -----------------------------------------------------------
    for base in ("Z2b", "Z4"):
        pts = []
        svals = S_VALUES_Z4 if base == "Z4" else S_VALUES_Z2B
        for s in svals:
            nm = base if s == 0.0 else "%s_s%+g" % (base, s)
            f = fit_of(nm)
            if not f:
                continue
            pts.append({
                "s": float(s), "step": nm, "mu": f["mu"], "sigma": f["sigma"],
                "rel_mu_pct": float(100.0 * (f["mu"] - o["mu"]) / o["mu"]) if o else None,
                "rel_sigma_pct": float(100.0 * (f["sigma"] - o["sigma"]) / o["sigma"]) if o else None,
                "chi2_ndf": f["chi2_ndf"],
            })
        pts.sort(key=lambda d: d["s"])
        if pts:
            doc["s_scan"][base] = {
                "points": pts,
                "endpoint_rel_mu_pct": [pts[0]["rel_mu_pct"], pts[-1]["rel_mu_pct"]],
                "endpoint_rel_sigma_pct": [pts[0]["rel_sigma_pct"], pts[-1]["rel_sigma_pct"]],
                "delta_rel_sigma_pct_full_scan": float(
                    pts[-1]["rel_sigma_pct"] - pts[0]["rel_sigma_pct"]),
                "delta_rel_mu_pct_full_scan": float(
                    pts[-1]["rel_mu_pct"] - pts[0]["rel_mu_pct"]),
                "monotone_mu_decreasing": bool(all(
                    pts[i]["mu"] >= pts[i + 1]["mu"] - 1e-9 for i in range(len(pts) - 1))),
                "monotone_sigma_increasing": bool(all(
                    pts[i]["sigma"] <= pts[i + 1]["sigma"] + 1e-9
                    for i in range(len(pts) - 1))),
            }
    fzm, fzp = fit_of("Z4_s-0.1"), fit_of("Z4_s+0.1")
    if fzm and fzp and o:
        doc["s_scan"]["Z4_s_pm_0p1"] = {
            "requested_by": "Lead (m00444), consumed by Y6(a)",
            "sigma_s_minus_0p1": fzm["sigma"],
            "sigma_s_plus_0p1": fzp["sigma"],
            "delta_sigma_gev": float(fzp["sigma"] - fzm["sigma"]),
            "delta_sigma_pct_of_O_sigma": float(
                100.0 * (fzp["sigma"] - fzm["sigma"]) / o["sigma"]),
            "mu_s_minus_0p1": fzm["mu"],
            "mu_s_plus_0p1": fzp["mu"],
            "delta_mu_gev": float(fzp["mu"] - fzm["mu"]),
            "note": ("Z4 (=nominal E, reco mass in [81, 101) GeV) width at s=-0.1 vs "
                     "s=+0.1; the difference is the FSR-scale sensitivity Y6(a) asks for"),
        }
    f1, fs = fit_of("Z1"), fit_of("Z2b_s-1")
    if f1 and fs and o:
        doc["s_scan"]["dth_vs_energy_split_at_s_minus_1"] = {
            "rel_sigma_pct_Z1_no_kernel": float(100.0 * (f1["sigma"] - o["sigma"]) / o["sigma"]),
            "rel_sigma_pct_Z2b_s-1_dth_on": float(100.0 * (fs["sigma"] - o["sigma"]) / o["sigma"]),
            "dth_contribution_pp": float(100.0 * (fs["sigma"] - f1["sigma"]) / o["sigma"]),
            "note": ("difference between Z2b at s=-1 with and without dth isolates "
                     "the direction (dth) part at maximal energy loss; the remaining "
                     "s-dependence is the energy-loss non-linearity"),
        }
    fz4, fold = fit_of("Z4"), fit_of("Z4_oldkernel")
    if fz4 and fold:
        doc["old_kernel_variant"] = {
            "step": "Z4_oldkernel",
            "kernel": relpath(KERNEL_V1),
            "fit_0p02": fold,
            "deviation_vs_O": doc["steps"]["Z4_oldkernel"].get("deviation_vs_O"),
            "rel_vs_Z4_pct": {
                "rel_mu_pct": float(100.0 * (fold["mu"] - fz4["mu"]) / fz4["mu"]),
                "rel_sigma_pct": float(100.0 * (fold["sigma"] - fz4["sigma"]) / fz4["sigma"]),
            },
            "kernel_means": {"v2_mean_one_minus_x": 0.0181485,
                             "v1_mean_one_minus_x": 0.0184251},
        }

    # ---- kernel identity test --------------------------------------------
    if "Z1" in doc["steps"] and "Z2b_s-1_nodth" in doc["steps"]:
        z1 = np.load(os.path.join(args.work, "step_Z1%s.npz" % suffix))
        zt = np.load(os.path.join(args.work, "step_Z2b_s-1_nodth%s.npz" % suffix))
        doc["identity"]["kernel_identity"] = compare_kernel_identity(
            z1["merged"], zt["merged"], z1["h20"], zt["h20"])

    doc["wall_s"] = time.time() - t_start
    write_json(args.out, doc)
    print("[%7.1fs] central ladder + per-step identity done" % doc["wall_s"], flush=True)

    # ---- per-cell fits ----------------------------------------------------
    for name in ["O"] + ladder:
        if name not in doc["steps"] or "fit_0p02" not in doc["steps"][name]:
            continue
        z = np.load(os.path.join(args.work, "step_%s%s.npz" % (name.replace("+", "p"), suffix)))
        h20, s2_20 = z["h20"], z["s2_20"]
        cells = {}
        for c in USABLE_CELLS:
            hc = h20[c]
            if hc.sum() <= 0:
                continue
            try:
                cells[str(int(c))] = fit_summary(fit_20(hc, s2_20[c]))
            except Exception as exc:  # noqa: BLE001
                cells[str(int(c))] = {"error": "%s: %s" % (type(exc).__name__, exc)}
        doc["per_cell_fits"][name] = cells
    doc["wall_s"] = time.time() - t_start
    write_json(args.out, doc)
    print("[%7.1fs] per-cell fits done" % doc["wall_s"], flush=True)

    # ---- bootstrap --------------------------------------------------------
    if not args.central_only:
        doc["status"] = "bootstrap_running"
        write_json(args.out, doc)
        doc["bootstrap"] = run_bootstrap(args, doc, Hb_map, s2_map, t_start)
        doc["wall_s"] = time.time() - t_start
        write_json(args.out, doc)
        print("[%7.1fs] bootstrap done" % doc["wall_s"], flush=True)

    # ---- expectation verdicts and stop conditions ------------------------
    def set_outcome(name, verdict, note):
        if name in doc["steps"] and "fit_0p02" in doc["steps"].get(name, {}):
            doc["steps"][name]["outcome_vs_expectation"] = {
                "verdict": verdict, "note": note, "assessed_at": now()}

    idt = doc["identity"].get("histogram", {})
    if o:
        set_outcome("Z0", "confirmed" if idt.get("pass") else "not_confirmed",
                    "entry sequences identical and bin flips only within 1e-6 GeV of "
                    "a bin edge" if idt.get("pass") else "identity test failed")
        if fit_of("Z1"):
            set_outcome("Z1", "confirmed" if fit_of("Z1")["sigma"] < o["sigma"] else "not_confirmed",
                        "sigma_Z1 = %.4f vs sigma_O = %.4f GeV"
                        % (fit_of("Z1")["sigma"], o["sigma"]))
        if fit_of("Z1") and fit_of("Z2a"):
            set_outcome("Z2a", "confirmed" if fit_of("Z2a")["sigma"] > fit_of("Z1")["sigma"]
                        else "not_confirmed",
                        "sigma_Z2a = %.4f vs sigma_Z1 = %.4f GeV"
                        % (fit_of("Z2a")["sigma"], fit_of("Z1")["sigma"]))
        if fit_of("Z2a") and fit_of("Z2b"):
            d = abs(fit_of("Z2b")["sigma"] - fit_of("Z2a")["sigma"]) / fit_of("Z2a")["sigma"] * 100
            set_outcome("Z2b", "confirmed" if d < 0.5 else "not_confirmed",
                        "|sigma_Z2b - sigma_Z2a| = %.3f%% (expect tiny)" % d)
        if fit_of("Z2b") and fit_of("Z3a"):
            d = abs(fit_of("Z3a")["sigma"] - fit_of("Z2b")["sigma"]) / fit_of("Z2b")["sigma"] * 100
            set_outcome("Z3a", "confirmed" if d < 1.0 else "not_confirmed",
                        "|sigma_Z3a - sigma_Z2b| = %.3f%% (expect small)" % d)
        if fit_of("Z2b") and fit_of("Z3b"):
            d1 = abs(fit_of("Z2b")["sigma"] - o["sigma"])
            d2 = abs(fit_of("Z3b")["sigma"] - o["sigma"])
            set_outcome("Z3b", "confirmed" if d2 < d1 else "not_confirmed",
                        "|sigma - sigma_O|: Z3b %.4f vs Z2b %.4f GeV" % (d2, d1))
        if fit_of("Z3b") and fit_of("Z4"):
            d = abs(fit_of("Z4")["sigma"] - fit_of("Z3b")["sigma"]) / fit_of("Z3b")["sigma"] * 100
            set_outcome("Z4", "confirmed" if d < 1.0 else "not_confirmed",
                        "|sigma_Z4 - sigma_Z3b| = %.3f%% (expect tiny)" % d)
        if fit_of("Z2b_s-1") and fit_of("Z1"):
            set_outcome("Z2b_s-1", "confirmed" if fit_of("Z2b_s-1")["sigma"] < o["sigma"]
                        else "not_confirmed",
                        "s=-1 with dth kept: sigma = %.4f GeV" % fit_of("Z2b_s-1")["sigma"])
    ki = doc["identity"].get("kernel_identity", {})
    set_outcome("Z2b_s-1_nodth", "confirmed" if ki.get("pass") else "not_confirmed",
                "histograms identical" if ki.get("pass") else "histograms differ")
    for base, key in (("Z2b", "scan_Z2b"), ("Z4", "scan_Z4")):
        sc = doc["s_scan"].get(base)
        if sc:
            ok = bool(sc["monotone_mu_decreasing"] and sc["monotone_sigma_increasing"])
            doc["expectations"][key]["verdict"] = "confirmed" if ok else "not_confirmed"
            doc["expectations"][key]["assessed_at"] = now()
            doc["expectations"][key]["note"] = (
                "mu monotone decreasing: %s; sigma monotone increasing: %s"
                % (sc["monotone_mu_decreasing"], sc["monotone_sigma_increasing"]))
    if fz4 and fold:
        d = abs(100.0 * (fold["sigma"] - fz4["sigma"]) / fz4["sigma"])
        doc["expectations"]["Z4_oldkernel"]["verdict"] = (
            "confirmed" if d < 2.0 else "not_confirmed")
        doc["expectations"]["Z4_oldkernel"]["assessed_at"] = now()
        doc["expectations"]["Z4_oldkernel"]["note"] = "|delta sigma| = %.3f%%" % d

    rb = doc["identity"]["rebuild"]
    stops = {
        "Z0_rebuild_identity": {"pass": bool(rb["pass_rel_p"] and rb["pass_mass_diff"]),
                                "rel_p": rb["max_rel_p_diff"],
                                "mass_diff_gev": rb["max_abs_mass_diff_gev"]},
        "Z0_histogram_identity": {"pass": bool(idt.get("pass", False)),
                                  "n_differing_bins": idt.get("n_differing_bins_20cells"),
                                  "n_differing_entries": idt.get("n_differing_entries")},
        "kernel_identity_s_minus_1_no_dth": {"pass": bool(ki.get("pass", False)),
                                             "max_abs_hist_diff": ki.get("max_abs_hist_diff")},
    }
    triggered = [k for k, v in stops.items() if not v["pass"]]
    stops["triggered"] = triggered
    stops["action"] = ("continue (no stop condition triggered)" if not triggered
                       else "STOP per section 3: do not run the remainder of Y4/Y6/Y7; report")
    doc["stop_conditions"] = stops
    if triggered:
        doc["status"] = "stopped_by_rule"
        doc["stop_note"] = ("stop condition(s) failed: %s -- the ladder results above are "
                            "reported but must not be used as nominal (R15)" % ", ".join(triggered))
    else:
        doc["status"] = "done"
    doc["finished_at"] = now()
    doc["wall_s"] = time.time() - t_start
    write_json(args.out, doc)
    print("done: %s (%.1f s) status=%s" % (args.out, doc["wall_s"], doc["status"]), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
