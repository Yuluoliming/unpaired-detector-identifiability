# -*- coding: utf-8 -*-
"""T8a-r3 Y6: FSR / resolution sensitivity of the three peak estimators.

For every resonance (J/psi, psi(2S), Upsilon(1S), Z) the nominal E chain is
built exactly as the pre-registered ladder (Y4.2 S5 for onia, Y4.3 Z4 for Z)
and re-run with four perturbations:

  s-0.1 / s0 / s+0.1 : the FSR kernel energy scale s in (1-x) -> (1-x)(1+s)
                       (dtheta kept), every random draw keyed by the event (R18)
  res105             : B0 r_k residual width sigma68 multiplied by 1.05
                       (parameter copy, repo/artifacts untouched)

Each histogram is fitted with the three pre-registered estimators
  M0 : onia CB + quadratic background (Upsilon: single CB, see notes);
       Z Voigt (gamma = Gamma_Z/2) + exponential background
  M1 : onia window mu0 +- 1.5 sigma0, Z window 86-96 GeV;
       Gaussian (Z: Voigt) + linear background
  M2 : window [mu0 - 0.5 sigma0, mu0 + 3 sigma0], same model as M1
and the report contains S_FSR, S_res, S_FSR/S_res, the Y4 closure deviation
(read from the Y4 outputs) and the data-anchor statistical error ratio to M0.
"""
from __future__ import annotations

import argparse
import ctypes
import ctypes.wintypes as wt
import gc
import hashlib
import json
import os
import sys
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "repo", "src"))
sys.path.insert(0, os.path.join(ROOT, "code"))
sys.stdout.reconfigure(encoding="utf-8")

from otus_fastsim.anchors import cells as cellgrid  # noqa: E402
from otus_fastsim.anchors import fit as anchorfit  # noqa: E402
from otus_fastsim.closure.keyed_rng import event_key  # noqa: E402
from otus_fastsim.closure.keyedchain import (  # noqa: E402
    four_array, four_dict, run_chain, sample_entries_keyed)
from otus_fastsim.closure.ladder import build_world, pseudo_copy, window_weights  # noqa: E402
from otus_fastsim.closure.pseudo import load_b0  # noqa: E402
from otus_fastsim.models.b0_gauss import B0Gauss  # noqa: E402
from otus_fastsim.truth.fsr_kernel import FsrKernel  # noqa: E402
from otus_fastsim.truth.rebuild import (  # noqa: E402
    MASSES, kin_from_muons, muons_from_kinematics, rebuild_at_mass_4vec)

import torch  # noqa: E402

torch.set_num_threads(1)

import t8a_r3_ladder_onia as LON  # noqa: E402
import t8a_r3_ladder_z as LZ  # noqa: E402

P = ROOT
VER = os.path.join(P, "verify")
OUT = os.path.join(VER, "T8a-r3", "Y6_estimators.json")
WORK = os.path.join(P, "work", "y6y7")
KERN_V1 = os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v1.npz")
KERN_V2 = os.path.join(P, "work", "priors", "fsr_v2", "fsr_kernel_v2.npz")
MASS_V2 = os.path.join(P, "work", "priors", "fsr_v2", "z_mass_table_v2.npz")
CZ_PATH = os.path.join(P, "work", "closure", "cz_pseudo_val.npz")
B0_PARAMS = os.path.join(P, "repo", "artifacts", "b0_gauss_params_v2.json")
DATA_HIST = os.path.join(P, "work", "anchors", "data_hist_v2.npz")
V2_ALPHA = os.path.join(P, "verify", "T8a-r", "V2_alpha_n.json")
U4 = os.path.join(P, "verify", "T8a", "U4_anchor_fits.json")
U4_SHAPE = os.path.join(P, "verify", "T8a", "U4_shape_ups1s.json")
V3_Z = os.path.join(P, "verify", "T8a-r", "V3_z_errors.json")
Y4L = os.path.join(VER, "T8a-r3", "Y4_ladder.json")
Y4Z = os.path.join(VER, "T8a-r3", "Y4_ladder_z.json")

ALPHA_UPS = (1.3818328211835402, 29.853843142828072)
Z_USABLE = [4, 8, 9, 13, 14, 19]
Z_GAMMA = 0.5 * anchorfit.NATURAL_WIDTH["z"]
S_VALUES = (-0.1, 0.0, +0.1)
RES_SCALE = 1.05


# --------------------------------------------------------------------------- #
# utilities
# --------------------------------------------------------------------------- #
def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def rel(path):
    return os.path.relpath(path, P).replace("\\", "/").replace("/", "\\")


def free_commit_gb():
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", wt.DWORD), ("dwMemoryLoad", wt.DWORD),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
    m = MEMORYSTATUSEX()
    m.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
    return float(m.ullAvailPageFile) / 1e9


def wait_for_memory(min_free_gb=6.0, max_wait_s=1800.0):
    t0 = time.time()
    while True:
        gb = free_commit_gb()
        if gb >= min_free_gb:
            return gb
        if time.time() - t0 > max_wait_s:
            print("[mem] continuing with %.1f GB free after %.0fs"
                  % (gb, time.time() - t0), flush=True)
            return gb
        print("[mem] free commit %.1f GB < %.1f GB, waiting 30 s"
              % (gb, min_free_gb), flush=True)
        time.sleep(30.0)


def peak_mem_mb():
    try:
        import psutil
        return float(psutil.Process().memory_info().peak_wset) / 1e6
    except Exception:  # noqa: BLE001 - psutil may be absent
        pass
    class PMC(ctypes.Structure):
        _fields_ = [("cb", wt.DWORD), ("PageFaultCount", wt.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t)]
    pmc = PMC()
    pmc.cb = ctypes.sizeof(PMC)
    ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(pmc), pmc.cb)
    return float(pmc.PeakWorkingSetSize) / 1e6


def chain_with_retry(factory, tries=8, min_free_gb=6.0):
    """Run a chain factory, retrying on MemoryError after the machine frees commit."""
    last = None
    for attempt in range(tries):
        wait_for_memory(min_free_gb, max_wait_s=1800)
        gc.collect()
        try:
            return factory()
        except MemoryError as exc:  # transient host commit exhaustion
            last = exc
            print("[mem] MemoryError attempt %d/%d: %r -- sleeping 60 s"
                  % (attempt + 1, tries, exc), flush=True)
            gc.collect()
            time.sleep(60.0)
    raise last


class LightAcc:
    """Accumulator that stores only (20, nbins) count / sum(w^2) arrays."""

    def __init__(self, edges):
        self.edges = np.asarray(edges, dtype=np.float64)
        self.lo = float(self.edges[0])
        self.hi = float(self.edges[-1])
        self.bw = float(self.edges[1] - self.edges[0])
        self.nb = int(self.edges.size - 1)
        self.flat = np.zeros(cellgrid.N_CELLS * self.nb, dtype=np.float64)
        self.flat2 = np.zeros(cellgrid.N_CELLS * self.nb, dtype=np.float64)
        self.n_entries = 0

    def add(self, m, cell, weight, event_index):
        m = np.asarray(m, dtype=np.float64)
        cell = np.asarray(cell, dtype=np.int64)
        w = np.asarray(weight, dtype=np.float64)
        ok = (cell >= 0) & (m >= self.lo) & (m < self.hi)
        n = int(np.count_nonzero(ok))
        if n == 0:
            return 0
        b = ((m[ok] - self.lo) / self.bw).astype(np.int64)
        np.clip(b, 0, self.nb - 1, out=b)
        idx = cell[ok] * self.nb + b
        ww = w[ok]
        self.flat += np.bincount(idx, weights=ww, minlength=self.flat.size)
        self.flat2 += np.bincount(idx, weights=ww * ww, minlength=self.flat2.size)
        self.n_entries += n
        return n

    def hist2d(self):
        return self.flat.reshape(cellgrid.N_CELLS, self.nb), \
            self.flat2.reshape(cellgrid.N_CELLS, self.nb)


def scaled_b0_params(scale=RES_SCALE):
    with open(B0_PARAMS, "r", encoding="utf-8") as fh:
        params = json.load(fh)
    for entry in params["cells"]:
        entry["params"]["r_k"]["sigma68"] = float(entry["params"]["r_k"]["sigma68"]) * scale
    for entry in params["outside"]:
        entry["params"]["r_k"]["sigma68"] = float(entry["params"]["r_k"]["sigma68"]) * scale
    return params


def make_model(params):
    return B0Gauss.from_params(params).eval()


# --------------------------------------------------------------------------- #
# fits
# --------------------------------------------------------------------------- #
def _fit_result_dict(res, tag):
    errs = np.asarray(res.errors, dtype=np.float64)
    return {
        "model": tag,
        "params": [float(v) for v in res.params],
        "errors": [None if not np.isfinite(v) else float(v) for v in errs],
        "names": list(res.names),
        "mu": float(res.params[1]),
        "sigma": float(res.params[2]),
        "mu_err": None if not np.isfinite(errs[1]) else float(errs[1]),
        "sigma_err": None if not np.isfinite(errs[2]) else float(errs[2]),
        "chi2": float(res.chi2),
        "ndf": int(res.ndf),
        "chi2_ndf": float(res.chi2_ndf),
        "converged": bool(res.converged),
        "at_bound": {str(k): bool(v) for k, v in res.at_bound.items()},
    }


def fit_gauss_lin(x, counts, sumw2, window, *, voigt=False, sigma0=0.02,
                  maxiter=20000):
    """Gaussian (or fixed-gamma Voigt) + linear background fit."""
    lo, hi = float(window[0]), float(window[1])
    use = (x >= lo) & (x <= hi)
    xs = np.asarray(x, dtype=np.float64)[use]
    ys = np.asarray(counts, dtype=np.float64)[use]
    vs = None if sumw2 is None else np.asarray(sumw2, dtype=np.float64)[use]
    x0 = float(np.mean(xs))
    if voigt:
        shape_fn = anchorfit.VoigtFixedWidth(Z_GAMMA)
    else:
        def shape_fn(xx, mu, sig):
            return np.exp(-0.5 * ((xx - mu) / sig) ** 2)

    def shape(xx, mu, sig):
        return shape_fn(xx, mu, sig)

    A0, mu0, base = anchorfit._initial_peak(xs, ys)
    p0 = [A0, mu0, float(sigma0), max(base, 0.0), 0.0]
    bounds = [(0.0, np.inf), (lo, hi), (anchorfit._SIGMA_MIN if hasattr(anchorfit, "_SIGMA_MIN") else 5e-4, 5.0),
              (0.0, np.inf), (-np.inf, np.inf)]

    def model(p):
        return p[0] * shape(xs, p[1], p[2]) + p[3] + p[4] * (xs - x0)

    if vs is None:
        def objective(p):
            return anchorfit.poisson_deviance(ys, np.maximum(model(p), 1e-12))
        res = anchorfit._minimise(objective, p0, bounds, maxiter)
        p = np.asarray(res.x, dtype=np.float64)
        mu_model = np.maximum(model(p), 1e-12)
        chi2 = float(np.sum((ys - mu_model) ** 2 / mu_model))
        ndf = int(ys.size - p.size)
    else:
        objective, _scale, _kind = anchorfit._weighted_objective(ys, vs, model, "pearson")
        res = anchorfit._minimise(objective, p0, bounds, maxiter)
        p = np.asarray(res.x, dtype=np.float64)
        chi2 = float(objective(p))
        ndf = int(np.count_nonzero(vs > 0) - p.size)
    return anchorfit.FitResult(
        kind="gauss_lin" if not voigt else "voigt_lin",
        names=("A", "mu", "sigma", "b0", "b1"), params=p,
        errors=anchorfit._hessian_errors(objective, p), nll=chi2, chi2=chi2,
        ndf=ndf, converged=bool(res.success),
        at_bound=anchorfit._bound_flags(p, bounds), objective=float(res.fun),
        yields={}, extra={"window": [lo, hi]})


def fit_m0_sim(region, counts, sumw2, alpha, nn, sigma0s=None):
    if region == "ups":
        i0, i1 = LON.ups_slice_indices()
        c = np.asarray(counts, dtype=np.float64)[i0:i1]
        v = np.asarray(sumw2, dtype=np.float64)[i0:i1]
        return anchorfit.multi_start(
            anchorfit.fit_weighted_sim, c, v, "ups1s", alpha=ALPHA_UPS[0],
            n=ALPHA_UPS[1], background="quadratic",
            sigma0s=tuple(sigma0s) if sigma0s else (0.02, 0.05, 0.10, 0.20))
    if region == "z":
        return anchorfit.multi_start(
            anchorfit.fit_weighted_sim, counts, sumw2, "z", alpha=1.0, n=1.0,
            background="exponential",
            sigma0s=tuple(sigma0s) if sigma0s else (0.5, 1.0, 1.5, 2.0, 3.0))
    return anchorfit.multi_start(
        anchorfit.fit_weighted_sim, counts, sumw2, region, alpha=alpha, n=nn,
        background="quadratic",
        sigma0s=tuple(sigma0s) if sigma0s else (0.02, 0.05, 0.10, 0.20))


def fit_m0_data(region, counts, alpha, nn):
    if region == "ups":
        i0, i1 = LON.ups_slice_indices()
        c = np.asarray(counts, dtype=np.float64)[i0:i1]
        return anchorfit.multi_start(
            anchorfit.fit_poisson_data, c, "ups1s", alpha=ALPHA_UPS[0],
            n=ALPHA_UPS[1], background="quadratic",
            sigma0s=(0.02, 0.05, 0.10, 0.20))
    if region == "z":
        return anchorfit.multi_start(
            anchorfit.fit_poisson_data, counts, "z", background="exponential",
            sigma0s=(0.5, 1.0, 1.5, 2.0, 3.0))
    return anchorfit.multi_start(
        anchorfit.fit_poisson_data, counts, region, alpha=alpha, n=nn,
        background="quadratic", sigma0s=(0.02, 0.05, 0.10, 0.20))


def m12_arrays(region, counts, sumw2):
    """Slice the Upsilon histogram to the 9.10-9.86 fit window (760 bins)."""
    if region == "ups":
        i0, i1 = LON.ups_slice_indices()
        c = np.asarray(counts, dtype=np.float64)[i0:i1]
        v = None if sumw2 is None else np.asarray(sumw2, dtype=np.float64)[i0:i1]
        return c, v
    return counts, sumw2


def m12_fit(region, counts, sumw2, mu0, sigma0, which, sim=True):
    """M1 / M2 fit on the merged or per-cell histogram."""
    win = region_window(region)
    if region == "z" and which == "M1":
        lo, hi = 86.0, 96.0
    elif which == "M1":
        lo, hi = mu0 - 1.5 * sigma0, mu0 + 1.5 * sigma0
    else:
        lo, hi = mu0 - 0.5 * sigma0, mu0 + 3.0 * sigma0
    lo = max(lo, win[0])
    hi = min(hi, win[1])
    x = region_centres(region)
    return fit_gauss_lin(x, counts, None if not sim else sumw2, (lo, hi),
                         voigt=(region == "z"), sigma0=float(sigma0))


def region_window(region):
    return anchorfit.WINDOWS["ups1s" if region == "ups" else region][:2]


def region_centres(region):
    lo, hi, bw = anchorfit.WINDOWS["ups1s" if region == "ups" else region]
    n = int(round((hi - lo) / bw))
    return lo + bw * (np.arange(n) + 0.5)


# --------------------------------------------------------------------------- #
# chain drivers
# --------------------------------------------------------------------------- #
def run_onia_variants(region, args, model_nominal, model_res):
    cfg = LON.REGIONS[region]
    n_os = 200 if args.n_os is None else int(args.n_os)
    sigma_by_label, alpha, nn = LON.load_sigmas(region)
    labels_all = sorted(set(sigma_by_label))
    sigma_by_cell = {LON._label_cell(lab): float(v)
                     for lab, v in sigma_by_label.items()}
    tr, per_cell = LON.load_truth(region, labels_all, args.cap)
    n_pairs = int(tr["ids"].size)
    print("[%s] truth pairs %d, cells %d" % (region, n_pairs, len(labels_all)),
          flush=True)

    kern = FsrKernel.load(KERN_V1, state=cfg["kern"], variant="nominal")
    fb = FsrKernel.load(KERN_V1, state=cfg["kern"], variant="single")
    world = build_world(tr["pt1"], tr["eta1"], tr["phi1"], tr["q1"],
                        tr["pt2"], tr["eta2"], tr["phi2"], tr["q2"],
                        np.ones(n_pairs, dtype=np.float64), tr["keys"],
                        cfg["kern"], kernel=kern, fallback=fb)
    pseudo = pseudo_copy(world["mu1"], world["mu2"], world["q1"], world["q2"],
                         world["keys"], model_nominal)
    grid = cellgrid.assign(pseudo["pt1"], pseudo["eta1"], pseudo["pt2"],
                           pseudo["eta2"], apply_muon_selection=False)
    cell_data = np.where(grid["valid"], grid["cell"], -1)
    sigma = LON.sigma_per_pair(cell_data, sigma_by_cell)
    wsb, _wres = window_weights(pseudo["mass"], cfg["kern"], sigma,
                               variant="nominal", mass=cfg["mass"])
    accepted = np.asarray(pseudo["accepted"], dtype=np.float64)
    w5 = accepted * wsb
    edges = LON.window_edges(cfg["fit_region"])
    common = dict(q1=world["q1"], q2=world["q2"], keys=world["keys"],
                  region=cfg["fit_region"], n_os=n_os, accept=False,
                  chunk=args.chunk)
    variants = {}
    specs = [("s-0.1", dict(kind="s", s=-0.1, model=model_nominal)),
             ("s0", dict(kind="s", s=0.0, model=model_nominal)),
             ("s+0.1", dict(kind="s", s=+0.1, model=model_nominal)),
             ("res105", dict(kind="res", s=0.0, model=model_res))]
    for name, spec in specs:
        def sample(opt, skey, rep, s=spec["s"], kern=kern, fb=fb):
            return sample_entries_keyed(kern, opt, skey, rep, purpose="kernel",
                                        s=float(s), fallback=fb)
        kernel_ops = {"mode": "redraw", "entries": None, "sample": sample,
                      "apply": kern.apply_entries}

        def factory(kernel_ops=kernel_ops, model=spec["model"]):
            acc = LightAcc(edges)
            return run_chain(
                pt1=pseudo["pt1"], eta1=pseudo["eta1"], phi1=pseudo["phi1"],
                pt2=pseudo["pt2"], eta2=pseudo["eta2"], phi2=pseudo["phi2"],
                weight=w5, mass=cfg["mass"], kernel=kernel_ops,
                model=model, acc=acc, **common)

        t0 = time.time()
        acc, diag = chain_with_retry(factory)
        h, h2 = acc.hist2d()
        variants[name] = {
            "wall_s": float(time.time() - t0),
            "n_entries": int(diag.get("n_entries", 0)),
            "n_fallback_bin": int(diag.get("n_fallback_bin", 0)),
            "hist": h, "sumw2": h2,
        }
        print("[%s] variant %-6s %.1f s entries=%d fallback=%d"
              % (region, name, variants[name]["wall_s"],
                 variants[name]["n_entries"], variants[name]["n_fallback_bin"]),
              flush=True)
    cell_ids = [cellgrid.cell_index(int(lab.split("_")[0][1:]),
                                    int(lab.split("_")[1][1:]))
                for lab in labels_all]
    return dict(variants=variants, labels=labels_all, cell_ids=cell_ids,
                alpha=alpha, nn=nn, n_pairs=n_pairs, per_cell=per_cell,
                fit_region=cfg["fit_region"], edges=edges)


def run_z_variants(args, model_nominal, model_res):
    n_os = 50 if args.n_os is None else int(args.n_os)
    world = LZ.build_world(limit=0)
    idx_world = world["world"]
    ev_ids = world["event_id"][idx_world]
    keys = event_key(ev_ids)
    gen = {k: world["gen"][k][idx_world] for k in LZ.GEN_FIELDS}
    q1 = np.asarray(gen["q1"], dtype=np.int8)
    q2 = np.asarray(gen["q2"], dtype=np.int8)
    mtab = LZ.sample_masses(keys, MASS_V2)
    g4_1 = muons_from_kinematics(gen["pt1"], gen["eta1"], gen["phi1"])
    g4_2 = muons_from_kinematics(gen["pt2"], gen["eta2"], gen["phi2"])
    onia_pt = np.hypot(gen["pt1"] * np.cos(gen["phi1"]) + gen["pt2"] * np.cos(gen["phi2"]),
                       gen["pt1"] * np.sin(gen["phi1"]) + gen["pt2"] * np.sin(gen["phi2"]))
    kern_v2 = FsrKernel.load(KERN_V2, state="z", variant="nominal")
    r1, r2 = rebuild_at_mass_4vec(gen["pt1"], gen["eta1"], gen["phi1"],
                                  gen["pt2"], gen["eta2"], gen["phi2"], mtab)
    ent0, nfb0 = sample_entries_keyed(kern_v2, onia_pt, keys, 0,
                                      purpose="kernel", s=0.0, dtheta=True)
    b1, b2 = kern_v2.apply_entries(four_array(r1), four_array(r2), ent0)
    R = pseudo_copy(four_dict(b1), four_dict(b2), q1, q2, keys, model_nominal, rep=0)
    accR = np.flatnonzero(R["accepted"])
    rwin = np.flatnonzero(R["accepted"] & (R["mass"] >= 81.0) & (R["mass"] < 101.0))
    rkin = {k: R[k] for k in ("pt1", "eta1", "phi1", "pt2", "eta2", "phi2")}
    print("[z] world pairs %d, accepted %d, rwin %d"
          % (idx_world.size, accR.size, rwin.size), flush=True)
    edges = LON.window_edges("z")
    variants = {}
    specs = [("s-0.1", -0.1, model_nominal), ("s0", 0.0, model_nominal),
             ("s+0.1", +0.1, model_nominal), ("res105", 0.0, model_res)]
    for name, s, model in specs:
        def factory(s=s, model=model):
            acc = LightAcc(edges)
            return run_chain(
                pt1=rkin["pt1"][rwin], eta1=rkin["eta1"][rwin],
                phi1=rkin["phi1"][rwin], pt2=rkin["pt2"][rwin],
                eta2=rkin["eta2"][rwin], phi2=rkin["phi2"][rwin],
                q1=q1[rwin], q2=q2[rwin],
                weight=np.ones(rwin.size, dtype=np.float64),
                keys=keys[rwin], region="z", n_os=n_os, model=model,
                mass=mtab[rwin], kernel=LZ.kernel_ops(kern_v2, s, True),
                accept=True, acc=acc, chunk=args.chunk)

        t0 = time.time()
        acc, diag = chain_with_retry(factory)
        h, h2 = acc.hist2d()
        variants[name] = {
            "wall_s": float(time.time() - t0),
            "n_entries": int(diag.get("n_entries", 0)),
            "n_fallback_bin": int(diag.get("n_fallback_bin", 0)),
            "hist": h, "sumw2": h2,
        }
        print("[z] variant %-6s %.1f s entries=%d"
              % (name, variants[name]["wall_s"], variants[name]["n_entries"]),
              flush=True)
    labels = ["e0_p4", "e1_p3", "e1_p4", "e2_p3", "e2_p4", "e3_p4"]
    cell_ids = [cellgrid.cell_index(int(lab.split("_")[0][1:]),
                                    int(lab.split("_")[1][1:]))
                for lab in labels]
    return dict(variants=variants, labels=labels, cell_ids=cell_ids,
                alpha=1.0, nn=1.0, n_pairs=int(rwin.size), per_cell={},
                fit_region="z", edges=edges, n_accepted_r=accR.size)


# --------------------------------------------------------------------------- #
# estimator evaluation
# --------------------------------------------------------------------------- #
def eval_region(region, data, data_hists, do_data=True):
    labels = data["labels"]
    cell_ids = data["cell_ids"]
    x = region_centres(region)
    variants = data["variants"]
    alpha, nn = data["alpha"], data["nn"]
    out = {"labels": labels,
           "cell_ids": [int(c) for c in cell_ids],
           "n_pairs": (None if data.get("n_pairs") is None
                       else int(data["n_pairs"])),
           "fit_window": list(region_window(region)),
           "bin_width": float(x[1] - x[0]) if x.size > 1 else None}

    def merged(name):
        h = variants[name]["hist"][cell_ids].sum(axis=0)
        v = variants[name]["sumw2"][cell_ids].sum(axis=0)
        return h, v

    fits = {}
    for name in variants:
        h, v = merged(name)
        m0 = _fit_result_dict(fit_m0_sim(region, h, v, alpha, nn), "M0")
        hh, vv = m12_arrays(region, h, v)
        m1 = _fit_result_dict(m12_fit(region, hh, vv, m0["mu"], m0["sigma"], "M1"), "M1")
        m2 = _fit_result_dict(m12_fit(region, hh, vv, m0["mu"], m0["sigma"], "M2"), "M2")
        fits[name] = {"M0": m0, "M1": m1, "M2": m2}
        print("[%s] %-6s M0 mu=%.6f sig=%.6f chi2/ndf=%.2f | M1 sig=%.6f | M2 sig=%.6f"
              % (region, name, m0["mu"], m0["sigma"], m0["chi2_ndf"],
                 m1["sigma"], m2["sigma"]), flush=True)
    out["merged_fits"] = fits

    # per-cell fits (auxiliary)
    per_cell = {}
    for lab, cid in zip(labels, cell_ids):
        rec = {}
        for name in variants:
            h = variants[name]["hist"][cid]
            v = variants[name]["sumw2"][cid]
            m0 = _fit_result_dict(fit_m0_sim(region, h, v, alpha, nn), "M0")
            hh, vv = m12_arrays(region, h, v)
            m1 = _fit_result_dict(m12_fit(region, hh, vv, m0["mu"], m0["sigma"], "M1"), "M1")
            m2 = _fit_result_dict(m12_fit(region, hh, vv, m0["mu"], m0["sigma"], "M2"), "M2")
            rec[name] = {"M0": m0, "M1": m1, "M2": m2}
        per_cell[lab] = rec
    out["per_cell_fits"] = per_cell

    # S_FSR / S_res from merged fits
    def sigma(name, est):
        return fits[name][est]["sigma"]

    def serr(name, est):
        e = fits[name][est]["sigma_err"]
        return float("nan") if e is None else float(e)

    sens = {}
    for est in ("M0", "M1", "M2"):
        s_lo, s_0, s_hi = sigma("s-0.1", est), sigma("s0", est), sigma("s+0.1", est)
        s_res = sigma("res105", est)
        d_fsr = (s_hi - s_lo) / 0.2 / s_0
        e_fsr = np.sqrt(serr("s+0.1", est) ** 2 + serr("s-0.1", est) ** 2) / (0.2 * s_0)
        e_fsr = float(np.hypot(e_fsr, d_fsr * serr("s0", est) / s_0))
        d_res = (s_res - s_0) / s_0 / 0.05
        e_res = float(np.hypot(serr("res105", est) / (0.05 * s_0),
                               d_res * serr("s0", est) / s_0))
        sens[est] = {
            "sigma_s-0.1": float(s_lo), "sigma_s0": float(s_0),
            "sigma_s+0.1": float(s_hi), "sigma_res105": float(s_res),
            "S_FSR": float(d_fsr), "S_FSR_err": e_fsr,
            "S_res": float(d_res), "S_res_err": e_res,
            "ratio": float(d_fsr / d_res) if d_res not in (0.0,) else None,
        }
    out["sensitivity"] = sens

    # per-cell sensitivity (auxiliary)
    cell_sens = {}
    for lab in labels:
        rec = per_cell[lab]
        row = {}
        for est in ("M0", "M1", "M2"):
            slo = rec["s-0.1"][est]["sigma"]
            s0 = rec["s0"][est]["sigma"]
            shi = rec["s+0.1"][est]["sigma"]
            sr = rec["res105"][est]["sigma"]
            d_fsr = (shi - slo) / 0.2 / s0
            d_res = (sr - s0) / s0 / 0.05
            row[est] = {"S_FSR": float(d_fsr), "S_res": float(d_res),
                        "ratio": float(d_fsr / d_res) if d_res != 0 else None}
        cell_sens[lab] = row
    out["per_cell_sensitivity"] = cell_sens

    # data-side statistical errors (V3-style scaling)
    if do_data:
        out["data_stat"] = data_stat_errors(region, labels, cell_ids, data_hists)
        base = out["data_stat"]["merged"]["M0"]["sigma_err_scaled"]
        for est in ("M1", "M2"):
            e = out["data_stat"]["merged"][est]["sigma_err_scaled"]
            out["data_stat"]["merged"][est]["ratio_to_M0"] = (
                float(e / base) if base else None)
    return out


def data_stat_errors(region, labels, cell_ids, data_hists):
    x = region_centres(region)
    hists = data_hists[region]
    per_cell = {}
    errs = {"M0": [], "M1": [], "M2": []}
    for lab, cid in zip(labels, cell_ids):
        counts = np.asarray(hists[cid], dtype=np.float64)
        rec = {}
        m0 = _fit_result_dict(fit_m0_data(region, counts, 1.0, 1.0), "M0")
        hh, _vv = m12_arrays(region, counts, None)
        m1 = _fit_result_dict(m12_fit(region, hh, None, m0["mu"], m0["sigma"],
                                      "M1", sim=False), "M1")
        m2 = _fit_result_dict(m12_fit(region, hh, None, m0["mu"], m0["sigma"],
                                      "M2", sim=False), "M2")
        for est, res in (("M0", m0), ("M1", m1), ("M2", m2)):
            err = res["sigma_err"]
            scale = max(1.0, np.sqrt(res["chi2_ndf"])) if np.isfinite(res["chi2_ndf"]) else 1.0
            scaled = None if err is None else float(err * scale)
            rec[est] = {"mu": res["mu"], "sigma": res["sigma"],
                        "sigma_err": err, "chi2_ndf": res["chi2_ndf"],
                        "sigma_err_scaled": scaled,
                        "scale": float(scale)}
            if scaled is not None and np.isfinite(scaled) and scaled > 0:
                errs[est].append(scaled)
        per_cell[lab] = rec
    merged = {}
    for est in ("M0", "M1", "M2"):
        e = errs[est]
        merged[est] = {
            "n_cells": len(e),
            "sigma_err_scaled": (float(1.0 / np.sqrt(np.sum(1.0 / np.square(e))))
                                 if e else None),
        }
    return {"per_cell": per_cell, "merged": merged,
            "rule": "sigma_err * max(1, sqrt(chi2/ndf)), inverse-variance merged"}


# --------------------------------------------------------------------------- #
# Y4 closure deviation
# --------------------------------------------------------------------------- #
def read_y4_closure():
    out = {"onia": {}, "z": None, "source": [rel(Y4L), rel(Y4Z)],
           "rule": "nominal E closure deviation = d(sigma)/sigma of S5 (onia) / "
                   "Z4 (Z) against O in the Y4 ladders"}
    try:
        with open(Y4L, "r", encoding="utf-8") as fh:
            doc = json.load(fh)
        onia = doc.get("onia") or {}
        for region, entry in onia.items():
            if isinstance(entry, dict):
                s5 = entry.get("S5") or entry.get("steps", {}).get("S5")
                if s5 and s5.get("rel_sigma_pct") is not None:
                    out["onia"][region] = {
                        "rel_mu_pct": s5.get("rel_mu_pct"),
                        "rel_sigma_pct": s5.get("rel_sigma_pct"),
                        "chi2_ndf": s5.get("chi2_ndf"),
                    }
        rows = (doc.get("z") or {}).get("table", {}).get("rows") or []
        by = {r.get("step"): r for r in rows if isinstance(r, dict)}
        o, z4 = by.get("O"), by.get("Z4")
        if o and z4 and z4.get("rel_sigma_pct") is not None:
            out["z"] = {"rel_mu_pct": z4.get("rel_mu_pct"),
                        "rel_sigma_pct": z4.get("rel_sigma_pct"),
                        "chi2_ndf": z4.get("chi2_ndf")}
    except Exception as exc:  # noqa: BLE001 - Y4 may still be running
        out["error"] = repr(exc)
    try:
        with open(Y4Z, "r", encoding="utf-8") as fh:
            zd = json.load(fh)
        steps = zd.get("steps") or {}
        o = steps.get("O", {}).get("fit_0p02") or {}
        z4 = steps.get("Z4", {}).get("fit_0p02") or {}
        if out["z"] is None and o.get("sigma") and z4.get("sigma"):
            out["z"] = {"rel_mu_pct": 100.0 * (z4["mu"] - o["mu"]) / o["mu"],
                        "rel_sigma_pct": 100.0 * (z4["sigma"] - o["sigma"]) / o["sigma"],
                        "chi2_ndf": z4.get("chi2_ndf"),
                        "from": "Y4_ladder_z.json steps"}
    except Exception as exc:  # noqa: BLE001
        out["z_error"] = repr(exc)
    return out


# --------------------------------------------------------------------------- #
# input hashes
# --------------------------------------------------------------------------- #
def collect_inputs(regions):
    paths = [KERN_V1, KERN_V2, MASS_V2, CZ_PATH, B0_PARAMS, DATA_HIST,
             V2_ALPHA, U4, U4_SHAPE, V3_Z, Y4L, Y4Z]
    for region in regions:
        if region == "z":
            root = os.path.join(P, "work", "truth", "embed_v1", "z")
            labels = sorted(os.path.basename(f).split("__")[0]
                            for f in os.listdir(root) if f.endswith("__nominal.npz"))
        else:
            root = os.path.join(P, "work", "truth", "embed_v1",
                                "ups1s" if region == "ups" else region)
            labels = sorted(os.path.basename(f).split("__")[0]
                            for f in os.listdir(root) if f.endswith("__nominal.npz"))
        if region != "z":
            labels = sorted(set(LON.load_sigmas(region)[0]) & set(labels))
        if region == "z":
            labels = ["e0_p4", "e1_p3", "e1_p4", "e2_p3", "e2_p4", "e3_p4"]
        for lab in labels:
            paths.append(os.path.join(root, lab + "__nominal.npz"))
    cache_path = os.path.join(WORK, "input_sha256.json")
    cache = {}
    if os.path.exists(cache_path):
        try:
            with open(cache_path, "r", encoding="utf-8") as fh:
                cache = json.load(fh)
        except Exception:  # noqa: BLE001
            cache = {}
    out = {}
    for path in paths:
        key = rel(path)
        if key in cache:
            out[key] = cache[key]
            continue
        t0 = time.time()
        out[key] = sha256(path)
        print("[sha] %s %.1fs" % (key, time.time() - t0), flush=True)
        cache[key] = out[key]
    os.makedirs(WORK, exist_ok=True)
    with open(cache_path, "w", encoding="utf-8") as fh:
        json.dump(cache, fh, indent=1, sort_keys=True)
    return out


# --------------------------------------------------------------------------- #
# main
# --------------------------------------------------------------------------- #
def load_hists(region, path):
    """Rebuild the eval input from a saved y6_hists_<region>.npz."""
    with np.load(path) as z:
        labels = [str(x) for x in z["labels"]]
        cells = [int(c) for c in z["cells"]]
        edges = np.asarray(z["edges"], dtype=np.float64)
        names = sorted({k.split("__")[0] for k in z.files if k.endswith("__hist")})
        variants = {n: {"wall_s": float("nan"), "n_entries": -1,
                        "n_fallback_bin": -1,
                        "hist": np.asarray(z[n + "__hist"], dtype=np.float64),
                        "sumw2": np.asarray(z[n + "__sumw2"], dtype=np.float64)}
                    for n in names}
        n_pairs = int(z["n_pairs"]) if "n_pairs" in z.files else None
    if region == "z":
        alpha, nn = 1.0, 1.0
    else:
        _sig, alpha, nn = LON.load_sigmas(region)
    return dict(variants=variants, labels=labels, cell_ids=cells, edges=edges,
                n_pairs=n_pairs, per_cell={}, alpha=alpha, nn=nn,
                fit_region="z" if region == "z" else LON.REGIONS[region]["fit_region"],
                resumed_from=rel(path))


def main(argv=None):
    ap = argparse.ArgumentParser(description="T8a-r3 Y6 estimators")
    ap.add_argument("--regions", default="jpsi,psi2s,ups,z")
    ap.add_argument("--cap", type=int, default=3000)
    ap.add_argument("--resume", action="store_true",
                    help="reuse work/y6y7/y6_hists_<region>.npz when present")
    ap.add_argument("--n-os", type=int, default=None,
                    help="override n_os for every resonance (default: onia 200, z 50)")
    ap.add_argument("--chunk", type=int, default=20000)
    ap.add_argument("--out", default=OUT)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--skip-sha", action="store_true")
    args = ap.parse_args(argv)
    os.makedirs(WORK, exist_ok=True)
    t_start = time.time()
    regions = [r for r in args.regions.split(",") if r]

    with open(B0_PARAMS, "r", encoding="utf-8") as fh:
        params_nom = json.load(fh)
    model_nom = make_model(params_nom)
    model_res = make_model(scaled_b0_params())

    with np.load(DATA_HIST) as z:
        data_hists = {"jpsi": z["hist_jpsi"], "psi2s": z["hist_psi2s"],
                      "ups": z["hist_ups"], "z": z["hist_z"]}

    payload = {
        "task": "T8a-r3 Y6: FSR / resolution sensitivity of the estimators",
        "driver": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t8a_r3_y6.py",
        "status": "running",
        "started_at_local": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "settings": {
            "s_values": list(S_VALUES), "res_scale": RES_SCALE,
            "n_os_onia": 200 if args.n_os is None else int(args.n_os),
            "n_os_z": 50 if args.n_os is None else int(args.n_os),
            "cap_per_cell_onia": int(args.cap),
            "z_usable_cells": Z_USABLE,
            "z_mass_table": rel(MASS_V2),
            "estimators": {
                "M0": "onia: CB(alpha,n)+quadratic, window WINDOWS[region]; "
                      "Upsilon: single CB on 9.10-9.86 (joint model not "
                      "identifiable on a pure 1S simulation, see notes); "
                      "Z: Voigt(gamma=Gamma_Z/2)+exponential, 70-110 GeV",
                "M1": "onia: mu0+-1.5 sigma0; Z: 86-96 GeV; model Gaussian "
                      "(Z: Voigt)+linear background",
                "M2": "[mu0-0.5 sigma0, mu0+3 sigma0]; model as M1",
            },
            "s_fsr_definition": "(sigma(s=+0.1)-sigma(s=-0.1))/0.2/sigma(s=0)",
            "s_res_definition": "(sigma(res105)-sigma(s=0))/sigma(s=0)/0.05",
            "flag_rule": "S_FSR/S_res < 0.5 * M0 value AND data stat error <= "
                         "2 * M0 data stat error -> 'worth considering as nominal'",
        },
        "resonances": {},
    }
    if not args.skip_sha:
        payload["inputs_sha256"] = collect_inputs(regions)
    else:
        payload["inputs_sha256"] = {}

    if "jpsi" in regions or "psi2s" in regions or "ups" in regions:
        for region in ("jpsi", "psi2s", "ups"):
            if region not in regions:
                continue
            t0 = time.time()
            hpath = os.path.join(WORK, "y6_hists_%s.npz" % region)
            fresh = not (args.resume and os.path.exists(hpath))
            if fresh:
                data = run_onia_variants(region, args, model_nom, model_res)
            else:
                data = load_hists(region, hpath)
                print("[%s] resumed from %s" % (region, hpath), flush=True)
            res = eval_region(region, data, data_hists)
            res["wall_s"] = float(time.time() - t0)
            res["resumed_from"] = None if fresh else data.get("resumed_from")
            res["y4_closure"] = read_y4_closure()["onia"].get(region,
                                                               {"status": "pending_y4"})
            payload["resonances"][region] = res
            if fresh:
                np.savez(hpath,
                         labels=np.array(data["labels"]),
                         cells=np.array(data["cell_ids"], dtype=np.int64),
                         edges=data["edges"],
                         n_pairs=np.int64(data["n_pairs"]),
                         **{k + "__hist": v["hist"] for k, v in data["variants"].items()},
                         **{k + "__sumw2": v["sumw2"] for k, v in data["variants"].items()})
            del data
            gc.collect()
            print("[%s] done in %.1f s" % (region, time.time() - t0), flush=True)

    if "z" in regions:
        t0 = time.time()
        hpath = os.path.join(WORK, "y6_hists_z.npz")
        fresh = not (args.resume and os.path.exists(hpath))
        if fresh:
            data = run_z_variants(args, model_nom, model_res)
        else:
            data = load_hists("z", hpath)
            print("[z] resumed from %s" % hpath, flush=True)
        res = eval_region("z", data, data_hists)
        res["wall_s"] = float(time.time() - t0)
        res["resumed_from"] = None if fresh else data.get("resumed_from")
        res["y4_closure"] = read_y4_closure()["z"] or {"status": "pending_y4"}
        payload["resonances"]["z"] = res
        if fresh:
            np.savez(hpath,
                     labels=np.array(data["labels"]),
                     cells=np.array(data["cell_ids"], dtype=np.int64),
                     edges=data["edges"],
                     n_pairs=np.int64(data["n_pairs"]),
                     **{k + "__hist": v["hist"] for k, v in data["variants"].items()},
                     **{k + "__sumw2": v["sumw2"] for k, v in data["variants"].items()})
        print("[z] done in %.1f s" % (time.time() - t0), flush=True)

    # --- flagging (needs M0 of the same region) ---
    for region, res in payload["resonances"].items():
        m0 = res["sensitivity"]["M0"]
        ratio0 = m0["ratio"]
        e0 = res.get("data_stat", {}).get("merged", {}).get("M0", {}).get(
            "sigma_err_scaled")
        for est in ("M1", "M2"):
            s = res["sensitivity"][est]
            e = res.get("data_stat", {}).get("merged", {}).get(est, {}).get(
                "sigma_err_scaled")
            worth = False
            if s["ratio"] is not None and ratio0 not in (None, 0):
                stat_ok = (e is not None and e0) and (e <= 2.0 * e0)
                worth = bool(s["ratio"] < 0.5 * ratio0 and stat_ok)
            s["worth_considering_as_nominal"] = worth
            s["data_stat_ratio_to_M0"] = (
                float(e / e0) if (e is not None and e0) else None)

    payload["y4_closure"] = read_y4_closure()
    payload["wall_s"] = float(time.time() - t_start)
    payload["peak_working_set_mb"] = peak_mem_mb()
    payload["status"] = "smoke" if args.smoke else "done"
    payload["finished_at_local"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    out = args.out
    with open(out, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print("[out] %s (%.1f s, peak %.0f MB)" % (out, payload["wall_s"],
                                               payload["peak_working_set_mb"]),
          flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
