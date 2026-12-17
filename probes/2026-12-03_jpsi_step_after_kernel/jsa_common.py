# -*- coding: utf-8 -*-
"""Shared pieces of the "J/psi steps after the kernel" probe (probe level, sandbox seeds; numbers not to be quoted).

Nothing in the probes directory is edited: everything is imported from there or copied here.

Where the steps enter the adopted pool (read, not measured):
  kpool_v5.py:one_file  line 84   pre-cut on the generator-level muon pT, LO_CUT = (7.5, 12.5) (kpool_v5.py:67)
  kv5.py:weights_v5     line 55   m8 = W1.above(M)  (jpsi_weights.py:95-96: mu_lo >= 8 and mu_hi >= 13, GENERATOR pT)
                        line 63   w[~m8] = 0.0      the zero weight below the generator-level steps
  kbackend.py:model_cell_sums  lines 66-72, and g3fit3_gpu.chunk_entries lines 187-191 apply only the mass range, the
  window, the kernel's pt_min / |eta|_max and the cell edges (on the smeared pair pT).  No cut on the smeared
  muon pT at 8 / 13 GeV anywhere.
"""
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
FIT = os.path.join(ROOT, "probes", "2026-11-29_fit_library")
for _p in (FIT, os.path.join(ROOT, "probes", "2026-11-29_background_layer"),
           os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_weighting"),
           os.path.join(ROOT, "probes", "2026-11-27_jpsi_spectrum_from_data"),
           os.path.join(ROOT, "task_book", "G3_payload"),
           os.path.join(ROOT, r"C:\Users\AhrixMarin\Desktop\otus_program\src")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
sys.stdout.reconfigure(encoding="utf-8")

import kpool_compare as KC  # noqa: E402  (imports kv5 which reads argv[1]; our scripts use env vars only)
import kpool_v5 as KP  # noqa: E402
import jpsi_weights as W1  # noqa: E402
import jpsi_weights_v2 as V2  # noqa: E402
import jpsi_weights_v4 as V4  # noqa: E402

REC5 = os.path.join(ROOT, "probes", "2026-11-28_jpsi_weights", "jpsi_weight_recipe_v5.npz")
STEP_LO, STEP_HI = 8.0, 13.0
MWIN = KP.MWIN
RHO = (9.0 / 20.0) ** 3        # share of the lo files' pT^-4 spectrum above 20 GeV relative to a file from 20 GeV


def files(n_hi, n_lo):
    hi = sorted(glob.glob(os.path.join(KC.JPG2, "hi_*.bin")))[:n_hi]
    lo = sorted(glob.glob(os.path.join(KC.JPG2, "lo_*.bin")))[:n_lo]
    return hi, lo


def weights_loose(M, rec5, mode):
    """Fifth-version weights for every row, also below the generator-level steps.
    The spectrum factor b x S uses the pair's pT and |y| before the decay only.  The table T2 is in dphi and |eta| of
    the harder muon.  T1 is in (softer pT, harder pT, |y|) and is zero below the steps (it was fitted on the data
    above the steps):
      W1  the muon-pT arguments of T1 are clamped to the steps, i.e. the edge bins (8, 13) are used;
      W2  T1 is set to 1 for rows below the generator-level steps (no muon-pT table factor there).
    Rows above the steps get the adopted weight in both modes."""
    d = KP.weight_inputs(M)
    b = (d["pt_pre"].astype(np.float64) / float(rec5["base_pt"])) ** float(rec5["base_power"])
    w0 = V4.s_rows({"pt_pre": d["pt_pre"], "absy_pre": d["absy_pre"]}, b, {"par": rec5["par"]},
                   rec5["y_nodes"].astype(np.float64))
    above = (d["mu_lo"] >= STEP_LO) & (d["mu_hi"] >= STEP_HI)
    if mode == "W1":
        dc = dict(d)
        dc["mu_lo"] = np.maximum(d["mu_lo"], STEP_LO)
        dc["mu_hi"] = np.maximum(d["mu_hi"], STEP_HI)
        i1, _ = W1.P2.index_nd(dc, W1.F.S3)
        t1 = rec5["T1"][i1]
    elif mode == "W2":
        i1, _ = W1.P2.index_nd(d, W1.F.S3)
        t1 = np.where(above, rec5["T1"][i1], 1.0)
    else:
        raise ValueError(mode)
    return w0 * t1 * rec5["T2"][V2.idx2(d)], above


def load_loose(path, rec5, cut):
    """The rows of one JPG2 file that the loose pool keeps (the same construction as kpool_v5.one_file: wide
    generator-level mass range, the twelve ONIA cells at the generator level), but with the generator-level muon-pT
    cut at `cut` = (soft, hard) instead of (7.5, 12.5), and with the weights of weights_loose (not zeroed below the
    steps).  Returns (pool, w1, w2, ptonium) or None."""
    a = np.fromfile(path, dtype=np.float32).reshape(-1, len(KC.COLS)).astype(np.float64)
    v = {k: a[:, i] for i, k in enumerate(KC.COLS)}
    v["q1"], v["q2"] = -v["q1"], -v["q2"]
    lo = np.minimum(v["pt1"], v["pt2"])
    hi = np.maximum(v["pt1"], v["pt2"])
    pre = (v["m"] >= MWIN[0]) & (v["m"] < MWIN[1]) & (lo >= cut[0]) & (hi >= cut[1])
    v = {k: x[pre] for k, x in v.items()}
    d = KC.P1.derived(v)
    ok = np.isin(d["cell"], KC.P1.ONIA)
    if int(ok.sum()) == 0:
        return None
    M = {k: x[ok] for k, x in v.items()}
    for k, x in d.items():
        M[k] = x[ok]
    M["mass"] = M["m"]
    w1, ab = weights_loose(M, rec5, "W1")
    w2, _ = weights_loose(M, rec5, "W2")
    keep = np.flatnonzero((w1 > 0) | (w2 > 0) | ab)
    pool = KC.pool_of(M, keep)
    return pool, w1[keep], w2[keep], M["pt_onium"][keep]


# ----------------------------------------------------------------------------------------------- the kernel pass
SUMS = ("n_tot", "n_win", "sum_m", "sum_m2", "sum_q", "sum_q2")
_GG = {}


def kernel_pass(pool, extras, specs, seed, smear=True, ctx_hook=None):
    """One pass of the pool through the frozen kernel at theta = 0 (kbackend.model_cell_sums, copied, with several
    weightings accumulated on the SAME smeared pairs).
    extras: dict name -> per-pair float64 array (pool order).  specs: dict name -> f(ctx) -> weight tensor (n,).
    ctx has: lo_r, hi_r (smeared softer / harder muon pT at theta = 0), lo_g, hi_g (generator-level ones), the extras
    as device tensors.  smear=False sets the kernel's relative deviation to zero (reconstructed pT = generator pT).
    Returns {spec name: {cell: {sum name: value}}}."""
    import torch
    import g3fit3_gpu as GG
    import kbackend as KB
    BL = KB.BL
    s = BL.SETUP["J"]
    cells = BL.ALL_J
    nb = s["edges"].size - 1
    per = 12
    if "ready" not in _GG:
        GG.setup()
        _GG["ready"] = True
    P = GG.pool_to_device(pool)
    n_pool = int(pool["n"])
    idx = np.arange(n_pool, dtype=np.int64)
    m = GG.make_model("J", P, idx, [int(seed)], n_rep=1, weights=None)
    par = GG.G.par4(None)
    dev = GG.S["dev"]
    e = torch.as_tensor(s["edges"], device=dev)
    win = torch.as_tensor(np.array([s["win"][0], s["win"][1]]), device=dev)
    acc = {k: torch.zeros(len(cells), 6, dtype=torch.float64, device=dev) for k in specs}
    ext = {k: torch.as_tensor(np.ascontiguousarray(v), device=dev) for k, v in extras.items()}
    off = 0
    with torch.no_grad():
        for ch in m["chunks"]:
            n = int(ch["n"])
            if not smear:
                ch["r"] = torch.zeros_like(ch["r"])
                ch["center"] = torch.zeros_like(ch["center"])
            b, mass, p1, p2 = GG.chunk_entries("J", ch, par)
            ok = (b >= 0) & (mass >= float(s["edges"][0])) & (mass < float(s["edges"][-1]))
            row = torch.div(b, per, rounding_mode="floor")
            inwin = ok & (mass >= win[0]) & (mass < win[1])
            qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
            g1, g2 = ch["gpt"][:n], ch["gpt"][n:]
            ctx = {"lo_r": torch.minimum(p1, p2), "hi_r": torch.maximum(p1, p2),
                   "lo_g": torch.minimum(g1, g2), "hi_g": torch.maximum(g1, g2), "mass": mass, "ok": ok,
                   "inwin": inwin, "row": row, "p1": p1, "p2": p2}
            for k, v in ext.items():
                ctx[k] = v[off:off + n]
            if ctx_hook is not None:
                ctx_hook(ctx, ch)
            for name, f in specs.items():
                w = f(ctx).to(torch.float64)
                w = torch.where(ok, w, torch.zeros_like(w))
                ww = torch.where(inwin, w, torch.zeros_like(w))
                cols = torch.stack([w, ww, ww * mass, ww * mass * mass, ww * qv, ww * qv * qv], dim=1)
                for j in range(6):
                    acc[name][:, j].index_add_(0, row[ok], cols[ok, j])
            off += n
    GG.free(m)
    out = {}
    for k, a in acc.items():
        a = a.cpu().numpy()
        out[k] = {int(c): {SUMS[j]: float(a[i, j]) for j in range(6)} for i, c in enumerate(cells)}
    return out


def add_into(total, part):
    for name, cs in part.items():
        t = total.setdefault(name, {})
        for c, d in cs.items():
            u = t.setdefault(c, {k: 0.0 for k in SUMS})
            for k in SUMS:
                u[k] += d[k]


def moments(sums_by_cell):
    out = {}
    for c, d in sums_by_cell.items():
        n = d["n_win"]
        if n <= 0:
            out[c] = {"fw": 0.0, "n": 0.0, "mean": np.nan, "var": np.nan, "q": np.nan}
            continue
        mean = d["sum_m"] / n
        out[c] = {"fw": n / d["n_tot"], "n": n, "mean": mean, "var": d["sum_m2"] / n - mean * mean,
                  "q": d["sum_q"] / n}
    return out
