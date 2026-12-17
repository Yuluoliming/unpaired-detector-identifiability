# -*- coding: utf-8 -*-
"""otus_analysis.kernel.engine -- one kernel pass: draw the frozen kernel once per pair-draw, apply the correction
layer at many thetas on the same draws, and add up the sums the model tables are made of.

The kernel and the correction layer are the frozen G3 library (task_book/G3_payload: g3fit.py, g3fit2.py,
g3fit3.py, g3fit3_gpu.py), loaded through taskkit.load_frozen with the recorded sha256.  Nothing in it is changed
or patched.  What the probes set through the environment at import time is an argument here:

    rng     "numpy" or "torch": g3fit3_gpu.RNG, which that module reads from G3FIT3_GPU_RNG when it is executed.
            Every Engine executes its own copy of g3fit3_gpu, with the variable set only while the copy is loaded.
            (bg_layer sets "torch" with setdefault, so every probe table of 2026-11-29 to 2026-12-04 is "torch".)
    piece   pair-draws per chunk, passed to make_model explicitly (G3FIT3_GPU_PIECE only gives the default there).
            The seed of a chunk is seed + [block, piece index]: rng and piece are part of the model, not of its speed.

A pass (Engine.run): for every block (pool, weights, seed list, pair indices) one model is drawn with
g3fit3_gpu.make_model; for every chunk and every theta g3fit3_gpu.chunk_entries gives the bin, the mass and the two
corrected pT of every pair; every spec of that theta adds its sums.  A spec (Spec) chooses
    weight   the name of a pool-aligned weight array of the block ("unit": 1).  The weight of a pair-draw is taken
             by its pair index (the chunk slices of make_model are rebuilt), so any n_rep works; for n_rep = 1 this
             is the probes' slicing by offset.
    cut      "none"; "gen": both generator pT of the pool above the steps; "after": both corrected pT (after the
             kernel and the correction layer) above the steps.  Steps (softer, harder) = (8, 13) GeV for J/psi.
    parity   "all", "ev", "od": parity of the pair's position in the block's index list (the probes' even/odd).
    binning  "cell" (the rows of the resonance's cells) or "fine" (cell x 12 phi bins of the mu+ x classes).
    sums     "std6"  n_tot (w in range and cut), n_win, sum m, sum m^2, sum qv, sum qv^2  (absolute m)
             "wsq7"  window sums of w^2 x^k (k = 0..4), w^2 qv, w^2 qv^2               (x = m - m0)
             "fine6" window sums of w, w x, w x^2, w qv, w qv^2, w^2                    (x = m - m0)
    with qv = 1/pT(mu+) - 1/pT(mu-) of the corrected pT, the mass range and window of RES.

moments() turns std6 sums into the numbers the tables store (n, fw, mean, var with the divisor n, charge, q2),
model_errors() adds the model's own sampling errors from wsq7 (jtc_build.py), fine_moments() reads fine6.

The direction term (probes/2026-12-04_network_step2_direction_term) is not implemented here.  Engine.run takes it as
an explicit argument: a function (gg, chunk, par) -> cos(delta phi) of the chunk's pairs, applied on a copy of the
chunk (dict(chunk, cdphi=...)) before chunk_entries, which is what tp_term.install did by wrapping the module.
"""
import collections
import os
import sys
import time

import numpy as np

from .. import paths
from ..taskkit.taskkit import load_frozen, sha256_file

FROZEN_LIBS = (("g3fit", "g3fit.py", "caafb35f8f586225150b72ca6d7053c433485c06beea6888aaefbb5094999128"),
               ("g3fit2", "g3fit2.py", "fa8fbef3e051ab71fb43882732867754f95939d5b88e69a7225d5362f96998ea"),
               ("g3fit3", "g3fit3.py", "272a41bfa41128474e904cf8d7524997128c95aaa5dad433fc5762ba714c9da3"))
GG_FILE = "g3fit3_gpu.py"
GG_SHA256 = "c03b556b6a7b9416038af63761ae590d04df09d8676ce2d10b603d739590fa41"
ENV_RNG, ENV_PIECE = "G3FIT3_GPU_RNG", "G3FIT3_GPU_PIECE"
RNGS = ("numpy", "torch")
DEFAULT_RNG = "torch"
DEFAULT_PIECE = 2000000
N_PHI = 12
RES = {
    "Z": {"cells": (4, 8, 9, 13, 14, 19), "n_cls": 4, "m0": 91.1876, "range": (60.0, 120.0), "win": (81.0, 101.0),
          "steps": None},
    "J": {"cells": (1, 2, 3, 6, 7, 8, 11, 12, 13, 16, 17, 18), "n_cls": 1, "m0": 3.0969, "range": (2.60, 3.55),
          "win": (2.95, 3.25), "steps": (8.0, 13.0)},
}
CUTS = ("none", "gen", "after")
PARITIES = ("all", "ev", "od")
BINNINGS = ("cell", "fine")
SUM_NAMES = {"std6": ("n_tot", "n_win", "sum_m", "sum_m2", "sum_q", "sum_q2"),
             "wsq7": ("w2", "w2x", "w2x2", "w2x3", "w2x4", "w2q", "w2q2"),
             "fine6": ("w", "wx", "wx2", "wq", "wq2", "w2")}
FOUR_NAMES = ("a", "kappa", "c", "s", "d", "eps")

Spec = collections.namedtuple("Spec", ("weight", "cut", "parity", "binning", "sums"))
SPEC_DEFAULTS = ("unit", "none", "all", "cell", "std6")


# ----------------------------------------------------------------------------- the frozen library
def _same_file(mod, path):
    have = getattr(mod, "__file__", None) or ""
    return os.path.normcase(os.path.realpath(have)) == os.path.normcase(os.path.realpath(path))


def load_libs():
    """g3fit, g3fit2, g3fit3 under their own names (g3fit3_gpu and g3fit3 import them by name), each checked by
    sha256.  A module already loaded under one of the names is kept only if it came from the same file and that file
    still has the recorded sha256."""
    out = {}
    for name, fname, sha in FROZEN_LIBS:
        path = paths.loc("g3_payload", fname)
        mod = sys.modules.get(name)
        if mod is None:
            mod = load_frozen(name, path, sha)
        elif not _same_file(mod, path) or sha256_file(path) != sha:
            raise RuntimeError("{} is already loaded from {}, not from the frozen {} with sha256 {}".format(
                name, getattr(mod, "__file__", None), path, sha))
        out[name] = mod
    return out


def load_gg(rng, piece, name):
    """Execute a private copy of g3fit3_gpu (module name `name`) with G3FIT3_GPU_RNG = rng and G3FIT3_GPU_PIECE =
    piece set only while it loads; the environment is restored afterwards."""
    if rng not in RNGS:
        raise ValueError("rng must be one of {}".format(RNGS))
    old = {k: os.environ.get(k) for k in (ENV_RNG, ENV_PIECE)}
    os.environ[ENV_RNG], os.environ[ENV_PIECE] = rng, str(int(piece))
    try:
        gg = load_frozen(name, paths.loc("g3_payload", GG_FILE), GG_SHA256)
    finally:
        for k, v in old.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v
    if gg.RNG != rng or int(gg.PIECE) != int(piece):
        raise RuntimeError("g3fit3_gpu did not take RNG {} / PIECE {}".format(rng, piece))
    return gg


# ----------------------------------------------------------------------------- specs
def spec(text=None, **kw):
    """A Spec from "<weight>.<cut>.<parity>.<binning>.<sums>" (trailing fields may be left out) or keywords."""
    vals = list(SPEC_DEFAULTS)
    if text:
        parts = str(text).split(".")
        if len(parts) > len(vals):
            raise ValueError("too many fields in {!r}".format(text))
        vals[:len(parts)] = parts
    out = Spec(*vals)._replace(**kw)
    if out.cut not in CUTS or out.parity not in PARITIES or out.binning not in BINNINGS or out.sums not in SUM_NAMES:
        raise ValueError("bad spec {}".format(out))
    return out


def as_spec(s):
    return s if isinstance(s, Spec) else spec(s)


def spec_name(s):
    return ".".join(as_spec(s))


def _columns(kind, w_ok, ww, mass, x, qv):
    if kind == "std6":
        return [w_ok, ww, ww * mass, ww * mass * mass, ww * qv, ww * qv * qv]
    if kind == "wsq7":
        w2 = ww * ww
        return [w2, w2 * x, w2 * x * x, w2 * x ** 3, w2 * x ** 4, w2 * qv, w2 * qv * qv]
    return [ww, ww * x, ww * x * x, ww * qv, ww * qv * qv, ww * ww]


# ----------------------------------------------------------------------------- the engine
class Engine:
    """The frozen kernel on a device, with the two import-time knobs as arguments.

    rng, piece  see the module's docstring; both are recorded (record()).
    device      torch device of the kernel copy; threads: torch threads (g3fit3.setup)."""

    def __init__(self, rng=DEFAULT_RNG, piece=DEFAULT_PIECE, device="cuda", threads=None):
        import torch
        self.torch = torch
        self.rng, self.piece = rng, int(piece)
        self.libs = load_libs()
        self.gg_name = "otus_kernel_g3fit3_gpu_{}_{}".format(rng, id(self))
        self.gg = load_gg(rng, self.piece, self.gg_name)
        self.f = self.gg.setup(device, threads)
        for res, cfg in RES.items():
            got = tuple(int(c) for c in self.f.RES[res]["cells"])
            if got != cfg["cells"]:
                raise RuntimeError("the frozen kernel's {} cells are {}, not {}".format(res, got, cfg["cells"]))
            if int(self.f.N_CLS[res]) != cfg["n_cls"] or int(self.f.N_PHI) != N_PHI:
                raise RuntimeError("the frozen kernel's fine binning differs from RES")

    def record(self):
        """What the model depends on besides the pool, the weights, the seed list and n_rep."""
        t = self.torch
        dev = self.gg.S["dev"]
        return {"rng": self.rng, "piece": self.piece, "g3fit3_gpu.RNG": self.gg.RNG, "g3fit3_gpu.PIECE": int(self.gg.PIECE),
                "frozen_sha256": dict([(f, s) for _, f, s in FROZEN_LIBS] + [(GG_FILE, GG_SHA256)]),
                "device": str(dev), "device_name": t.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu",
                "torch": t.__version__, "numpy": np.__version__}

    def par(self, theta, theta_ref=None):
        """The correction layer's parameters in g3fit3_gpu's form {name: four |eta|-group values}.
        theta: None (zero), a 12-vector (a, kappa, c, s, d, eps for |eta| < 1.2, then the same for 1.2 to 2.4), a dict
        {"a_g0": ...} (missing names zero), or already the four-group form {"a": [4 values], ..., "eps": [...]}.
        theta_ref: a 12-vector; theta is then an offset and the point is theta_ref + theta."""
        if isinstance(theta, dict) and theta and set(theta) <= set(FOUR_NAMES):
            if theta_ref is not None:
                raise ValueError("theta_ref cannot be added to a four-group theta")
            if set(theta) != set(FOUR_NAMES):
                raise ValueError("a four-group theta needs all of {}".format(FOUR_NAMES))
            out = {k: np.asarray(theta[k], dtype=np.float64) for k in FOUR_NAMES}
            if any(v.shape != (4,) for v in out.values()):
                raise ValueError("a four-group theta has four values per name")
            return out
        t = self.gg.G.theta_array(theta)
        if theta_ref is not None:
            t = np.asarray(theta_ref, dtype=np.float64) + t
        return self.gg.G.par4(t)

    def run(self, res, blocks, thetas, jobs, n_rep=1, smear=True, theta_ref=None, steps=None, direction=None,
            log=None):
        """One kernel pass over `blocks`; the correction layer at every theta on the same draws.

        res     "Z" or "J"
        blocks  iterable of (pool, weights, seed) or (pool, weights, seed, idx):
                  pool     {"n", "q", "pt", "gpt", "eta", "phi"}: 2n entries, all first muons then all second muons
                  weights  {name: n values aligned with the pool's pairs} or None ("unit" is always there)
                  seed     list of ints (the model's seed list)
                  idx      pair indices into the pool (default: all, in order)
        thetas  {tid: theta} (see par); jobs {tid: [spec or spec string, ...]}
        n_rep   kernel draws per pair (a multiple of g3fit3.COPIES[res] when larger)
        smear   False: the kernel's random part and its centre set to zero (the probes' smear=False)
        steps   (softer, harder) pT of the cuts "gen" and "after" [GeV]; default RES[res]["steps"]
        direction  None or f(gg, chunk, par) -> cos(delta phi) of the chunk's pairs (see the module's docstring)
        log     None or f(block index, n pairs, seconds)
        Returns {"sums": {(tid, Spec): array}, "cells", "names": {Spec: sum names}, "record"}: cell binning gives
        (n_cells, n_sums) in the row order of RES[res]["cells"], fine binning (n_cells, 12, n_cls, n_sums)."""
        cfg = RES[res]
        jobs = {tid: [as_spec(s) for s in specs] for tid, specs in jobs.items()}
        missing = set(jobs) - set(thetas)
        if missing:
            raise KeyError("jobs without a theta: {}".format(sorted(missing)))
        steps = cfg["steps"] if steps is None else tuple(float(v) for v in steps)
        if steps is None and any(s.cut != "none" for ss in jobs.values() for s in ss):
            raise ValueError("cuts on the steps need steps for {}".format(res))
        pars = {tid: self.par(thetas[tid], theta_ref) for tid in jobs}
        acc = {(tid, s): self._zeros(res, s) for tid, ss in jobs.items() for s in ss}
        rec = {"res": res, "n_rep": int(n_rep), "smear": bool(smear), "steps": steps,
               "theta_ref": None if theta_ref is None else [float(v) for v in theta_ref],
               "direction": None if direction is None else getattr(direction, "__name__", repr(direction)),
               "engine": self.record(), "blocks": []}
        for bi, blk in enumerate(blocks):
            t0 = time.time()
            info = self._block(res, blk, jobs, pars, acc, int(n_rep), smear, steps, direction)
            info["seconds"] = time.time() - t0
            rec["blocks"].append(info)
            if log:
                log(bi, info["n_pairs"], info["seconds"])
        sums = {}
        for (tid, s), a in acc.items():
            arr = a.cpu().numpy()
            if s.binning == "fine":
                arr = arr.reshape(len(cfg["cells"]), N_PHI, cfg["n_cls"], arr.shape[-1])
            sums[(tid, s)] = arr
        names = {s: SUM_NAMES[s.sums] for ss in jobs.values() for s in ss}
        return {"sums": sums, "cells": cfg["cells"], "names": names, "record": rec}

    # --------------------------------------------------------------------- internals of run
    def _zeros(self, res, s):
        cfg = RES[res]
        rows = len(cfg["cells"]) * (N_PHI * cfg["n_cls"] if s.binning == "fine" else 1)
        return self.torch.zeros(rows, len(SUM_NAMES[s.sums]), dtype=self.torch.float64, device=self.gg.S["dev"])

    def _block(self, res, blk, jobs, pars, acc, n_rep, smear, steps, direction):
        """Draw one block's model and add its sums.  Returns the block's record."""
        gg, torch = self.gg, self.torch
        pool, weights, seed = blk[0], dict(blk[1] or {}), [int(v) for v in blk[2]]
        n_pool = int(pool["n"])
        idx = np.arange(n_pool, dtype=np.int64) if len(blk) < 4 or blk[3] is None else np.asarray(blk[3], dtype=np.int64)
        cp = min(int(gg.G3.COPIES[res]), n_rep)
        if n_rep % cp:
            raise ValueError("n_rep {} is not a multiple of the {} draws of a block of {}".format(n_rep, cp, res))
        dev = gg.S["dev"]
        used = {s.weight for ss in jobs.values() for s in ss} - {"unit"}
        wdev = {}
        for k in used:
            w = np.asarray(weights[k], dtype=np.float64)
            if w.shape != (n_pool,):
                raise ValueError("weight {} has shape {}, the pool has {} pairs".format(k, w.shape, n_pool))
            wdev[k] = torch.as_tensor(np.ascontiguousarray(w), device=dev)
        P = gg.pool_to_device(pool)
        model = gg.make_model(res, P, idx, seed, n_rep=n_rep, weights=None, piece=self.piece)
        n_chunks = 0
        with torch.no_grad():
            for ch, pos in self._chunks(model, idx.size, cp, n_rep, seed):
                n_chunks += 1
                if not smear:
                    ch["r"] = torch.zeros_like(ch["r"])
                    ch["center"] = torch.zeros_like(ch["center"])
                tpos = torch.as_tensor(pos, device=dev)
                tw = {k: v[torch.as_tensor(idx[pos], device=dev)] for k, v in wdev.items()}
                for tid, specs in jobs.items():
                    self._add(res, ch, pars[tid], specs, [acc[(tid, s)] for s in specs], tw, tpos, steps, direction)
                del tpos, tw
        gg.free(model)
        del P, wdev
        torch.cuda.empty_cache()
        return {"n_pairs": int(idx.size), "seed": seed, "n_chunks": n_chunks, "n_pool": n_pool}

    def _chunks(self, model, n, cp, n_rep, seed):
        """The chunks of make_model with the positions (in the index list) of their pairs, rebuilt from its loops:
        for block k, piece p: positions (lo .. lo + piece) mod n of the list tiled cp times."""
        chunks, total, i = model["chunks"], cp * n, 0
        for k in range(n_rep // cp):
            for p, lo in enumerate(range(0, total, self.piece)):
                ch = chunks[i]
                i += 1
                pos = np.arange(lo, min(lo + self.piece, total), dtype=np.int64) % n
                if int(ch["n"]) != pos.size or int(ch["block"]) != k or list(ch["seed"]) != seed + [k, p]:
                    raise RuntimeError("the chunks of make_model are not in the expected order")
                yield ch, pos
        if i != len(chunks):
            raise RuntimeError("make_model made {} chunks, {} expected".format(len(chunks), i))

    def _add(self, res, ch, par, specs, accs, tw, tpos, steps, direction):
        """chunk_entries at one theta, then the sums of every spec of that theta."""
        gg, torch, cfg = self.gg, self.torch, RES[res]
        n = int(ch["n"])
        chx = ch if direction is None else dict(ch, cdphi=direction(gg, ch, par))
        b, mass, p1, p2 = gg.chunk_entries(res, chx, par)
        ok0 = (b >= 0) & (mass >= cfg["range"][0]) & (mass < cfg["range"][1])
        per = N_PHI * cfg["n_cls"]
        row = torch.div(b, per, rounding_mode="floor")
        qv = torch.where(ch["pos1"], 1.0 / p1 - 1.0 / p2, 1.0 / p2 - 1.0 / p1)
        x = mass - cfg["m0"]
        cut = {"none": ok0}
        for s, a in zip(specs, accs):
            if s.cut not in cut:
                if s.cut == "after":
                    lo, hi = torch.minimum(p1, p2), torch.maximum(p1, p2)
                else:
                    lo, hi = torch.minimum(ch["gpt"][:n], ch["gpt"][n:]), torch.maximum(ch["gpt"][:n], ch["gpt"][n:])
                cut[s.cut] = ok0 & (lo >= steps[0]) & (hi >= steps[1])
            ok = cut[s.cut]
            if s.parity != "all":
                ok = ok & ((tpos % 2) == (0 if s.parity == "ev" else 1))
            w = torch.ones(n, dtype=torch.float64, device=b.device) if s.weight == "unit" else tw[s.weight]
            w_ok = torch.where(ok, w, torch.zeros_like(w))
            ww = torch.where(ok & (mass >= cfg["win"][0]) & (mass < cfg["win"][1]), w_ok, torch.zeros_like(w_ok))
            cols = torch.stack(_columns(s.sums, w_ok, ww, mass, x, qv), dim=1)
            a.index_add_(0, (row if s.binning == "cell" else b)[ok], cols[ok])


# ----------------------------------------------------------------------------- from sums to the table numbers
def moments(a):
    """std6 sums (..., 6) -> {n_tot, n, fw, mean, var, charge, q2} as the builders compute them (kbackend.moments,
    zt_engine.moments_of): fw = n_win / n_tot, mean = sum m / n_win, var = sum m^2 / n_win - mean^2 (divisor n),
    charge = sum qv / n_win, q2 = sum qv^2 / n_win.  Empty windows give nan (fw 0 when n_tot is 0)."""
    a = np.asarray(a, dtype=np.float64)
    n_tot, n = a[..., 0], a[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(n > 0, a[..., 2] / n, np.nan)
        return {"n_tot": n_tot, "n": n, "fw": np.where(n_tot != 0, n / n_tot, 0.0), "mean": mean,
                "var": np.where(n > 0, a[..., 3] / n - mean * mean, np.nan),
                "charge": np.where(n > 0, a[..., 4] / n, np.nan), "q2": np.where(n > 0, a[..., 5] / n, np.nan)}


def cell_table(a, cells, keys=("n_tot", "n", "fw", "mean", "var", "charge", "q2")):
    """std6 sums of the cell binning -> {cell: {key: float}} (the tables' "theta0" layout)."""
    mo = moments(a)
    return {int(c): {k: float(mo[k][i]) for k in keys} for i, c in enumerate(cells)}


def model_errors(std6, wsq7, m0):
    """The model's own sampling errors from the window sums of w and w^2 (jtc_build.py, extras): n_eff, and the
    errors of the window mean, variance and charge.  std6, wsq7: (..., 6) and (..., 7) of the same cells."""
    s, q = np.asarray(std6, dtype=np.float64), np.asarray(wsq7, dtype=np.float64)
    n = s[..., 1]
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = s[..., 2] / n - m0
        S = [q[..., k] for k in range(5)]
        cen2 = S[2] - 2 * mx * S[1] + mx ** 2 * S[0]
        cen4 = S[4] - 4 * mx * S[3] + 6 * mx ** 2 * S[2] - 4 * mx ** 3 * S[1] + mx ** 4 * S[0]
        var = s[..., 3] / n - (s[..., 2] / n) ** 2
        qbar = s[..., 4] / n
        cq = q[..., 6] - 2 * qbar * q[..., 5] + qbar ** 2 * S[0]
        return {"n_eff": n * n / S[0], "err_mean": np.sqrt(cen2) / n,
                "err_var": np.sqrt(np.maximum(cen4 - 2 * var * cen2 + var ** 2 * S[0], 0.0)) / n,
                "err_charge": np.sqrt(np.maximum(cq, 0.0)) / n}


def fine_moments(a):
    """fine6 sums (..., 6) -> {n, mx (mean of m - m0), var, charge, q2, n_eff} (fine_engine.moments)."""
    a = np.asarray(a, dtype=np.float64)
    n = a[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        mx = a[..., 1] / n
        return {"n": n, "mx": mx, "var": a[..., 2] / n - mx * mx, "charge": a[..., 3] / n, "q2": a[..., 4] / n,
                "n_eff": n * n / a[..., 5]}
