# -*- coding: utf-8 -*-
"""Event-keyed chain machinery for the T8a-r3 identity ladder (R18).

The ladder walks from the identity (a chain that must reproduce the O chain
bin by bin) to the nominal embedding chain one change at a time.  To make the
step-to-step differences free of extra Monte Carlo noise every random draw is
keyed by (event key, repetition, purpose) through
otus_fastsim.closure.keyed_rng, and every chain sorts its input by event key
before accumulating, so a permutation of the input cannot change a histogram.

Entry points: run_chain (donor sample -> optional mass replacement -> rebuild
at the target mass -> optional FSR kernel -> B0 copies with keyed noise ->
acceptance -> D48 cell -> mass histogram) and sample_entries_keyed (keyed FSR
kernel draws with an explicit fallback kernel for BLOCKED pT bins).
"""
from __future__ import annotations

import numpy as np

from ..anchors import cells as cellgrid
from ..truth.rebuild import kin_from_muons, mass_of, muons_from_kinematics, rebuild_at_mass_4vec
from .chains import ChainAccumulator
from .keyed_rng import normals, uniforms
from .pseudo import acceptance_mask

__all__ = [
    "REGION_MASS",
    "sample_entries_keyed",
    "run_chain",
    "chain_mass",
    "four_array",
    "four_dict",
]

REGION_MASS = {"jpsi": 3.0969, "psi2s": 3.686097, "ups1s": 9.4603, "ups": 9.4603}

_FIELDS = ("x1", "dth1", "dphi1", "x2", "dth2", "dphi2")


def four_array(mu):
    """dict of component arrays -> (N, 4) array ordered (E, px, py, pz)."""
    return np.stack([np.asarray(mu["e"], dtype=np.float64),
                     np.asarray(mu["px"], dtype=np.float64),
                     np.asarray(mu["py"], dtype=np.float64),
                     np.asarray(mu["pz"], dtype=np.float64)], axis=-1)


def four_dict(v):
    """(N, 4) array ordered (E, px, py, pz) -> dict of component arrays."""
    v = np.asarray(v, dtype=np.float64)
    return {"px": v[:, 1], "py": v[:, 2], "pz": v[:, 3], "e": v[:, 0]}


def _scale_entries(entries, s, dtheta):
    """Apply (1-x)*(1+s) and optionally drop the angular part."""
    e = np.array(entries, dtype=np.float64, copy=True)
    if s != 0.0:
        e[:, 0] = 1.0 + (e[:, 0] - 1.0) * (1.0 + s)
        e[:, 3] = 1.0 + (e[:, 3] - 1.0) * (1.0 + s)
    if not dtheta:
        e[:, 1] = 0.0
        e[:, 2] = 0.0
        e[:, 4] = 0.0
        e[:, 5] = 0.0
    return e


def sample_entries_keyed(kernel, onia_pt, keys, rep, *, purpose="kernel",
                         s=0.0, dtheta=True, fallback=None):
    """Keyed FSR kernel entries for one repetition.

    kernel : FsrKernel (pT-binned for onia, single bin for Z).
    onia_pt : donor pair pT used to pick the pT bin.
    keys : uint64 event keys (part of the draw).
    rep : repetition index (part of the draw).
    fallback : FsrKernel used when the nominal bin array is empty (BLOCKED
        bins with N_eff below the pre-registered target).
    """
    pt = np.asarray(onia_pt, dtype=np.float64)
    key = np.asarray(keys, dtype=np.uint64)
    n = pt.size
    out = np.empty((n, len(_FIELDS)), dtype=np.float64)
    if n == 0:
        return out, 0
    bidx = kernel.bins_of(pt)
    n_fb = 0
    for b in np.unique(bidx):
        m = bidx == b
        kb, bb = kernel, int(b)
        if kernel.bins[bb]["weight"].size == 0:
            if fallback is None:
                raise ValueError("kernel bin %d is empty and no fallback was given" % bb)
            kb, bb = fallback, 0
            n_fb += int(m.sum())
        w = kb.bins[bb]["weight"]
        cw = np.cumsum(w)
        total = cw[-1]
        u = uniforms(key[m], rep, purpose, 1)[:, 0]
        idx = np.searchsorted(cw, u * total, side="right")
        idx = np.clip(idx, 0, w.size - 1)
        for j, f in enumerate(_FIELDS):
            out[m, j] = kb.bins[bb][f][idx]
    return _scale_entries(out, s, dtheta), n_fb


def chain_mass(region):
    """Nominal pair mass for one chain region."""
    return REGION_MASS[region]


def run_chain(pt1=None, eta1=None, phi1=None, q1=None, pt2=None, eta2=None,
              phi2=None, q2=None, weight=None, keys=None, *, region, n_os, model,
              mass=None, kernel=None, mu1=None, mu2=None, accept=True,
              chunk=20000, acc=None, onia_pt=None, collect_entries=False,
              max_copies=None, weight_scale=1.0, coarse_edges=None,
              coarse_bins=None):
    """Run one ladder chain step (see module docstring).

    Two donor modes:

    * kinematics mode (pt1, eta1, phi1, pt2, eta2, phi2 given): the pair is
      rebuilt at ``mass`` (scalar or per-pair array, default the region PDG
      mass) and then optionally dressed with the kernel.
    * four-vector mode (mu1, mu2 given as dicts of component arrays): the
      four-vectors are used as they are; no rebuild happens and ``mass`` is
      ignored.  The O chains use this mode so that their input is bitwise the
      same object as the world sample the S/Z ladders build.

    kernel : None or dict with keys
        mode    "world" (one fixed entry per pair, identical in every
                repetition) or "redraw" (fresh keyed entry per repetition)
        sample  callable(onia_pt, keys, rep) -> (entries, n_fallback)
        apply   callable(mu1_array, mu2_array, entries) -> (mu1, mu2)
        entries the fixed (n, 6) array for mode="world"
    """
    import torch

    q1 = np.asarray(q1, dtype=np.float64)
    q2 = np.asarray(q2, dtype=np.float64)
    weight = np.asarray(weight, dtype=np.float64)
    keys = np.asarray(keys, dtype=np.uint64)
    n = int(keys.size)
    if n == 0 or not (q1.size == n and q2.size == n and weight.size == n):
        raise ValueError("q1, q2, weight and keys must share one non-zero length")

    order = np.argsort(keys, kind="stable")
    skeys = keys[order]
    world_index = order.astype(np.int64)

    if mu1 is not None:
        t1 = four_array(mu1)[order]
        t2 = four_array(mu2)[order]
        if t1.shape[0] != n or t2.shape[0] != n:
            raise ValueError("four-vector inputs must match the key array")
        q1, q2, weight = q1[order], q2[order], weight[order]
        if onia_pt is None:
            onia_pt = np.hypot(t1[:, 1] + t2[:, 1], t1[:, 2] + t2[:, 2])
        else:
            onia_pt = np.asarray(onia_pt, dtype=np.float64)[order]
    else:
        arrays = [np.asarray(a, dtype=np.float64) for a in
                  (pt1, eta1, phi1, pt2, eta2, phi2)]
        if not all(a.size == n for a in arrays):
            raise ValueError("chain input arrays must all have the same length")
        pt1, eta1, phi1, pt2, eta2, phi2 = (a[order] for a in arrays)
        q1, q2, weight = q1[order], q2[order], weight[order]
        if onia_pt is None:
            onia_pt = np.hypot(pt1 * np.cos(phi1) + pt2 * np.cos(phi2),
                               pt1 * np.sin(phi1) + pt2 * np.sin(phi2))
        else:
            onia_pt = np.asarray(onia_pt, dtype=np.float64)[order]
        if mass is None:
            m0 = chain_mass(region)
        else:
            m0 = np.asarray(mass, dtype=np.float64)
            if m0.ndim:
                m0 = m0[order]
        mu1r, mu2r = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0)
        t1, t2 = four_array(mu1r), four_array(mu2r)

    mode = None if kernel is None else str(kernel.get("mode", "redraw"))
    if mode == "world":
        fixed = np.asarray(kernel["entries"], dtype=np.float64)[order]
        t1, t2 = kernel["apply"](t1, t2, fixed)
    elif mode not in (None, "redraw"):
        raise ValueError("unknown kernel mode %r" % (mode,))

    if acc is None:
        acc = ChainAccumulator(region)
    n_entries = 0
    n_fallback = 0
    collected = [] if collect_entries else None
    sp_rows, sp_cols, sp_w, sp_w2 = [], [], [], []
    nb = 0
    if coarse_edges is not None:
        coarse_edges = np.asarray(coarse_edges, dtype=np.float64)
        nb = int(coarse_bins if coarse_bins is not None else coarse_edges.size - 1)

    for start in range(0, n, chunk):
        stop = min(start + chunk, n)
        sl = slice(start, stop)
        a1, a2 = t1[sl], t2[sl]
        opt = np.asarray(onia_pt)[sl]
        skey = skeys[sl]
        widx = world_index[sl]
        q1c, q2c, wc = q1[sl], q2[sl], weight[sl]
        chunk_rows, chunk_cols, chunk_w, chunk_w2 = [], [], [], []
        for rep in range(n_os):
            if mode == "redraw":
                ent, nfb = kernel["sample"](opt, skey, rep)
                n_fallback += nfb
                b1, b2 = kernel["apply"](a1, a2, ent)
            else:
                b1, b2 = a1, a2
            k1 = kin_from_muons(four_dict(b1))
            k2 = kin_from_muons(four_dict(b2))
            z1 = normals(skey, rep, "b0_mu1")
            z2 = normals(skey, rep, "b0_mu2")
            with torch.no_grad():
                o1 = model(q=torch.as_tensor(q1c, dtype=torch.float32),
                           pt=torch.as_tensor(k1["pt"], dtype=torch.float32),
                           eta=torch.as_tensor(k1["eta"], dtype=torch.float32),
                           phi=torch.as_tensor(k1["phi"], dtype=torch.float32),
                           z=torch.as_tensor(z1, dtype=torch.float32))
                o2 = model(q=torch.as_tensor(q2c, dtype=torch.float32),
                           pt=torch.as_tensor(k2["pt"], dtype=torch.float32),
                           eta=torch.as_tensor(k2["eta"], dtype=torch.float32),
                           phi=torch.as_tensor(k2["phi"], dtype=torch.float32),
                           z=torch.as_tensor(z2, dtype=torch.float32))
            rpt1 = o1["pt_reco"].cpu().numpy().astype(np.float64)
            reta1 = o1["eta_reco"].cpu().numpy().astype(np.float64)
            rphi1 = o1["phi_reco"].cpu().numpy().astype(np.float64)
            rpt2 = o2["pt_reco"].cpu().numpy().astype(np.float64)
            reta2 = o2["eta_reco"].cpu().numpy().astype(np.float64)
            rphi2 = o2["phi_reco"].cpu().numpy().astype(np.float64)
            if collect_entries:
                collected.append({"world_index": widx.copy(),
                                  "rep": np.full(widx.size, rep),
                                  "truth_pt1": k1["pt"].copy(),
                                  "reco_pt1": rpt1.copy(),
                                  "q1": q1c.copy(),
                                  "rep_weight": wc / float(n_os)})
            good = acceptance_mask(rpt1, reta1, rpt2, reta2) if accept else np.ones(rpt1.size, bool)
            if not np.any(good):
                continue
            cells = cellgrid.assign(rpt1[good], reta1[good], rpt2[good], reta2[good])
            cell = np.where(cells["valid"], cells["cell"], -1)
            mm1 = muons_from_kinematics(rpt1[good], reta1[good], rphi1[good])
            mm2 = muons_from_kinematics(rpt2[good], reta2[good], rphi2[good])
            m = mass_of({k: mm1[k] + mm2[k] for k in ("px", "py", "pz", "e")})
            contrib = wc[good] * (weight_scale / float(n_os))
            n_entries += acc.add(m, cell, contrib, widx[good])
            if nb:
                bidx = np.searchsorted(coarse_edges, m) - 1
                sel = (bidx >= 0) & (bidx < nb) & (cell >= 0)
                if np.any(sel):
                    chunk_rows.append(np.flatnonzero(good)[sel])
                    chunk_cols.append(cell[sel].astype(np.int64) * nb + bidx[sel])
                    chunk_w.append(contrib[sel])
                    chunk_w2.append(contrib[sel] * contrib[sel])
            if max_copies is not None and n_entries >= max_copies:
                break
        if nb and chunk_rows:
            rows_c = np.concatenate(chunk_rows)
            cols_c = np.concatenate(chunk_cols)
            w_c = np.concatenate(chunk_w)
            w2_c = np.concatenate(chunk_w2)
            # Columns are a global index: cell * nbins + bin, so that the sparse
            # triplets can be reshaped to (N_CELLS, nbins).  A world row may land
            # in different cells for different repetitions, so duplicates are
            # combined on the (row, column) key instead of per-repetition maps.
            key = rows_c.astype(np.int64) * (np.int64(nb) * cellgrid.N_CELLS) + cols_c
            ukey, inv = np.unique(key, return_inverse=True)
            sp_rows.append(widx[ukey // (np.int64(nb) * cellgrid.N_CELLS)])
            sp_cols.append((ukey % (np.int64(nb) * cellgrid.N_CELLS)).astype(np.int64))
            sp_w.append(np.bincount(inv, weights=w_c).astype(np.float64))
            sp_w2.append(np.bincount(inv, weights=w2_c).astype(np.float64))
        if max_copies is not None and n_entries >= max_copies:
            break

    diag = {"n_pairs": int(n), "n_entries": int(n_entries),
            "n_fallback_bin": int(n_fallback)}
    if nb:
        diag["matrix_rows"] = (np.concatenate(sp_rows).astype(np.int64)
                               if sp_rows else np.empty(0, dtype=np.int64))
        diag["matrix_cols"] = (np.concatenate(sp_cols).astype(np.int32)
                               if sp_cols else np.empty(0, dtype=np.int32))
        diag["matrix_w"] = (np.concatenate(sp_w).astype(np.float64)
                            if sp_w else np.empty(0, dtype=np.float64))
        diag["matrix_w2"] = (np.concatenate(sp_w2).astype(np.float64)
                             if sp_w2 else np.empty(0, dtype=np.float64))
        diag["matrix_nbins"] = int(nb)
    if collect_entries:
        diag["entries"] = collected
    return acc, diag