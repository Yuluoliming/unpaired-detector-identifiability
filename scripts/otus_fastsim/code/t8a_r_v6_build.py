# -*- coding: utf-8 -*-
"""T8a-r V6: U5 embedded-truth samples with the new source identifier.

For every anchor cell of one resonance this builds the embedded truth sample of
the U5 method from the 19 dimuon_anchor pair shards:

  * each pair gets the D48 cell of its *observed* kinematics
    (anchors.cells.assign; R13: out-of-grid pairs are dropped, never clipped);
  * the pair is classified into the peak window / sidebands of its cell with the
    pre-registered window spec (truth.embed, nominal + variation);
  * peak pairs are subsampled deterministically to at most 1e6 per cell by the
    ascending sha256 of the source identifier (shard, row, event_id);
  * sideband pairs enter with the linear-background weight
    w = -peak_width/sideband_width scaled by kept/peak_total;
  * every kept pair is rebuilt exactly at the resonance mass
    (truth.rebuild.rebuild_at_mass_4vec; for the Z the mass is drawn from the
    U3 line-shape table work/priors/fsr_v2/z_fsr_v2.npz);
  * no FSR kernel is applied here (that is V8): the stored arrays are the
    "rebuilt, pre-FSR" truth pairs.

Output: work/truth/embed_v1/<region>/<label>__<variant>.npz (one file per cell
and variant) plus manifest_<region>.json.

Usage:
    python code/t8a_r_v6_build.py --regions ups1s,z
    python code/t8a_r_v6_build.py --regions jpsi,psi2s   # needs V2 sigma tables
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone

import numpy as np

sys.path.insert(0, os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\src"))

from otus_fastsim.anchors import cells as cellgrid                     # noqa: E402
from otus_fastsim.truth import embed                                  # noqa: E402
from otus_fastsim.truth.rebuild import (                              # noqa: E402
    MASSES, kin_from_muons, pair_observables_from_muons, rebuild_at_mass_4vec,
)

DATA_DIR = r"D:/otus_program_data/dimuon_anchor/datasets/dimuon_pairs_v1"
N_SHARDS = 19
U4_JSON = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify", "T8a", "U4_anchor_fits.json")
ANCHOR_V2_DIR = os.path.join(r"D:\otus_program_data\otus_fastsim\anchors")
Z_PRIOR = os.path.join(r"D:\otus_program_data\otus_fastsim\priors", "fsr_v2", "z_fsr_v2.npz")
OUT_ROOT = os.path.join(r"D:\otus_program_data\otus_fastsim\truth", "embed_v1")
TMP_ROOT = os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t8a_r_v6", "sb_bins")

REGIONS = ("jpsi", "psi2s", "ups1s", "z")
ONIA_REGIONS = ("jpsi", "psi2s", "ups1s")
SEED_BASE_DEFAULT = 20261108

#: source identifier bytes: int16 shard, int32 row, int64 event_id (little endian)
ID_DTYPE = np.dtype([("shard", "<i2"), ("row", "<i4"), ("event_id", "<i8")])
ID_BYTES = ID_DTYPE.itemsize

#: per-pair record used in memory and in the sideband spill files
REC = np.dtype([
    ("pt1", "<f4"), ("eta1", "<f4"), ("phi1", "<f4"),
    ("pt2", "<f4"), ("eta2", "<f4"), ("phi2", "<f4"),
    ("q1", "i1"), ("q2", "i1"),
    ("shard", "<i2"), ("row", "<i4"), ("event_id", "<i8"),
    ("w0", "<u8"), ("w1", "<u8"),
])


def _rel(path):
    # M4 fix 7 (2026-12-08): relative to the workspace when inside it, else the absolute path (the embed files are
    # on D:); it was relative to the old project root, which M4 split by type
    p = os.path.normpath(os.path.abspath(path))
    try:
        r = os.path.relpath(p, r"C:\Users\AhrixMarin\Desktop\otus_program")
    except ValueError:
        return p.replace(os.sep, "/")
    return (p if r.startswith("..") else r).replace(os.sep, "/")


def _grid_region(region):
    return "z" if region == "z" else "onia"


def _cells(region):
    """[(label, flat cell index)] in ascending flat-cell order."""
    out = []
    for ieta, ipt in cellgrid.cells_for(_grid_region(region)):
        out.append((cellgrid.cell_label(ieta, ipt), cellgrid.cell_index(ieta, ipt)))
    return sorted(out, key=lambda t: t[1])


def _spec_dict(spec):
    peak, side = spec.window_widths()
    return {
        "peak_n_sigma": spec.peak_n_sigma,
        "sb_in_sigma": spec.sb_in_sigma,
        "sb_out_sigma": spec.sb_out_sigma,
        "sides": spec.sides,
        "subtract_sideband": bool(spec.subtract_sideband),
        "fixed_peak_gev": list(spec.fixed_peak) if spec.fixed_peak else None,
        "peak_width_sigma_units": peak,
        "sideband_width_sigma_units": side,
        "sideband_weight_w": spec.sideband_weight(),
    }


def _window_gev(spec, mass, sigma):
    if spec.fixed_peak is not None:
        lo, hi = spec.fixed_peak
        return {"peak": [float(lo), float(hi)], "sideband": []}
    sb = [[mass - spec.sb_out_sigma * sigma, mass - spec.sb_in_sigma * sigma]]
    if spec.sides == "both":
        sb.append([mass + spec.sb_in_sigma * sigma, mass + spec.sb_out_sigma * sigma])
    return {
        "peak": [mass - spec.peak_n_sigma * sigma, mass + spec.peak_n_sigma * sigma],
        "sideband": sb,
    }


# --------------------------------------------------------------------------- #
# sigma tables
# --------------------------------------------------------------------------- #
def sigma_from_u4_ups1s():
    """Upsilon(1S) per-cell sigma (GeV) from the U4 anchor fits."""
    with open(U4_JSON, encoding="utf-8") as fh:
        d = json.load(fh)
    recs = d["cells"]["ups1s"]
    sigma, blocked = {}, {}
    for lab in sorted(recs):
        rec = recs[lab]
        nom = rec.get("nominal") or {}
        params = nom.get("params") or {}
        errs = nom.get("errors") or {}
        s = params.get("sigma_1S")
        e = errs.get("sigma_1S")
        bounds = ",".join(str(b) for b in (rec.get("at_bound") or []))
        if s is None:
            blocked[lab] = "missing sigma_1S"
            continue
        s = float(s)
        e = float("nan") if e is None else float(e)
        if not np.isfinite(s):
            blocked[lab] = "sigma_1S not finite"
        elif not np.isfinite(e):
            blocked[lab] = "sigma_1S error is NaN (unconstrained)"
        elif bounds:
            blocked[lab] = "sigma_1S at fit bound: " + bounds
        elif not (0.005 <= s <= 0.5):
            blocked[lab] = "sigma_1S=%.6g GeV outside sanity range [5,500] MeV" % s
        else:
            sigma[lab] = s
    src = {
        "file": _rel(U4_JSON),
        "field": "cells.ups1s[<cell>].nominal.params.sigma_1S",
        "unit_in_file": "GeV",
        "criterion": "finite sigma and finite sigma error, no fit bound, 5 <= sigma <= 500 MeV",
        "usable_cells": len(sigma),
    }
    return sigma, blocked, src


def sigma_from_v2_csv(region):
    """J/psi or psi(2S) per-cell sigma (GeV) from the V2 anchor table."""
    path = os.path.join(ANCHOR_V2_DIR, "anchors_v2_%s.csv" % region)
    if not os.path.exists(path):
        return None, None, None
    with open(path, encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        return None, None, None
    sigma, blocked = {}, {}
    for row in rows:
        lab = (row.get("cell") or "").strip()
        if not lab:
            ieta, ipt = row.get("ieta"), row.get("ipt")
            if ieta is None or ipt is None:
                continue
            lab = cellgrid.cell_label(int(float(ieta)), int(float(ipt)))
        try:
            ipt = int(lab.split("_p")[1])
        except Exception:
            blocked[lab] = "unparsable cell label"
            continue
        if ipt not in (1, 2, 3):
            continue
        def _f(key):
            v = (row.get(key) or "").strip()
            try:
                return float(v)
            except ValueError:
                return float("nan")
        sm, se = _f("sigma_MeV"), _f("sigma_err_MeV")
        conv = (row.get("converged") or "").strip().lower() in ("1", "true", "yes", "y")
        bound = (row.get("at_bound") or "").strip()
        if not conv:
            blocked[lab] = "fit did not converge"
        elif not np.isfinite(sm):
            blocked[lab] = "sigma_MeV not finite"
        elif not np.isfinite(se):
            blocked[lab] = "sigma_err_MeV is NaN (unconstrained)"
        elif bound:
            blocked[lab] = "sigma at fit bound: " + bound
        elif not (1.0 <= sm <= 500.0):
            blocked[lab] = "sigma_MeV=%.4g outside sanity range [1,500] MeV" % sm
        else:
            sigma[lab] = sm / 1000.0
    src = {
        "file": _rel(path),
        "field": "sigma_MeV (divided by 1000 to GeV here)",
        "unit_in_file": "MeV",
        "criterion": "converged, finite sigma and sigma error, no fit bound, 1 <= sigma <= 500 MeV",
        "usable_cells": len(sigma),
    }
    return sigma, blocked, src


def load_sigma(region):
    if region == "z":
        return {}, {}, {
            "file": None,
            "field": None,
            "unit_in_file": None,
            "criterion": "Z uses the fixed peak windows 81-101 GeV (variation 86-96 GeV); no sigma",
            "usable_cells": len(_cells("z")),
        }
    if region == "ups1s":
        return sigma_from_u4_ups1s()
    return sigma_from_v2_csv(region)


# --------------------------------------------------------------------------- #
# hashing of the source identifier
# --------------------------------------------------------------------------- #
def pair_hash_words(shard, rows, event_id):
    """sha256 of the 14-byte identifier, first 16 digest bytes as big-endian u64."""
    rows = np.asarray(rows, dtype=np.int64)
    n = int(rows.size)
    buf = np.empty(n, dtype=ID_DTYPE)
    buf["shard"] = np.int16(shard)
    buf["row"] = rows.astype(np.int32)
    buf["event_id"] = np.asarray(event_id, dtype=np.int64)
    raw = buf.tobytes()
    digests = b"".join(
        hashlib.sha256(raw[i * ID_BYTES:(i + 1) * ID_BYTES]).digest() for i in range(n)
    )
    words = np.frombuffer(digests, dtype=">u8").reshape(n, 4)
    return (np.ascontiguousarray(words[:, 0]).astype(np.uint64),
            np.ascontiguousarray(words[:, 1]).astype(np.uint64))


# --------------------------------------------------------------------------- #
# record helpers
# --------------------------------------------------------------------------- #
def make_records(shard, hidx, pos, d, w0, w1):
    gi = hidx[pos]
    rec = np.empty(gi.size, dtype=REC)
    rec["pt1"] = d["pt1"][gi]
    rec["eta1"] = d["eta1"][gi]
    rec["phi1"] = d["phi1"][gi]
    rec["pt2"] = d["pt2"][gi]
    rec["eta2"] = d["eta2"][gi]
    rec["phi2"] = d["phi2"][gi]
    rec["q1"] = d["q1"][gi]
    rec["q2"] = d["q2"][gi]
    rec["shard"] = np.int16(shard)
    rec["row"] = gi.astype(np.int32)
    rec["event_id"] = d["event_id"][gi]
    rec["w0"] = w0[pos]
    rec["w1"] = w1[pos]
    return rec


def sort_key(rec):
    return np.lexsort((rec["row"], rec["shard"], rec["w1"], rec["w0"]))


def trim_peak(rec, n_max):
    if rec.size <= n_max:
        return rec
    return rec[sort_key(rec)[:n_max]]


class PeakBuf:
    """Capped accumulator of peak records for one (variant, cell)."""

    def __init__(self, n_max, compact_at=1.25):
        self.n_max = int(n_max)
        self.limit = int(self.n_max * float(compact_at))
        self.parts = []
        self.size = 0

    def add(self, rec):
        if rec.size == 0:
            return
        self.parts.append(rec)
        self.size += int(rec.size)
        if self.size > self.limit:
            self._compact()

    def _compact(self):
        arr = self.get()
        self.parts = [arr]
        self.size = int(arr.size)

    def get(self):
        if not self.parts:
            return np.empty(0, dtype=REC)
        arr = self.parts[0] if len(self.parts) == 1 else np.concatenate(self.parts)
        self.parts = []
        self.size = 0
        if arr.size > self.n_max:
            arr = trim_peak(arr, self.n_max)
        self.parts = [arr]
        self.size = int(arr.size)
        return arr


def load_z_line_shape(path):
    """Inverse-CDF table of the Z truth mass from the U3 line-shape prior."""
    with np.load(path) as d:
        m = np.asarray(d["onia_m"], dtype=np.float64)
        w = np.asarray(d["weight"], dtype=np.float64)
    if m.size != w.size or m.size == 0:
        raise RuntimeError("bad z line-shape table in %s" % path)
    order = np.argsort(m, kind="stable")
    m = m[order]
    w = w[order]
    cdf = np.concatenate(([0.0], np.cumsum(np.maximum(w, 0.0))))
    if not np.isfinite(cdf[-1]) or cdf[-1] <= 0.0:
        raise RuntimeError("non-positive total line-shape weight")
    cdf = np.clip(cdf / cdf[-1], 0.0, 1.0)
    cdf[-1] = 1.0
    return {
        "mass": m,
        "cdf": cdf,
        "n": int(m.size),
        "mass_min": float(m[0]),
        "mass_max": float(m[-1]),
        "file": _rel(path),
    }


def sample_z_masses(table, n, seed_start):
    """Truth mass per stored pair: u = default_rng(seed_start + i).random(), m = CDF^-1(u)."""
    n = int(n)
    if n == 0:
        return np.empty(0, dtype=np.float64)
    u = np.empty(n, dtype=np.float64)
    for i in range(n):
        u[i] = np.random.default_rng(int(seed_start) + i).random()
    return np.interp(u, table["cdf"][:-1], table["mass"],
                     left=table["mass"][0], right=table["mass"][-1])


def _reason_code(msg):
    """Machine-readable code for a blocked-cell reason string."""
    m = str(msg).lower()
    if "nan" in m or "unconstrained" in m:
        return "unconstrained_sigma"
    if "not finite" in m:
        return "sigma_not_finite"
    if "bound" in m:
        return "sigma_at_bound"
    if "outside sanity" in m:
        return "sigma_out_of_range"
    if "converge" in m:
        return "fit_not_converged"
    if "missing" in m:
        return "missing_sigma"
    if "unparsable" in m:
        return "bad_cell_label"
    return "other"


SOURCE_ID = {
    "fields": ["shard int16", "row int32 (0-based row number inside the shard)",
               "event_id int64"],
    "byte_encoding": "little endian <hiq = 14 bytes per pair",
    "hash": "sha256 over the 14 bytes; ordering key = digest read as a 256-bit "
            "big-endian integer, represented by its first 16 bytes as two "
            "big-endian uint64 words (most significant first)",
    "ordering": "ascending digest within one cell; the first max_peak_pairs pairs are kept",
    "tie_break": "ties in the first 128 digest bits are broken by (shard, row) ascending; "
                 "no two kept identifiers share the full 256-bit digest",
}


def build_region(region, variants, max_pairs, shard_ids, seed_base,
                 out_root, tmp_root):
    """Build and store the embedded-truth sample of one resonance."""
    t_start = time.time()
    cells = _cells(region)
    sigma, blocked, sigma_src = load_sigma(region)
    if sigma is None:
        reason = ("V2 anchor table work/anchors/anchors_v2_%s.csv does not exist yet "
                  "(teammate fsr-gen task-4); V6 cannot define the per-cell windows" % region)
        return {"status": "blocked", "reason": reason,
                "reason_code": "missing_v2_sigma_table",
                "blocked_cells": {lab: {"reason_code": "missing_v2_sigma_table",
                                        "reason": "no V2 sigma table for the resonance"}
                                  for lab, _ in cells}}

    usable = [(lab, c) for lab, c in cells if (region == "z" or lab in sigma)]
    skipped = [(lab, c) for lab, c in cells if not (region == "z" or lab in sigma)]
    if not usable:
        return {"status": "blocked",
                "reason": "no usable per-cell sigma for any cell",
                "reason_code": "no_usable_sigma",
                "blocked_cells": {lab: {"reason_code": _reason_code(blocked.get(lab, "missing sigma")),
                                        "reason": blocked.get(lab, "missing sigma")}
                                  for lab, _ in cells}}

    region_dir = os.path.join(out_root, region)
    os.makedirs(region_dir, exist_ok=True)
    mass = float(MASSES[region])
    specs = {"nominal": embed.SPECS[region], "variation": embed.VARIANT_SPECS[region]}
    ztab = load_z_line_shape(Z_PRIOR) if region == "z" else None
    region_idx = np.array([c for _, c in cells], dtype=np.int64)
    skipped_idx = np.array([c for _, c in skipped], dtype=np.int64)
    cell_pairs = {lab: 0 for lab, _ in usable}
    skipped_pairs = {lab: 0 for lab, _ in skipped}

    peak_total = {(v, lab): 0 for v in variants for lab, _ in usable}
    sb_total = {(v, lab): 0 for v in variants for lab, _ in usable}
    mbuf = {(v, lab): PeakBuf(max_pairs) for v in variants for lab, _ in usable}

    def sb_path(v, lab):
        return os.path.join(tmp_root, region, v, lab + ".bin")

    handles = {}
    stats = {"n_pairs": 0, "n_valid": 0, "n_out_of_grid": 0,
             "n_in_region_cells": 0, "n_in_skipped_cells": 0}

    for shard in shard_ids:
        t_shard = time.time()
        path = os.path.join(DATA_DIR, "part-%04d.npz" % int(shard))
        d = np.load(path)
        a = cellgrid.assign(d["pt1"], d["eta1"], d["pt2"], d["eta2"],
                            apply_muon_selection=True)
        valid = a["valid"]
        cell = a["cell"]
        n = int(cell.size)
        nvalid = int(np.count_nonzero(valid))
        stats["n_pairs"] += n
        stats["n_valid"] += nvalid
        stats["n_out_of_grid"] += n - nvalid
        in_reg = valid & np.isin(cell, region_idx)
        stats["n_in_region_cells"] += int(np.count_nonzero(in_reg))
        for lab, c in skipped:
            n_sk = int(np.count_nonzero(cell == c))
            skipped_pairs[lab] += n_sk
            stats["n_in_skipped_cells"] += n_sk
        hidx = np.flatnonzero(in_reg)
        if hidx.size:
            w0, w1 = pair_hash_words(shard, hidx, d["event_id"][hidx])
            cell_r = cell[hidx]
            m = np.asarray(d["m"], dtype=np.float64)[hidx]
            for lab, c in usable:
                pos = np.flatnonzero(cell_r == c)
                cell_pairs[lab] += int(pos.size)
                if pos.size == 0:
                    continue
                sig = float(sigma[lab]) if lab in sigma else 0.0
                for v in variants:
                    cl = embed.classify(m[pos], region, sig, variant=v, mass=mass)
                    pk = np.flatnonzero(cl["in_peak"])
                    if pk.size:
                        peak_total[(v, lab)] += int(pk.size)
                        mbuf[(v, lab)].add(
                            make_records(shard, hidx, pos[pk], d, w0, w1))
                    sbm = np.flatnonzero(cl["in_sideband"])
                    if sbm.size:
                        sb_total[(v, lab)] += int(sbm.size)
                        rec = make_records(shard, hidx, pos[sbm], d, w0, w1)
                        key = (v, lab)
                        fh = handles.get(key)
                        if fh is None:
                            sp = sb_path(v, lab)
                            os.makedirs(os.path.dirname(sp), exist_ok=True)
                            fh = open(sp, "wb")
                            handles[key] = fh
                        fh.write(rec.tobytes())
        del d, a, cell, valid
        print("  shard %02d  n=%d  valid=%d  in_region=%d  %.1fs"
              % (int(shard), n, nvalid, int(hidx.size), time.time() - t_shard))
    for fh in handles.values():
        fh.close()

    cells_manifest = {}
    totals = {v: {"peak_total": 0, "peak_kept": 0, "sideband_total": 0,
                  "sideband_weight_w": float(specs[v].sideband_weight()),
                  "sum_w": 0.0, "sum_w2": 0.0} for v in variants}
    ord_off = {v: 0 for v in variants}

    for lab, c in usable:
        entry = {"cell_index": int(c),
                 "sigma_gev": (float(sigma[lab]) if lab in sigma else None),
                 "n_pairs_in_cell": int(cell_pairs[lab])}
        for v in variants:
            spec = specs[v]
            peak = mbuf[(v, lab)].get()
            ptot = int(peak_total[(v, lab)])
            kept = int(peak.size)
            sbtot = int(sb_total[(v, lab)])
            sp = sb_path(v, lab)
            if sbtot:
                sb = np.fromfile(sp, dtype=REC)
                if sb.size != sbtot:
                    raise RuntimeError("sideband spill mismatch for %s/%s: %d vs %d"
                                       % (lab, v, sb.size, sbtot))
            else:
                sb = np.empty(0, dtype=REC)
            scale = embed.scale_sideband_weights(kept, ptot)
            w_sb = float(spec.sideband_weight())
            # stored order: peak block first (weight +1), then sideband block; each
            # block ascending in the source-id sha256, so the layout is deterministic
            peak = peak[sort_key(peak)]
            sb = sb[sort_key(sb)]
            rec = np.concatenate([peak, sb]) if sb.size else peak
            weight = np.empty(rec.size, dtype=np.float64)
            weight[:kept] = 1.0
            if sb.size:
                weight[kept:] = w_sb * scale

            m0 = np.float64(mass)
            if region == "z":
                m0 = sample_z_masses(ztab, rec.size, int(seed_base) + ord_off[v])
                ord_off[v] += int(rec.size)
            mu1, mu2 = rebuild_at_mass_4vec(
                rec["pt1"].astype(np.float64), rec["eta1"].astype(np.float64),
                rec["phi1"].astype(np.float64), rec["pt2"].astype(np.float64),
                rec["eta2"].astype(np.float64), rec["phi2"].astype(np.float64), m0)
            k1 = kin_from_muons(mu1)
            k2 = kin_from_muons(mu2)
            if rec.size:
                m_built = pair_observables_from_muons(mu1, mu2)["m"]
                dev = float(np.max(np.abs(m_built - np.asarray(m0) * np.ones(rec.size))))
            else:
                dev = 0.0

            payload = {
                "cell": np.full(rec.size, int(c), dtype=np.int16),
                "weight": weight,
                "pt1": k1["pt"].astype(np.float32),
                "eta1": k1["eta"].astype(np.float32),
                "phi1": k1["phi"].astype(np.float32),
                "pt2": k2["pt"].astype(np.float32),
                "eta2": k2["eta"].astype(np.float32),
                "phi2": k2["phi"].astype(np.float32),
                "q1": np.asarray(rec["q1"], dtype=np.int8),
                "q2": np.asarray(rec["q2"], dtype=np.int8),
                "shard": np.asarray(rec["shard"], dtype=np.int16),
                "row": np.asarray(rec["row"], dtype=np.int32),
                "event_id": np.asarray(rec["event_id"], dtype=np.int64),
            }
            if region == "z":
                payload["m0"] = np.asarray(m0, dtype=np.float32)
            outpath = os.path.join(region_dir, "%s__%s.npz" % (lab, v))
            np.savez(outpath, **payload)

            sw = float(weight.sum())
            sw2 = float(np.square(weight).sum())
            n_eff = (sw * sw / sw2) if sw2 > 0.0 else 0.0
            entry[v] = {
                "peak_total": ptot,
                "peak_kept": kept,
                "sideband_total": sbtot,
                "peak_scale": scale,
                "sideband_weight_applied": (w_sb * scale if sb.size else 0.0),
                "sum_w": sw,
                "sum_w2": sw2,
                "n_eff": n_eff,
                "n_pairs_stored": int(rec.size),
                "n_pairs_outside_windows": int(cell_pairs[lab] - ptot - sbtot),
                "window_gev": _window_gev(spec, mass, (float(sigma[lab]) if lab in sigma else 0.0)),
                "file": _rel(outpath),
                "file_bytes": int(os.path.getsize(outpath)),
                "rebuild_mass_dev_gev": dev,
            }
            totals[v]["peak_total"] += ptot
            totals[v]["peak_kept"] += kept
            totals[v]["sideband_total"] += sbtot
            totals[v]["sum_w"] += sw
            totals[v]["sum_w2"] += sw2
            print("  %-7s %-8s peak %8d/%-8d sb %7d  sum_w %10.1f  dev %.2e"
                  % (v, lab, kept, ptot, sbtot, sw, dev))
        cells_manifest[lab] = entry

    for v in variants:
        tot = totals[v]
        sw, sw2 = tot["sum_w"], tot["sum_w2"]
        tot["n_eff"] = (sw * sw / sw2) if sw2 > 0.0 else 0.0
        tot["sideband_weight_applied"] = (tot["sideband_weight_w"]
                                          * (tot["peak_kept"] / tot["peak_total"]
                                             if tot["peak_total"] else 0.0))
        tot["n_pairs_in_usable_cells"] = int(sum(cell_pairs.values()))
        tot["n_pairs_outside_windows"] = (tot["n_pairs_in_usable_cells"]
                                         - tot["peak_total"] - tot["sideband_total"])

    manifest = {
        "task": "T8a-r V6 (U5 embedded truth, new source identifier)",
        "region": region,
        "status": "ok",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mass_pdg_gev": mass,
        "variants": list(variants),
        "variant_windows": {v: _spec_dict(specs[v]) for v in variants},
        "max_peak_pairs": int(max_pairs),
        "sigma_source": sigma_src,
        "sigma_gev": {lab: float(sigma[lab]) for lab, _ in usable if lab in sigma},
        "blocked_cells": {lab: {"reason_code": _reason_code(blocked[lab]),
                                "reason": blocked[lab],
                                "n_pairs_in_cell": int(skipped_pairs[lab])}
                          for lab, _ in skipped if lab in blocked},
        "skipped_cells": [lab for lab, _ in skipped],
        "skipped_cell_pair_counts": {lab: int(skipped_pairs[lab]) for lab, _ in skipped},
        "cells_usable": len(usable),
        "cells_total": len(cells),
        "n_pairs_in_usable_cells": int(sum(cell_pairs.values())),
        "n_pairs_dropped_in_skipped_cells": int(stats["n_in_skipped_cells"]),
        "source_id": SOURCE_ID,
        "grid": dict(cellgrid.describe_grid(), region=_grid_region(region),
                     cells=[lab for lab, _ in cells]),
        "muon_selection": {"apply_muon_selection": True,
                           "rule": "each muon pt > 3.5 GeV and |eta| < 2.4; "
                                   "out-of-grid pairs are dropped, never clipped"},
        "shards": [int(s) for s in shard_ids],
        "n_pairs_scanned": int(stats["n_pairs"]),
        "n_pairs_valid_grid": int(stats["n_valid"]),
        "n_pairs_out_of_grid": int(stats["n_out_of_grid"]),
        "n_pairs_in_region_cells": int(stats["n_in_region_cells"]),
        "seed_base": int(seed_base),
        "z_mass_sampling": (None if ztab is None else {
            "file": ztab["file"],
            "field": "onia_m with inverse-CDF sampling from weight",
            "n_table": ztab["n"],
            "mass_range_gev": [ztab["mass_min"], ztab["mass_max"]],
            "scheme": "u_i = numpy.random.default_rng(seed_base + ordinal_i).random(); "
                      "m0_i = CDF^-1(u_i) by numpy.interp on the table CDF",
            "ordinal": "cumulative index of the stored pair inside the variant; cells are "
                       "visited in ascending flat-cell order and pairs inside a cell are "
                       "sorted by ascending source-id sha256, so ordinals are deterministic",
        }),
        "cells": cells_manifest,
        "totals": totals,
        "storage": {
            "root": _rel(region_dir),
            "layout": "<cell_label>__<variant>.npz, one npz per cell and variant",
            "dtype_fields": {
                "cell": "int16", "weight": "float64",
                "pt1": "float32", "eta1": "float32", "phi1": "float32",
                "pt2": "float32", "eta2": "float32", "phi2": "float32",
                "q1": "int8", "q2": "int8",
                "shard": "int16", "row": "int32", "event_id": "int64",
            },
            "z_extra_field": "m0 float32 (Z only: sampled truth mass)",
            "store_order": "peak block first (weight +1) then sideband block; each "
                           "block is ascending in the source-id sha256",
            "kinematics": "rebuilt muons (exactly at m0), pre-FSR",
            "fsr": "no FSR kernel applied in V6; the kernel is applied in V8",
        },
        "wall_s": time.time() - t_start,
    }
    return manifest


def parse_shards(text):
    if text is None or str(text).strip().lower() in ("", "all"):
        return list(range(N_SHARDS))
    out = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return sorted(set(out))


def write_json(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, indent=2, ensure_ascii=False)
        fh.write("\n")


def main(argv=None):
    ap = argparse.ArgumentParser(description="T8a-r V6 embedded-truth builder (U5)")
    ap.add_argument("--regions", default="ups1s,z",
                    help="comma separated subset of %s" % (",".join(REGIONS),))
    ap.add_argument("--variants", default="nominal,variation")
    ap.add_argument("--max-pairs", type=int, default=1000000)
    ap.add_argument("--shards", default="all")
    ap.add_argument("--seed-base", type=int, default=SEED_BASE_DEFAULT)
    ap.add_argument("--out-root", default=OUT_ROOT)
    ap.add_argument("--tmp-root", default=TMP_ROOT)
    args = ap.parse_args(argv)

    regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    variants = [v.strip() for v in args.variants.split(",") if v.strip()]
    for r in regions:
        if r not in REGIONS:
            raise SystemExit("unknown region %r" % r)
    for v in variants:
        if v not in ("nominal", "variation"):
            raise SystemExit("unknown variant %r" % v)
    shards = parse_shards(args.shards)
    os.makedirs(args.out_root, exist_ok=True)

    for region in regions:
        print("=== region %s ===" % region)
        man = build_region(region, variants, args.max_pairs, shards,
                           args.seed_base, args.out_root, args.tmp_root)
        man["task"] = "T8a-r V6 (U5 embedded truth, new source identifier)"
        man["region"] = region
        man["generated_at"] = man.get("generated_at",
                                      datetime.now(timezone.utc).isoformat())
        man["variants"] = list(variants)
        man["shards"] = [int(s) for s in shards]
        man["wall_s"] = man.get("wall_s", 0.0)
        out = os.path.join(args.out_root, "manifest_%s.json" % region)
        write_json(out, man)
        print("  -> %s  status=%s  wall=%.1fs"
              % (_rel(out), man.get("status"), man.get("wall_s", 0.0)))


if __name__ == "__main__":
    main()
