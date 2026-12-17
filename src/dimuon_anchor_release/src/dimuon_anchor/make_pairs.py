"""Build the pair-level dimuon dataset from the CMS DoubleMu ROOT file.

Streams the whole file in chunks, forms opposite-sign dimuon pairs, and writes
compressed npz shards plus a manifest. Source data is never modified.

Usage:
  python code/make_pairs.py [--max-events N] [--shard-size 5000000] [--out work/datasets/dimuon_pairs_v1]
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from dimuon_anchor.paths import NANOAOD, DATA, REPO_ROOT as ROOT

SRC = NANOAOD

COLS = (
    "pt1", "eta1", "phi1", "q1",
    "pt2", "eta2", "phi2", "q2",
    "m", "pt", "y", "phi", "deta", "dphi",
    "nMuon", "event_id",
)

PT_MIN = 3.5
ETA_MAX = 2.4


def wrap(d):
    return (d + np.pi) % (2 * np.pi) - np.pi


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-events", type=int, default=0)
    ap.add_argument("--chunk", type=int, default=1_000_000)
    ap.add_argument("--shard-size", type=int, default=4_000_000)
    ap.add_argument("--out", default=str(DATA / "datasets" / "dimuon_pairs_v1"))
    ap.add_argument("--sign", choices=("os", "ss"), default="os",
                    help="os = opposite sign (the physics pairs); ss = same sign, "
                         "which is the data-driven handle on the combinatorial background")
    args = ap.parse_args()

    if not SRC.is_file():
        raise SystemExit(
            "Raw CMS NanoAOD file not found: %s\n"
            "Set DIMUON_ANCHOR_NANOAOD to the Run2012BC_DoubleMuParked_Muons.root "
            "file, or place it under data/ in the project root." % SRC
        )

    outdir = Path(args.out)
    outdir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    buf: dict[str, list[np.ndarray]] = {c: [] for c in COLS}
    buffered = 0
    shard_idx = 0
    manifest = {
        "source": str(SRC.relative_to(ROOT)) if SRC.is_relative_to(ROOT) else SRC.name,
        "selection": {
            "nMuon_min": 2, "muon_pt_min": PT_MIN, "muon_abs_eta_max": ETA_MAX,
            "opposite_sign": args.sign == "os",
        "sign_selection": args.sign,
        },
        "shards": [],
    }
    n_events = 0
    n_pairs_total = 0
    n_pairs_rejected_sel = 0

    def flush() -> None:
        nonlocal buffered, shard_idx
        if buffered == 0:
            return
        name = f"part-{shard_idx:04d}.npz"
        path = outdir / name
        arrays = {}
        for c in COLS:
            arr = np.concatenate(buf[c])
            arrays[c] = arr
            buf[c] = []
        np.savez_compressed(path, **arrays)
        manifest["shards"].append({"file": name, "n_pairs": int(buffered),
                                   "size_mb": round(path.stat().st_size / 1e6, 2)})
        print(f"  [shard {shard_idx:04d}] {buffered:,} pairs -> {name} "
              f"({path.stat().st_size/1e6:.1f} MB)  t={time.time()-t0:.0f}s", flush=True)
        shard_idx += 1
        buffered = 0

    with uproot.open(SRC) as f:
        tree = f["Events"]
        for arr in tree.iterate(
            ["nMuon", "Muon_pt", "Muon_eta", "Muon_phi", "Muon_mass", "Muon_charge"],
            step_size=args.chunk,
            entry_stop=(args.max_events or None),
            library="ak",
        ):
            n = np.asarray(arr["nMuon"], dtype=np.int64)
            base_id = n_events
            n_events += len(n)
            ev_idx = np.repeat(np.arange(len(n), dtype=np.int64), n)
            pt = ak.to_numpy(ak.flatten(arr["Muon_pt"], axis=1)).astype(np.float64)
            eta = ak.to_numpy(ak.flatten(arr["Muon_eta"], axis=1)).astype(np.float64)
            phi = ak.to_numpy(ak.flatten(arr["Muon_phi"], axis=1)).astype(np.float64)
            ms = ak.to_numpy(ak.flatten(arr["Muon_mass"], axis=1)).astype(np.float64)
            q = ak.to_numpy(ak.flatten(arr["Muon_charge"], axis=1)).astype(np.int64)
            if len(pt) == 0:
                continue
            keep = (pt > PT_MIN) & (np.abs(eta) < ETA_MAX)
            ev_idx, pt, eta, phi, ms, q = (
                x[keep] for x in (ev_idx, pt, eta, phi, ms, q))
            # total pairs before charge cut (for bookkeeping)
            n_same = np.bincount(ev_idx, minlength=len(n))
            n_pairs_rejected_sel += int((n_same * (n_same - 1) // 2).sum())

            order = np.argsort(ev_idx, kind="stable")
            ev_idx, pt, eta, phi, ms, q = (x[order] for x in (ev_idx, pt, eta, phi, ms, q))
            # four-vectors
            px = pt * np.cos(phi); py = pt * np.sin(phi)
            pz = pt * np.sinh(eta); e = np.sqrt(px*px + py*py + pz*pz + ms*ms)
            starts = np.flatnonzero(np.r_[True, ev_idx[1:] != ev_idx[:-1]])
            counts = np.diff(np.r_[starts, len(ev_idx)])
            for c in range(2, 13):
                evs = starts[counts == c]
                if len(evs) == 0:
                    continue
                for i in range(c):
                    for j in range(i + 1, c):
                        a = evs + i; b = evs + j
                        prod = q[a] * q[b]
                        sign_mask = ((prod < 0) if args.sign == "os"
                                     else (prod > 0))
                        a, b = a[sign_mask], b[sign_mask]
                        if len(a) == 0:
                            continue
                        P = np.stack([px[a]+px[b], py[a]+py[b], pz[a]+pz[b], e[a]+e[b]])
                        m2 = P[3]**2 - P[0]**2 - P[1]**2 - P[2]**2
                        m = np.sqrt(np.clip(m2, 1e-8, None))
                        spt = np.hypot(P[0], P[1])
                        ylab = 0.5 * np.log((P[3] + P[2]) / np.maximum(P[3] - P[2], 1e-12))
                        sphi = np.arctan2(P[1], P[0])
                        buf["pt1"].append(pt[a].astype(np.float32))
                        buf["eta1"].append(eta[a].astype(np.float32))
                        buf["phi1"].append(phi[a].astype(np.float32))
                        buf["q1"].append(q[a].astype(np.int8))
                        buf["pt2"].append(pt[b].astype(np.float32))
                        buf["eta2"].append(eta[b].astype(np.float32))
                        buf["phi2"].append(phi[b].astype(np.float32))
                        buf["q2"].append(q[b].astype(np.int8))
                        buf["m"].append(m)
                        buf["pt"].append(spt.astype(np.float32))
                        buf["y"].append(np.clip(ylab, -10, 10).astype(np.float32))
                        buf["phi"].append(sphi.astype(np.float32))
                        buf["deta"].append((eta[a]-eta[b]).astype(np.float32))
                        buf["dphi"].append(wrap(phi[a]-phi[b]).astype(np.float32))
                        buf["nMuon"].append(n[ev_idx[a]].astype(np.uint16))
                        buf["event_id"].append((base_id + ev_idx[a]).astype(np.int64))
                        buffered += len(m)
                        n_pairs_total += len(m)
                        if buffered >= args.shard_size:
                            flush()
    flush()
    manifest.update({
        "n_events": int(n_events),
        "n_pairs": int(n_pairs_total),
        "n_pairs_in_acceptance_before_os_cut": int(n_pairs_rejected_sel),
        "n_shards": shard_idx,
        "wall_s": round(time.time() - t0, 1),
    })
    (outdir / "manifest.json").write_text(json.dumps(manifest, indent=1), encoding="utf-8")
    print(f"\nDONE events={n_events:,} pairs={n_pairs_total:,} shards={shard_idx} "
          f"wall={time.time()-t0:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
