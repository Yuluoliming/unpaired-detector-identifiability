#!/usr/bin/env python
"""Build the small reproducible fixture shipped with the release.

The fixture is a deterministic, uniform random subsample of the full pair
dataset (datasets/dimuon_pairs_v1) restricted to the three mass windows that
the anchor fit uses.  It lets a reader run the whole pipeline end to end in a
few minutes without downloading the 3.7 GB deposit.

Conventions (identical to the full dataset, see data/schema.md)
---------------------------------------------------------------
Masses and transverse momenta are in GeV, angles in radians, azimuth in
(-pi, pi].  Both muons satisfy pT > 3.5 GeV and |eta| < 2.4 and every pair is
opposite sign (q1 * q2 < 0); m is the invariant mass of the pair.

Windows
-------
The windows are the anchor fit windows of measure_anchor.py (jpsi
2.60-3.55 GeV, psi(2S) 3.50-4.05 GeV, Upsilon(1S) 9.10-9.86 GeV) padded with
the sidebands the Gaussian-plus-quadratic fit needs, and packed into three
DISJOINT intervals so that no pair is stored twice:

    jpsi        [2.55, 3.55) GeV
    psi(2S)     [3.55, 4.10) GeV
    Upsilon(1S) [9.00, 9.92) GeV

The psi(2S) sample therefore loses the 3.50-3.55 GeV edge of its fit window
(the first 5 percent of the 3.50-4.05 range); the fit still converges there,
which the release build verifies.

Determinism
-----------
One --seed drives one numpy.random.Generator per window, and the events are
drawn without replacement from the mass-ordered event list of the full
dataset.  Re-running on the same deposit with the same seed and the same
quotas reproduces the shipped bytes exactly.

Usage (from the repository root)
--------------------------------
    python scripts/make_fixture.py --source data/zenodo/datasets/dimuon_pairs_v1
    python scripts/make_fixture.py --out data/fixture --seed 20261105
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2",
        "m", "pt", "y", "phi", "deta", "dphi", "nMuon", "event_id")

WINDOWS = (
    ("jpsi", 2.55, 3.50, 150000),
    ("psi2s", 3.50, 4.10, 80000),
    ("ups1s", 9.00, 9.92, 120000),
)


def repo_data_dir() -> Path:
    """Resolve the data directory without requiring the package to be installed."""
    try:  # released layout: the package provides the single source of truth
        from dimuon_anchor.paths import DATA  # noqa: PLC0415
        return Path(DATA)
    except Exception:  # pragma: no cover - only when the package is absent
        return Path(r"D:\otus_program_data\dimuon_anchor\data") / "zenodo"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Create the deterministic release fixture from the full pair dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default=None,
                   help="directory holding the full part-*.npz shards "
                        "(default: <DATA>/datasets/dimuon_pairs_v1)")
    p.add_argument("--out", default=None,
                   help="output directory for the fixture shard and manifest.json "
                        "(default: <DATA>/fixture)")
    p.add_argument("--seed", type=int, default=20261105,
                   help="master random seed; the drawn events are a deterministic "
                        "function of (deposit, seed, quotas)")
    p.add_argument("--n-jpsi", type=int, default=WINDOWS[0][3],
                   help="pairs to draw from the J/psi window")
    p.add_argument("--n-psi2s", type=int, default=WINDOWS[1][3],
                   help="pairs to draw from the psi(2S) window")
    p.add_argument("--n-ups1s", type=int, default=WINDOWS[2][3],
                   help="pairs to draw from the Upsilon(1S) window")
    p.add_argument("--max-bytes", type=int, default=20 * 1024 * 1024,
                   help="fail (writes nothing) if the shard would exceed this size")
    return p.parse_args(argv)


def shard_files(source: Path):
    files = sorted(source.glob("part-*.npz"))
    if not files:
        raise SystemExit(f"no part-*.npz shards under {source}")
    return files


def count_windows(files):
    """First pass: pairs per window in the whole dataset, and per shard."""
    counts = {name: 0 for name, *_ in WINDOWS}
    per_shard = []
    for path in files:
        with np.load(path) as z:
            m = z["m"]
            row = {}
            for name, lo, hi, _quota in WINDOWS:
                row[name] = int(np.count_nonzero((m >= lo) & (m < hi)))
                counts[name] += row[name]
        per_shard.append(row)
    return counts, per_shard


def draw(counts, quotas, seed):
    """Global indices drawn without replacement, one independent stream per window."""
    picks = {}
    for i, (name, _lo, _hi, _default) in enumerate(WINDOWS):
        total = counts[name]
        k = min(quotas[name], total)
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        picks[name] = np.sort(rng.choice(total, size=k, replace=False))
    return picks


def main(argv=None) -> int:
    args = parse_args(argv)
    data_dir = repo_data_dir()
    source = Path(args.source) if args.source else data_dir / "datasets" / "dimuon_pairs_v1"
    out_dir = Path(args.out) if args.out else data_dir / "fixture"
    if not source.is_dir():
        raise SystemExit(f"source dataset not found: {source}")

    quotas = {"jpsi": args.n_jpsi, "psi2s": args.n_psi2s, "ups1s": args.n_ups1s}
    files = shard_files(source)
    counts, per_shard = count_windows(files)
    for name, lo, hi, _default in WINDOWS:
        print(f"{name:6s} [{lo:.2f}, {hi:.2f}) GeV: {counts[name]:9d} available, "
              f"{min(quotas[name], counts[name]):9d} to draw")

    picks = draw(counts, quotas, args.seed)

    # Map each window's global ranks onto row positions inside each shard.
    # ranks are counted over the window's own event list in shard order, so the
    # position of rank r in a shard is pos[r - first_rank_of_that_shard].
    running = {name: 0 for name, *_ in WINDOWS}
    parts = {name: [] for name, *_ in WINDOWS}
    for path, row in zip(files, per_shard):
        with np.load(path) as z:
            m = z["m"]
            for name, lo_w, hi_w, _default in WINDOWS:
                first = running[name]
                last = first + row[name]
                g = picks[name]
                rank = g[(g >= first) & (g < last)] - first
                if rank.size:
                    pos = np.flatnonzero((m >= lo_w) & (m < hi_w))
                    parts[name].append({k: z[k][pos[rank]] for k in KEYS})
                running[name] = last

    chunks = []
    per_window = {}
    for name, lo, hi, _default in WINDOWS:
        arrays = parts[name]
        if arrays:
            merged = {k: np.concatenate([a[k] for a in arrays]) for k in KEYS}
        else:
            merged = {k: np.empty(0, dtype=np.float32) for k in KEYS}
        per_window[name] = {"m_lo": lo, "m_hi": hi, "n_pairs": int(merged["m"].size)}
        chunks.append(merged)

    total = sum(c["m"].size for c in chunks)
    out = {}
    for k in KEYS:
        dtype = np.dtype("float32")
        for c in chunks:
            if c[k].size:
                dtype = c[k].dtype
                break
        out[k] = np.concatenate([c[k].astype(dtype, copy=False) for c in chunks])

    out_dir.mkdir(parents=True, exist_ok=True)
    shard = out_dir / "part-0000.npz"
    np.savez_compressed(shard, **out)
    size = shard.stat().st_size
    if size > args.max_bytes:
        shard.unlink()
        raise SystemExit(f"fixture is {size / 1e6:.2f} MB, over the "
                         f"{args.max_bytes / 1e6:.2f} MB budget; lower --n-* and re-run")

    n_events = int(np.unique(out["event_id"]).size)
    manifest = {
        "name": "dimuon_pairs_fixture_v1",
        "description": "Deterministic random subsample of datasets/dimuon_pairs_v1 "
                       "covering the J/psi, psi(2S) and Upsilon(1S) windows; for "
                       "pipeline smoke tests and tutorials, not for physics results.",
        "generator": "scripts/make_fixture.py",
        "seed": args.seed,
        "source_dataset": "datasets/dimuon_pairs_v1 (Zenodo deposit, DOI TBD)",
        "source_selection": {
            "muon_pt_min_GeV": 3.5,
            "muon_abs_eta_max": 2.4,
            "opposite_sign": True,
            "common_vertex": True,
        },
        "windows": per_window,
        "n_pairs": int(total),
        "n_events": n_events,
        "n_shards": 1,
        "schema": {"keys": list(KEYS), "units": "GeV and radians",
                   "same_as_full_dataset": True},
        "files": [{"name": shard.name, "bytes": int(size), "n_pairs": int(total)}],
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n",
                                           encoding="utf-8")

    print(f"wrote {shard}  {size / 1e6:.2f} MB  {total} pairs  {n_events} events")
    for name, *_ in WINDOWS:
        print(f"  {name:6s} {per_window[name]['n_pairs']:8d} pairs")
    print(f"wrote {out_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())