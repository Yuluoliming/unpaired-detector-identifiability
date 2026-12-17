#!/usr/bin/env python
"""Build the small reproducible fixture shipped with the release.

The fixture is a deterministic, stratified subsample of the full pair dataset
(datasets/dimuon_pairs_v1) that lets a reader run the whole pipeline end to end
in minutes without downloading the 3.7 GB deposit.  It covers the three mass
windows the anchor fit uses.  It is a smoke test: never quote its numbers as
physics results.

Output layout (mirrors the deposit root)
----------------------------------------
    <out>/datasets/dimuon_pairs_v1/part-0000.npz
    <out>/datasets/dimuon_pairs_v1/manifest.json

The shard keeps the exact 16 columns and dtypes of the full dataset, so every
script reads it unchanged through --data-dir.  With the default --out this is
data/fixture/, the directory reproduce.py --fixture stages.

Why the J/psi sample is stratified
----------------------------------
The reproduction chain needs an anchor fit for every one of the 20
(abseta, apt) cells: measure_anchor.py writes a cell only when it holds at
least 5000 pairs in the J/psi window, the Fisher modules keep a cell only when
it holds at least 500 pairs in the +-150 MeV core around the J/psi, and the
trainer needs two cells above its 20000-pair shape-objective gate.  A plain
uniform subsample leaves the 40-200 GeV cells far below those floors, so the
J/psi window is drawn cell by cell: --n-jpsi-cell pairs for each of the 20
cells and --n-jpsi-active pairs for the two active cells (0, 2) and (1, 2),
which are the cells above the shape-objective gate.  The psi(2S) and
Upsilon(1S) windows are drawn cell by cell as well, --n-psi2s-cell and
--n-ups1s-cell pairs for every cell with ipt in 1..3 (apt 5-40 GeV); their
ipt = 0 and ipt = 4 cells stay empty, which is enough for the closure and
figure stages.

Cell definition (pair level, identical to measure_anchor.py)
------------------------------------------------------------
    abseta = 0.5 * (|eta1| + |eta2|)
    apt    = 0.5 * (pt1 + pt2)
    half-open bins, ETA_EDGES = 0.0 0.6 1.2 1.8 2.4
                    PT_EDGES  = 3.5 5.0 8.0 15.0 40.0 200.0

Conventions (identical to the full dataset, see data/schema.md)
---------------------------------------------------------------
Masses and transverse momenta are in GeV, angles in radians, azimuth in
(-pi, pi].  Both muons satisfy pT > 3.5 GeV and |eta| < 2.4 and every pair is
opposite sign (q1 * q2 < 0); m is the invariant mass of the pair.

Storage windows (disjoint, so no pair is stored twice)
-------------------------------------------------------
    jpsi        [2.55, 3.50) GeV
    psi(2S)     [3.50, 4.10) GeV
    Upsilon(1S) [9.00, 9.92) GeV

They are the anchor fit windows padded with the sidebands the
Gaussian-plus-quadratic fit needs.  Because the J/psi sample ends at 3.50 GeV,
the last 50 MeV of its 2.60-3.55 GeV fit range is absent (5 percent of the
range, far above the peak); the fit still converges in every cell, which the
acceptance test proves.  The analysis regions still overlap the way they do in
the full dataset (the psi(2S) region starts at 3.45 GeV and re-uses the
J/psi-sample pairs in [3.45, 3.50)).

Sampling algorithm (deterministic)
----------------------------------
1. count pass: over sorted(part-*.npz), per storage window and cell, count the
   available pairs N[w, ie, ip] and the per-shard 4x5 counts; for the J/psi
   window also count the pairs in the fisher window [2.946, 3.246) per cell.
2. draw pass: for each window w in ("jpsi", "psi2s", "ups1s") and each target
   cell (ie, ip) in row-major order, draw without replacement

       rng    = numpy.random.default_rng(
                    numpy.random.SeedSequence([seed, w_index, ie, ip]))
       ranks  = numpy.sort(rng.choice(N[w, ie, ip], size=target, replace=False))

   where ranks are global row ranks inside that window's cell list, counted in
   shard order.
3. materialize pass: second pass over the same shards; the ranks falling in a
   shard are resolved against the shard's rows and the 16 columns are copied
   once per shard.  Rows are emitted in a fixed order: windows jpsi, psi2s,
   ups1s; inside a window cells row-major; inside a cell source order (shard
   index, row index).
4. post-conditions: the assembled arrays are recounted and the hard pipeline
   gates are checked before anything is written; a short per-cell table is
   printed and the run exits non-zero naming the first failing cell.

Because numpy stores a fixed zip timestamp, the shard bytes are a function of
(deposit, seed, quotas) alone.  Re-running on the same deposit reproduces the
shipped bytes exactly.

Usage (from the repository root)
--------------------------------
    python scripts/make_fixture.py --source data/zenodo/datasets/dimuon_pairs_v1
    python scripts/make_fixture.py --out data/fixture --seed 20261105

The acceptance test (docs 08_fixture) stages the fixture and runs
scripts/02_fit_anchors.py then scripts/05_fisher.py; every one of the 20 cells
must appear in anchoring/summary.json and analytic_jacobian.json.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

KEYS = ("pt1", "eta1", "phi1", "q1", "pt2", "eta2", "phi2", "q2",
        "m", "pt", "y", "phi", "deta", "dphi", "nMuon", "event_id")

ETA_EDGES = (0.0, 0.6, 1.2, 1.8, 2.4)
PT_EDGES = (3.5, 5.0, 8.0, 15.0, 40.0, 200.0)
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1
N_CELL = N_ETA * N_PT

# storage windows: name -> (low, high) in GeV; all three are disjoint
WINDOW_NAMES = ("jpsi", "psi2s", "ups1s")
WINDOWS = {
    "jpsi": (2.55, 3.50),
    "psi2s": (3.50, 4.10),
    "ups1s": (9.00, 9.92),
}

# the two cells above the 20000-pair shape-objective gate; both are training
# cells of the delivered model
ACTIVE_CELLS = ((0, 2), (1, 2))

# fisher window: +-150 MeV around M0 (fisher_rank.py)
M0 = 3.096
FISHER_WINDOW = (M0 - 0.15, M0 + 0.15)  # [2.946, 3.246) GeV
FISHER_MIN = 500       # fisher_rank.py keeps a cell only above this
ANCHOR_MIN = 5000      # measure_anchor.py writes a slice only above this
SHAPE_MIN = 20000      # shape_objective.py MIN_WINDOW
PSI2S_TARGET_IP = (1, 2, 3)

DEFAULT_JPSI_CELL = 6000
DEFAULT_JPSI_ACTIVE = 22000
DEFAULT_PSI2S_CELL = 6000
DEFAULT_UPS1S_CELL = 6000


def repo_root() -> Path:
    return Path(__file__).resolve().parents[1]


def default_data_dir() -> Path:
    """Resolve the deposit directory without requiring the package to be installed."""
    try:  # released layout: the package provides the single source of truth
        from dimuon_anchor.paths import DATA  # noqa: PLC0415
        return Path(DATA)
    except Exception:  # pragma: no cover - only when the package is absent
        return repo_root() / "data" / "zenodo"


def parse_args(argv=None):
    p = argparse.ArgumentParser(
        description="Create the deterministic, stratified release fixture "
                    "from the full pair dataset.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    p.add_argument("--source", default=None,
                   help="directory holding the full part-*.npz shards "
                        "(default: <DATA>/datasets/dimuon_pairs_v1)")
    p.add_argument("--out", default=None,
                   help="fixture root; the shard and manifest go to "
                        "<out>/datasets/dimuon_pairs_v1/ (default: <repo>/data/fixture)")
    p.add_argument("--seed", type=int, default=20261105,
                   help="master random seed; the drawn rows are a deterministic "
                        "function of (deposit, seed, quotas)")
    p.add_argument("--n-jpsi-cell", type=int, default=DEFAULT_JPSI_CELL,
                   help="pairs to draw from each of the 20 cells of the J/psi window")
    p.add_argument("--n-jpsi-active", type=int, default=DEFAULT_JPSI_ACTIVE,
                   help="pairs to draw from each active J/psi cell "
                        + ", ".join("(%d, %d)" % c for c in ACTIVE_CELLS))
    p.add_argument("--n-psi2s-cell", type=int, default=DEFAULT_PSI2S_CELL,
                   help="pairs to draw from each psi(2S) cell with ipt in 1..3")
    p.add_argument("--n-ups1s-cell", type=int, default=DEFAULT_UPS1S_CELL,
                   help="pairs to draw from each Upsilon(1S) cell with ipt in 1..3")
    p.add_argument("--max-bytes", type=int, default=20 * 1024 * 1024,
                   help="fail (writes nothing) if the shard would exceed this size")
    return p.parse_args(argv)


def shard_files(source: Path):
    files = sorted(source.glob("part-*.npz"))
    if not files:
        raise SystemExit(f"no part-*.npz shards under {source}")
    return files


def cell_index(eta1, eta2, pt1, pt2):
    """Bin pairs exactly as measure_anchor.py does: averaged abs(eta) and pT."""
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, N_ETA - 1)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, N_PT - 1)
    return (ie * N_PT + ip).astype(np.intp)


def targets_for(args):
    """Per-window (4 x 5) target matrices, in pairs per cell."""
    t = {name: np.zeros((N_ETA, N_PT), dtype=np.int64) for name in WINDOW_NAMES}
    t["jpsi"][:, :] = args.n_jpsi_cell
    for ie, ip in ACTIVE_CELLS:
        t["jpsi"][ie, ip] = args.n_jpsi_active
    for name, quota in (("psi2s", args.n_psi2s_cell), ("ups1s", args.n_ups1s_cell)):
        for ie in range(N_ETA):
            for ip in PSI2S_TARGET_IP:
                t[name][ie, ip] = quota
    return t


def count_pass(files):
    """Pass 1: available pairs per window/cell, per-shard counts, fisher counts."""
    counts = {name: np.zeros((N_ETA, N_PT), dtype=np.int64) for name in WINDOW_NAMES}
    shard_counts = {name: [] for name in WINDOW_NAMES}
    fisher = np.zeros((N_ETA, N_PT), dtype=np.int64)
    for path in files:
        with np.load(path) as z:
            m = z["m"]
            eta1, eta2 = z["eta1"], z["eta2"]
            pt1, pt2 = z["pt1"], z["pt2"]
            for name in WINDOW_NAMES:
                lo, hi = WINDOWS[name]
                sel = (m >= lo) & (m < hi)
                rows = np.flatnonzero(sel)
                cells = cell_index(eta1[rows].astype(np.float64),
                                   eta2[rows].astype(np.float64),
                                   pt1[rows].astype(np.float64),
                                   pt2[rows].astype(np.float64))
                mat = np.bincount(cells, minlength=N_CELL).reshape(N_ETA, N_PT)
                mat = mat.astype(np.int64)
                shard_counts[name].append(mat)
                counts[name] += mat
                if name == "jpsi":
                    fisher_sel = (m[rows] >= FISHER_WINDOW[0]) & (m[rows] < FISHER_WINDOW[1])
                    fmask = np.zeros(rows.size, dtype=bool)
                    fmask[fisher_sel] = True
                    fcells = cells[fmask]
                    fisher += np.bincount(fcells, minlength=N_CELL).reshape(N_ETA, N_PT)
    return counts, shard_counts, fisher


def check_feasibility(counts, fisher, targets):
    """Fail before drawing if a target cannot be met or a fisher cell is hopeless."""
    for name in WINDOW_NAMES:
        for ie in range(N_ETA):
            for ip in range(N_PT):
                target = int(targets[name][ie, ip])
                if target <= 0:
                    continue
                available = int(counts[name][ie, ip])
                if target > available:
                    raise SystemExit(
                        f"target {target} exceeds the {available} pairs available in "
                        f"{name} cell (ieta={ie}, ipt={ip})")
                if name == "jpsi":
                    expected = target * float(fisher[ie, ip]) / max(available, 1)
                    if expected < 600:
                        raise SystemExit(
                            f"jpsi cell (ieta={ie}, ipt={ip}) would hold only "
                            f"{expected:.0f} fisher-window pairs at target {target} "
                            f"(< 600); raise the quota or accept a missing cell")


def draw_ranks(counts, targets, seed):
    """Pass 2: sorted global ranks per window/cell, one RNG stream per cell."""
    ranks = {}
    for w_index, name in enumerate(WINDOW_NAMES):
        for ie in range(N_ETA):
            for ip in range(N_PT):
                target = int(targets[name][ie, ip])
                if target <= 0:
                    continue
                total = int(counts[name][ie, ip])
                rng = np.random.default_rng(
                    np.random.SeedSequence([seed, w_index, ie, ip]))
                ranks[(name, ie, ip)] = np.sort(
                    rng.choice(total, size=target, replace=False))
    return ranks


def shard_rows(name, z):
    """Rows of one window in a shard, with their cell index, sorted by cell."""
    lo, hi = WINDOWS[name]
    sel = (z["m"] >= lo) & (z["m"] < hi)
    rows = np.flatnonzero(sel)
    cells = cell_index(z["eta1"][rows].astype(np.float64),
                       z["eta2"][rows].astype(np.float64),
                       z["pt1"][rows].astype(np.float64),
                       z["pt2"][rows].astype(np.float64))
    order = np.argsort(cells, kind="stable")
    return rows[order], cells[order]


def materialize(files, shard_counts, ranks, targets):
    """Pass 3: resolve the ranks into rows and copy the 16 columns per shard."""
    parts = {}
    run = {name: np.zeros((N_ETA, N_PT), dtype=np.int64) for name in WINDOW_NAMES}
    for si, path in enumerate(files):
        segments = []  # (name, ie, ip, row indices)
        with np.load(path) as z:
            sorted_rows = {name: shard_rows(name, z) for name in WINDOW_NAMES}
            for name in WINDOW_NAMES:
                rows_sorted, cells_sorted = sorted_rows[name]
                for ie in range(N_ETA):
                    for ip in range(N_PT):
                        target = int(targets[name][ie, ip])
                        if target <= 0:
                            continue
                        cell = ie * N_PT + ip
                        start = int(np.searchsorted(cells_sorted, cell, side="left"))
                        end = int(np.searchsorted(cells_sorted, cell, side="right"))
                        assert end - start == int(shard_counts[name][si][ie, ip]), \
                            (si, name, ie, ip)
                        ranks_cell = ranks[(name, ie, ip)]
                        first = int(run[name][ie, ip])
                        last = first + (end - start)
                        lo = int(np.searchsorted(ranks_cell, first, side="left"))
                        hi = int(np.searchsorted(ranks_cell, last, side="left"))
                        if hi > lo:
                            segments.append((name, ie, ip,
                                             rows_sorted[start:end][ranks_cell[lo:hi] - first]))
                        run[name][ie, ip] = last
            if not segments:
                continue
            rows_all = np.concatenate([s[3] for s in segments])
            values = {k: z[k][rows_all] for k in KEYS}
            offsets = np.cumsum([0] + [s[3].size for s in segments])
            for i, (name, ie, ip, _rows) in enumerate(segments):
                a, b = int(offsets[i]), int(offsets[i + 1])
                part = {k: values[k][a:b] for k in KEYS}
                parts.setdefault((name, ie, ip), []).append(part)

    # canonical order: windows jpsi, psi2s, ups1s; cells row-major; source order
    chunks = []
    for name in WINDOW_NAMES:
        for ie in range(N_ETA):
            for ip in range(N_PT):
                plist = parts.get((name, ie, ip))
                if not plist:
                    continue
                chunks.append((name, ie, ip, {
                    k: np.concatenate([p[k] for p in plist]) for k in KEYS}))
    return chunks


def assemble(chunks):
    out = {}
    for k in KEYS:
        dtype = np.dtype("float32")
        for _name, _ie, _ip, c in chunks:
            if c[k].size:
                dtype = c[k].dtype
                break
        out[k] = np.concatenate([c[k].astype(dtype, copy=False) for _n, _e, _i, c in chunks])
    return out


def post_conditions(out, targets):
    """Recount the assembled arrays and enforce every hard pipeline gate."""
    m = out["m"]
    failures = []
    table = []

    jsel = (m >= WINDOWS["jpsi"][0]) & (m < WINDOWS["jpsi"][1])
    jrows = np.flatnonzero(jsel)
    jcells = cell_index(out["eta1"][jrows].astype(np.float64),
                        out["eta2"][jrows].astype(np.float64),
                        out["pt1"][jrows].astype(np.float64),
                        out["pt2"][jrows].astype(np.float64))
    jcounts = np.bincount(jcells, minlength=N_CELL).reshape(N_ETA, N_PT)
    fsel = (m[jrows] >= FISHER_WINDOW[0]) & (m[jrows] < FISHER_WINDOW[1])
    fcounts = np.bincount(jcells[fsel], minlength=N_CELL).reshape(N_ETA, N_PT)
    for ie in range(N_ETA):
        for ip in range(N_PT):
            target = int(targets["jpsi"][ie, ip])
            realized = int(jcounts[ie, ip])
            realized_f = int(fcounts[ie, ip])
            table.append((ie, ip, target, realized, realized_f))
            need = max(ANCHOR_MIN, int(targets["jpsi"][ie, ip]))
            if realized < need:
                failures.append(f"jpsi cell (ieta={ie}, ipt={ip}): {realized} pairs, need {need}")
            if realized_f < FISHER_MIN:
                failures.append(f"jpsi cell (ieta={ie}, ipt={ip}): {realized_f} fisher-window "
                                f"pairs, need {FISHER_MIN}")

    summaries = {}
    for name in ("psi2s", "ups1s"):
        lo, hi = WINDOWS[name]
        sel = (m >= lo) & (m < hi)
        rows = np.flatnonzero(sel)
        cells = cell_index(out["eta1"][rows].astype(np.float64),
                           out["eta2"][rows].astype(np.float64),
                           out["pt1"][rows].astype(np.float64),
                           out["pt2"][rows].astype(np.float64))
        cc = np.bincount(cells, minlength=N_CELL).reshape(N_ETA, N_PT)
        rows_out = []
        for ie in range(N_ETA):
            for ip in range(N_PT):
                target = int(targets[name][ie, ip])
                realized = int(cc[ie, ip])
                if target <= 0:
                    continue
                rows_out.append({"ieta": ie, "ipt": ip, "target": target,
                                 "n_pairs": realized})
                if realized < ANCHOR_MIN:
                    failures.append(f"{name} cell (ieta={ie}, ipt={ip}): {realized} "
                                    f"pairs, need {ANCHOR_MIN}")
        summaries[name] = rows_out
    return table, summaries, failures


def main(argv=None) -> int:
    args = parse_args(argv)
    source = Path(args.source) if args.source else default_data_dir() / "datasets" / "dimuon_pairs_v1"
    out_root = Path(args.out) if args.out else repo_root() / "data" / "fixture"
    if not source.is_dir():
        raise SystemExit(f"source dataset not found: {source}")

    files = shard_files(source)
    targets = targets_for(args)
    counts, shard_counts, fisher = count_pass(files)
    for name in WINDOW_NAMES:
        lo, hi = WINDOWS[name]
        draw = int(targets[name].sum())
        print(f"{name:6s} [{lo:.2f}, {hi:.2f}) GeV: {int(counts[name].sum()):9d} available, "
              f"{draw:9d} to draw")
    check_feasibility(counts, fisher, targets)

    ranks = draw_ranks(counts, targets, args.seed)
    chunks = materialize(files, shard_counts, ranks, targets)
    if not chunks:
        raise SystemExit("nothing was drawn; check the quotas")
    out = assemble(chunks)

    table, summaries, failures = post_conditions(out, targets)
    print(f"{'window':6s} {'ieta':>4s} {'ipt':>3s} {'target':>7s} {'pairs':>7s} {'fisher':>7s}")
    for ie, ip, target, realized, realized_f in table:
        print(f"{'jpsi':6s} {ie:4d} {ip:3d} {target:7d} {realized:7d} {realized_f:7d}")
    for name in ("psi2s", "ups1s"):
        for row in summaries[name]:
            print(f"{name:6s} {row['ieta']:4d} {row['ipt']:3d} {row['target']:7d} "
                  f"{row['n_pairs']:7d} {'-':>7s}")
    if failures:
        raise SystemExit("post-condition failed before writing:\n  " + "\n  ".join(failures))

    shard_dir = out_root / "datasets" / "dimuon_pairs_v1"
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard = shard_dir / "part-0000.npz"
    np.savez_compressed(shard, **out)
    size = shard.stat().st_size
    if size > args.max_bytes:
        shard.unlink()
        raise SystemExit(f"fixture is {size / 1e6:.2f} MB, over the "
                         f"{args.max_bytes / 1e6:.2f} MB budget; lower "
                         f"--n-psi2s-cell / --n-ups1s-cell first")

    total = int(out["m"].size)
    n_events = int(np.unique(out["event_id"]).size)
    jpsi_rows = []
    for ie, ip, target, realized, realized_f in table:
        cell = ie * N_PT + ip
        jpsi_rows.append({
            "ieta": ie, "ipt": ip,
            "abseta": [ETA_EDGES[ie], ETA_EDGES[ie + 1]],
            "apt": [PT_EDGES[ip], PT_EDGES[ip + 1]],
            "target": target,
            "n_pairs": realized,
            "fisher_pairs": realized_f,
            "available": int(counts["jpsi"][ie, ip]),
            "fisher_available": int(fisher[ie, ip]),
            "active": bool((ie, ip) in ACTIVE_CELLS),
        })

    manifest = {
        "name": "dimuon_pairs_fixture_v1",
        "description": "Deterministic stratified subsample of "
                       "datasets/dimuon_pairs_v1 covering the J/psi, psi(2S) and "
                       "Upsilon(1S) windows; for pipeline smoke tests and tutorials, "
                       "not for physics results.",
        "generator": "scripts/make_fixture.py",
        "seed": args.seed,
        "source_dataset": "datasets/dimuon_pairs_v1 (Zenodo deposit, DOI TBD)",
        "source_selection": {
            "muon_pt_min_GeV": 3.5,
            "muon_abs_eta_max": 2.4,
            "opposite_sign": True,
            "common_vertex": True,
        },
        "windows": {
            name: {"m_lo": WINDOWS[name][0], "m_hi": WINDOWS[name][1],
                   "n_pairs": int(targets[name].sum())}
            for name in WINDOW_NAMES
        },
        "stratification": {
            "cell_definition": "abseta = 0.5 * (|eta1| + |eta2|), "
                               "apt = 0.5 * (pt1 + pt2), half-open bins",
            "eta_edges": list(ETA_EDGES),
            "pt_edges": list(PT_EDGES),
            "storage_windows_GeV": {name: list(WINDOWS[name]) for name in WINDOW_NAMES},
            "fisher_window": {"m_lo": FISHER_WINDOW[0], "m_hi": FISHER_WINDOW[1],
                              "min_pairs_per_cell": FISHER_MIN},
            "jpsi": {"cells": jpsi_rows,
                     "min_pairs_per_cell": ANCHOR_MIN,
                     "active_cells": [list(c) for c in ACTIVE_CELLS],
                     "active_cell_min_pairs": int(targets["jpsi"][0, 2]),
                     "shape_objective_min_window": SHAPE_MIN},
            "psi2s": {"cells": summaries["psi2s"],
                      "target_pt_bins": list(PSI2S_TARGET_IP),
                      "empty_pt_bins": [0, 4]},
            "ups1s": {"cells": summaries["ups1s"],
                      "target_pt_bins": list(PSI2S_TARGET_IP),
                      "empty_pt_bins": [0, 4]},
            "note": "Smoke-test fixture: the numbers are a fixed-seed draw, not "
                    "measurements. The J/psi sample ends at 3.50 GeV, so the last "
                    "50 MeV of the 2.60-3.55 GeV fit range is absent; the psi(2S) "
                    "region re-uses the J/psi pairs in [3.45, 3.50) exactly as the "
                    "full dataset would. Z cells are empty by design.",
        },
        "sampling": {
            "draw": "without replacement, per window and cell, from the "
                    "mass-ordered pair list of the deposit",
            "streams": "numpy.random.SeedSequence([seed, window_index, ieta, ipt])",
            "window_order": list(WINDOW_NAMES),
            "emit_order": "windows jpsi, psi2s, ups1s; cells row-major; "
                          "source order inside a cell",
            "quotas": {
                "jpsi_cell": args.n_jpsi_cell,
                "jpsi_active_cell": args.n_jpsi_active,
                "psi2s_cell": args.n_psi2s_cell,
                "ups1s_cell": args.n_ups1s_cell,
            },
        },
        "n_pairs": total,
        "n_events": n_events,
        "n_shards": 1,
        "schema": {"keys": list(KEYS), "units": "GeV and radians",
                   "same_as_full_dataset": True},
        "files": [{"name": "datasets/dimuon_pairs_v1/part-0000.npz",
                   "bytes": int(size), "n_pairs": total}],
    }
    # newline="\n" keeps the manifest identical on Windows and POSIX
    (shard_dir / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n",
                                             encoding="utf-8", newline="\n")

    print(f"wrote {shard}  {size / 1e6:.2f} MB (decimal)  {total} pairs  "
          f"{n_events} events  seed {args.seed}")
    print(f"wrote {shard_dir / 'manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
