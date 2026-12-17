# -*- coding: utf-8 -*-
"""H3: B0 per-cell Gaussian parameters (fine grid, train split, cut B).

Reusable entry point (also used by H5 for cut A):

    compute_params(*, dataset="sim12353_muons_v1", cut_value=1,
                   split_value=0, min_events=1000) -> dict

cut_value=1 keeps rows with pass_dxy == 1 (cut B); cut_value=None skips the
dxy cut (cut A).  The returned dict follows docs/T6_INTERFACES.md section 3
(cells/outside/merge_rule/...); path/timestamp fields may be filled by callers.

CLI:
    python code/t6_h3_params.py [--out PATH] [--cut b|a] [--limit-shards N]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1] / "repo"
if str(REPO_ROOT / "src") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "src"))

from otus_fastsim import export, paths  # noqa: E402

DATASET = "sim12353_muons_v1"
SEED = 20261106
MIN_EVENTS = 1000
ETA_EDGES = np.asarray([0.2 * i for i in range(13)], dtype=np.float64)
PT_EDGES = np.geomspace(3.5, 200.0, 13)
COMPONENTS = ("r_k", "d_eta", "d_phi")


def wrap_to_pi(x):
    """Fold angles into (-pi, pi] (matches the io_v1 fold)."""
    w = np.remainder(np.asarray(x, dtype=np.float64) + np.pi, 2.0 * np.pi) - np.pi
    return np.where(w <= -np.pi, w + 2.0 * np.pi, w)


def cell_index(pt, eta, q, eta_edges=ETA_EDGES, pt_edges=PT_EDGES):
    """Frozen grid indexing: returns (cell, eta_bin, pt_bin); outside -> n_cells."""
    aeta = np.abs(np.asarray(eta, dtype=np.float64))
    pt = np.asarray(pt, dtype=np.float64)
    n_eta = len(eta_edges) - 1
    n_pt = len(pt_edges) - 1
    n_cells = 2 * n_eta * n_pt
    eta_bin = np.searchsorted(np.asarray(eta_edges)[1:-1], aeta, side="right").astype(np.int64)
    pt_bin = np.searchsorted(np.asarray(pt_edges)[1:-1], pt, side="right").astype(np.int64)
    outside = (aeta >= eta_edges[-1]) | (pt < pt_edges[0]) | (pt >= pt_edges[-1])
    q_bit = np.where(np.asarray(q) == 1, 0, 1).astype(np.int64)
    cell = (eta_bin * n_pt + pt_bin) * 2 + q_bit
    cell = np.where(outside, n_cells, cell)
    return cell.astype(np.int64), eta_bin, pt_bin


def _stats(values):
    """med = percentile(50); sigma68 = (q84 - q16)/2 (linear); empty -> None."""
    n = int(values.shape[0])
    if n == 0:
        return {"n": 0, "params": {c: {"med": None, "sigma68": None} for c in COMPONENTS}}
    q16, med, q84 = np.percentile(values, [16.0, 50.0, 84.0], axis=0)
    sigma68 = 0.5 * (q84 - q16)
    return {
        "n": n,
        "params": {
            COMPONENTS[0]: {"med": float(med[0]), "sigma68": float(sigma68[0])},
            COMPONENTS[1]: {"med": float(med[1]), "sigma68": float(sigma68[1])},
            COMPONENTS[2]: {"med": float(med[2]), "sigma68": float(sigma68[2])},
        },
    }


def _merge_row(groups, eta_bin, q, min_events):
    """Frozen merge rule inside one (eta_bin, q) row.

    While a group has n < min_events it is merged into its pT-adjacent neighbour
    with larger n (ties -> lower-pT side); repeat until all groups reach
    min_events or a single group remains.
    """
    groups = [dict(g) for g in groups]
    merges = []
    changed = True
    while changed and len(groups) > 1:
        changed = False
        for i, g in enumerate(groups):
            if int(g["values"].shape[0]) >= min_events:
                continue
            lo, hi = i - 1, i + 1
            if lo < 0 and hi >= len(groups):
                break
            if lo < 0:
                j = hi
            elif hi >= len(groups):
                j = lo
            else:
                n_lo = int(groups[lo]["values"].shape[0])
                n_hi = int(groups[hi]["values"].shape[0])
                j = lo if n_lo >= n_hi else hi
            a, b = (i, j) if i < j else (j, i)
            ga, gb = groups[a], groups[b]
            merged = {
                "pt_bins": list(ga["pt_bins"]) + list(gb["pt_bins"]),
                "cells": list(ga["cells"]) + list(gb["cells"]),
                "values": np.concatenate([ga["values"], gb["values"]], axis=0),
            }
            merges.append({
                "eta_bin": int(eta_bin),
                "q": int(q),
                "merged_cells": [int(c) for c in merged["cells"]],
                "merged_pt_bins": [int(p) for p in merged["pt_bins"]],
                "n": int(merged["values"].shape[0]),
            })
            groups = groups[:a] + [merged] + groups[b + 1:]
            changed = True
            break
    return groups, merges


def _load_chunks(dataset, cut_value, split_value, eta_edges, pt_edges, shard_limit):
    """Stream the shards once; return per-cell residual chunks and load stats."""
    n_eta = len(eta_edges) - 1
    n_pt = len(pt_edges) - 1
    n_cells = 2 * n_eta * n_pt
    root = paths.dataset_dir(dataset)
    shards = sorted(root.glob("part-*.npz"))
    if shard_limit:
        shards = shards[: int(shard_limit)]
    if not shards:
        raise FileNotFoundError("no part-*.npz under " + str(root))

    chunks = {c: [] for c in range(n_cells + 2)}
    n_rows_total = 0
    n_cut = 0
    n_nonfinite = 0
    rows_by_shard = []
    for shard in shards:
        with np.load(shard, allow_pickle=False) as z:
            split = z["split"]
            mask = split == split_value
            if cut_value is not None:
                mask = mask & (z["pass_dxy"] == 1)
            idx = np.flatnonzero(mask)
            n_rows_total += int(split.size)
            n_cut += int(idx.size)
            rows_by_shard.append({"file": shard.name, "rows_used": int(idx.size)})
            if idx.size == 0:
                continue
            gen_pt = np.asarray(z["gen_pt"][idx], dtype=np.float64)
            gen_eta = np.asarray(z["gen_eta"][idx], dtype=np.float64)
            gen_phi = np.asarray(z["gen_phi"][idx], dtype=np.float64)
            gen_q = np.asarray(z["gen_charge"][idx])
            reco_pt = np.asarray(z["reco_pt"][idx], dtype=np.float64)
            reco_eta = np.asarray(z["reco_eta"][idx], dtype=np.float64)
            reco_phi = np.asarray(z["reco_phi"][idx], dtype=np.float64)

        r_k = gen_pt / reco_pt - 1.0
        d_eta = reco_eta - gen_eta
        d_phi = wrap_to_pi(reco_phi - gen_phi)
        finite = np.isfinite(r_k) & np.isfinite(d_eta) & np.isfinite(d_phi)
        n_nonfinite += int((~finite).sum())
        cell, _eb, _pb = cell_index(gen_pt, gen_eta, gen_q, eta_edges=eta_edges, pt_edges=pt_edges)
        q_bit = np.where(gen_q == 1, 0, 1)
        key = np.where(cell >= n_cells, n_cells + q_bit, cell)
        vals = np.stack([r_k, d_eta, d_phi], axis=1)
        if not finite.all():
            key = key[finite]
            vals = vals[finite]
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        vals_s = vals[order]
        bounds = np.flatnonzero(np.diff(key_s)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [int(key_s.size)]))
        for s, e in zip(starts, ends):
            chunks[int(key_s[s])].append(vals_s[int(s):int(e)])
    return chunks, n_rows_total, n_cut, n_nonfinite, rows_by_shard


def compute_params(*, dataset=DATASET, cut_value=1, split_value=0, min_events=MIN_EVENTS,
                   eta_edges=ETA_EDGES, pt_edges=PT_EDGES, shard_limit=None):
    """Compute the B0 parameter-table dict from one dataset split.

    cut_value: 1 -> pass_dxy == 1 (cut B, default); None -> no dxy cut (cut A).
    split_value: 0=train, 1=val, 2=test (test is refused, R3).
    """
    eta_edges = np.asarray(eta_edges, dtype=np.float64)
    pt_edges = np.asarray(pt_edges, dtype=np.float64)
    n_eta = len(eta_edges) - 1
    n_pt = len(pt_edges) - 1
    n_cells = 2 * n_eta * n_pt
    if cut_value is not None and int(cut_value) != 1:
        raise ValueError("cut_value must be 1 (cut B) or None (cut A)")
    if int(split_value) == 2:
        raise ValueError("refusing to read the test split (R3)")

    t0 = time.perf_counter()
    chunks, n_rows_total, n_cut, n_nonfinite, rows_by_shard = _load_chunks(
        dataset, cut_value, split_value, eta_edges, pt_edges, shard_limit
    )

    merges_all = []
    cells_out = []
    for eta_bin in range(n_eta):
        for q in (1, -1):
            q_bit = 0 if q == 1 else 1
            groups = []
            for pt_bin in range(n_pt):
                cell = (eta_bin * n_pt + pt_bin) * 2 + q_bit
                parts = chunks[cell]
                values = np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), dtype=np.float64)
                groups.append({"pt_bins": [pt_bin], "cells": [cell], "values": values})
            merged_groups, merges = _merge_row(groups, eta_bin, q, int(min_events))
            merges_all.extend(merges)
            for g in merged_groups:
                st = _stats(g["values"])
                for cell in g["cells"]:
                    pt_bin = (cell // 2) % n_pt
                    cells_out.append({
                        "cell": int(cell),
                        "label": "eta%d_pt%d_q%s" % (eta_bin, pt_bin, "p" if q == 1 else "m"),
                        "eta_bin": int(eta_bin),
                        "pt_bin": int(pt_bin),
                        "q": int(q),
                        "n": int(st["n"]),
                        "merged_from": [int(c) for c in g["cells"]],
                        "eta_range": [float(eta_edges[eta_bin]), float(eta_edges[eta_bin + 1])],
                        "pt_range": [float(pt_edges[pt_bin]), float(pt_edges[pt_bin + 1])],
                        "params": st["params"],
                    })
    cells_out.sort(key=lambda c: c["cell"])
    if len(cells_out) != n_cells:
        raise AssertionError("cell count %d != %d" % (len(cells_out), n_cells))

    outside_out = []
    for q in (1, -1):
        q_bit = 0 if q == 1 else 1
        parts = chunks[n_cells + q_bit]
        values = np.concatenate(parts, axis=0) if parts else np.zeros((0, 3), dtype=np.float64)
        st = _stats(values)
        outside_out.append({"q": int(q), "n": int(st["n"]), "params": st["params"]})

    elapsed = time.perf_counter() - t0
    if cut_value is None:
        cut_name, cut_def = "pass_dxy_all", "no dxy cut"
    else:
        cut_name, cut_def = "pass_dxy_eq_1", "|dxy| < 0.05 cm"
    root = paths.dataset_dir(dataset)
    return {
        "model_id": "b0_gauss",
        "params_version": "v1",
        "schema_version": "io_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": export.git_commit(),
        "dataset": dataset,
        "dataset_manifest_sha256": paths.sha256_file(paths.manifest_path(dataset)),
        "dataset_golden_values_sha256": paths.sha256_file(root / "golden_values.json"),
        "cut": {
            "name": cut_name,
            "definition": cut_def,
            "split": ("train", "val", "test")[int(split_value)],
            "n_used": int(n_cut),
        },
        "grid": {
            "name": "fine",
            "eta_edges": [float(v) for v in eta_edges],
            "pt_edges": [float(v) for v in pt_edges],
            "n_eta_bins": int(n_eta),
            "n_pt_bins": int(n_pt),
            "n_base_cells": int(n_eta * n_pt),
            "n_cells": int(n_cells),
            "outside_index": int(n_cells),
            "cell_index": "(eta_bin*n_pt_bins+pt_bin)*2+q_bit",
            "charge_order": [1, -1],
        },
        "components": list(COMPONENTS),
        "cells": cells_out,
        "outside": outside_out,
        "merge_rule": {
            "min_events": int(min_events),
            "description": (
                "Within each (eta_bin, q) row, groups are ordered by pT bin. While a group "
                "has n<min_events it is merged with its pT-adjacent neighbour that has "
                "larger n (ties -> lower-pT side); repeat until every group has n>=min_events "
                "or the row holds a single group. Merged cells share the group statistics; "
                "merged_from lists the original cells of the group."
            ),
            "n_merges": len(merges_all),
            "groups": merges_all,
        },
        "sampling": {
            "definition": "r = med + sigma68*z, z iid standard normal",
            "residual_definitions": {
                "r_k": "gen_pt/reco_pt - 1",
                "d_eta": "reco_eta - gen_eta",
                "d_phi": "wrap_to_pi(reco_phi - gen_phi)",
            },
        },
        "seeds": {"params": SEED, "export": SEED},
        "computation": {
            "elapsed_s": float(elapsed),
            "n_rows_total": int(n_rows_total),
            "n_nonfinite": int(n_nonfinite),
            "shards": rows_by_shard,
        },
        "notes": [
            "Parameters computed from the train split only, cut B (pass_dxy==1); test split never read (R3).",
            "med = np.percentile(v, 50); sigma68 = (np.percentile(v, 84) - np.percentile(v, 16)) / 2, linear interpolation.",
            "Outside bucket: |gen_eta| >= 2.4 or gen_pt < 3.5 or gen_pt >= 200; one parameter set per charge.",
            "Per-cell n is the size of the (possibly merged) group whose statistics the cell uses.",
        ],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "artifacts" / "b0_gauss_params_v1.json"))
    ap.add_argument("--cut", choices=("b", "a"), default="b")
    ap.add_argument("--limit-shards", type=int, default=None)
    args = ap.parse_args(argv)

    payload = compute_params(cut_value=1 if args.cut == "b" else None,
                             shard_limit=args.limit_shards)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    ns = np.asarray([c["n"] for c in payload["cells"]], dtype=np.int64)
    print("wrote " + str(out))
    print("cut=%s n_used=%d n_nonfinite=%d" % (
        payload["cut"]["name"], payload["cut"]["n_used"], payload["computation"]["n_nonfinite"]))
    print("n_cells=%d n_merges=%d cell_n min/median/max=%d/%d/%d" % (
        len(payload["cells"]), payload["merge_rule"]["n_merges"],
        int(ns.min()), int(np.median(ns)), int(ns.max())))
    print("outside: " + ", ".join("q=%d n=%d" % (o["q"], o["n"]) for o in payload["outside"]))
    print("elapsed_s=%.3f" % payload["computation"]["elapsed_s"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
