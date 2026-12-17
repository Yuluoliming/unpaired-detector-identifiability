# -*- coding: utf-8 -*-
"""T7b S3: B0phi parameter table (fine grid, train split, caliber B').

B0phi is B0 with the per-cell r_k median replaced by

    med + a*cos(phi) + b*sin(phi)

where a and b are obtained by an unweighted least-squares fit to the 12
equal-width phi-bin medians of the cell's train sample (gen phi).  The fit fixes
the intercept to the frozen B0 median and solves only for (a, b); every non-empty
bin contributes one equation with the bin centre as the design point.  The three
components stay independent and sigma68 / d_eta / d_phi parameters are copied
from the frozen B0 table (recomputed here and asserted identical).

Cells that the frozen B0 merge rule shrank into one group share the merged
sample, so they also share the phi profile and the fitted a, b.  The outside
bucket (|eta| >= 2.4 or pT outside [3.5, 200)) is fitted the same way on its own
train sample; it only affects flagged, out-of-grid rows.

One-off rewrite of code/t7a_b0phi_params.py for PREREG_G2 v1.1 section 3.1.
The only change against the v1 producer is the row selection: instead of the
hard-coded cut B condition (pass_dxy == 1) every row mask comes from
otus_fastsim.caliber (Bprime).  Grid, merge rule, phi binning, least-squares fit
and the verification against the base B0 table are unchanged.

Output: repo/artifacts/b0phi_params_v2.json
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

CODE_DIR = Path(__file__).resolve().parent
REPO_ROOT = CODE_DIR.parent / "repo"
for _p in (str(REPO_ROOT / "src"), str(CODE_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import t7b_b0_params as t6  # noqa: E402  (v2 B0 producer: identical grid / indexing)
from otus_fastsim import caliber, export, paths  # noqa: E402

DATASET = "sim12353_muons_v1"
SEED = 20261106
CALIBER = "Bprime"
N_PHI_BINS = 12
PHI_EDGES = np.linspace(-np.pi, np.pi, N_PHI_BINS + 1, dtype=np.float64)
PHI_CENTERS = 0.5 * (PHI_EDGES[:-1] + PHI_EDGES[1:])
PHI_WIDTH = 2.0 * np.pi / N_PHI_BINS
PARAMS_VERSION = "v2"
DEFAULT_OUT = REPO_ROOT / "artifacts" / "b0phi_params_v2.json"
B0_PARAMS = REPO_ROOT / "artifacts" / "b0_gauss_params_v2.json"


def phi_bin_index(phi, n_bins=N_PHI_BINS):
    """Equal-width phi bin over [-pi, pi); phi == pi lands in the last bin."""
    scaled = (np.asarray(phi, dtype=np.float64) + np.pi) / (2.0 * np.pi) * n_bins
    return np.clip(np.floor(scaled).astype(np.int64), 0, n_bins - 1)


def _load_cell_chunks(dataset, split_value=0):
    """Stream the train shards once, bucket (residuals, gen phi) by frozen cell.

    Row selection: split == split_value AND caliber.mask_from_mapping(.., "Bprime").
    The caliber module owns the dR / pass_dxy conditions; none are written here.
    """
    eta_edges = np.asarray(t6.ETA_EDGES, dtype=np.float64)
    pt_edges = np.asarray(t6.PT_EDGES, dtype=np.float64)
    n_eta = eta_edges.size - 1
    n_pt = pt_edges.size - 1
    n_cells = 2 * n_eta * n_pt
    if int(split_value) == 2:
        raise ValueError("refusing to read the test split (R3)")
    root = paths.dataset_dir(dataset)
    shards = sorted(root.glob("part-*.npz"))
    if not shards:
        raise FileNotFoundError("no part-*.npz under " + str(root))

    chunks = {c: {"vals": [], "phi": []} for c in range(n_cells + 2)}
    rows_by_shard = []
    n_rows_total = 0
    n_split = 0
    n_caliber_removed_in_split = 0
    n_used = 0
    n_nonfinite = 0
    for shard in shards:
        with np.load(shard, allow_pickle=False) as z:
            split = z["split"]
            keep = caliber.mask_from_mapping(
                {"dR": z["dR"], "pass_dxy": z["pass_dxy"], "gen_pt": z["gen_pt"]}, CALIBER
            )
            mask = (split == split_value) & keep
            idx = np.flatnonzero(mask)
            n_rows_total += int(split.size)
            n_split += int((split == split_value).sum())
            n_caliber_removed_in_split += int(((split == split_value) & ~keep).sum())
            n_used += int(idx.size)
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
        d_phi = t6.wrap_to_pi(reco_phi - gen_phi)
        finite = np.isfinite(r_k) & np.isfinite(d_eta) & np.isfinite(d_phi)
        n_nonfinite += int((~finite).sum())
        cell, _eb, _pb = t6.cell_index(gen_pt, gen_eta, gen_q, eta_edges=eta_edges, pt_edges=pt_edges)
        q_bit = np.where(gen_q == 1, 0, 1)
        key = np.where(cell >= n_cells, n_cells + q_bit, cell)
        vals = np.stack([r_k, d_eta, d_phi], axis=1)
        if not finite.all():
            key = key[finite]
            vals = vals[finite]
            gen_phi = gen_phi[finite]
        order = np.argsort(key, kind="stable")
        key_s = key[order]
        vals_s = vals[order]
        phi_s = gen_phi[order]
        bounds = np.flatnonzero(np.diff(key_s)) + 1
        starts = np.concatenate(([0], bounds))
        ends = np.concatenate((bounds, [int(key_s.size)]))
        for s, e in zip(starts, ends):
            target = chunks[int(key_s[s])]
            target["vals"].append(vals_s[int(s):int(e)])
            target["phi"].append(phi_s[int(s):int(e)])
    stats = {
        "n_rows_total": int(n_rows_total),
        "n_split_rows": int(n_split),
        "n_caliber_removed_in_split": int(n_caliber_removed_in_split),
        "n_rows_used": int(n_used),
        "n_nonfinite": int(n_nonfinite),
        "shards": rows_by_shard,
    }
    return chunks, stats


def _concat(chunks, cells):
    vals = [v for c in cells for v in chunks[int(c)]["vals"] if v.size]
    phi = [p for c in cells for p in chunks[int(c)]["phi"] if p.size]
    if not vals:
        return np.zeros((0, 3), dtype=np.float64), np.zeros((0,), dtype=np.float64)
    return np.concatenate(vals, axis=0), np.concatenate(phi, axis=0)


def fit_phi_modulation(values, phi, med0):
    """Least-squares (a, b) for med + a*cos(phi) + b*sin(phi), intercept fixed at med0."""
    bin_idx = phi_bin_index(phi)
    counts = np.bincount(bin_idx, minlength=N_PHI_BINS).astype(np.int64)
    medians = np.full(N_PHI_BINS, np.nan, dtype=np.float64)
    for b in range(N_PHI_BINS):
        sel = bin_idx == b
        if counts[b] > 0:
            medians[b] = float(np.median(values[sel]))
    used = counts > 0
    design = np.stack([np.cos(PHI_CENTERS[used]), np.sin(PHI_CENTERS[used])], axis=1)
    target = medians[used] - float(med0)
    coef, residuals, rank, singular = np.linalg.lstsq(design, target, rcond=None)
    model = design @ coef
    resid = target - model
    rms = float(np.sqrt(np.mean(resid**2))) if resid.size else 0.0
    return {
        "a": float(coef[0]),
        "b": float(coef[1]),
        "amplitude": float(np.hypot(coef[0], coef[1])),
        "phase_rad": float(np.arctan2(coef[1], coef[0])),
        "rms_residual": rms,
        "n_bins_used": int(used.sum()),
        "bin_medians": [float(v) if np.isfinite(v) else None for v in medians],
        "bin_counts": [int(v) for v in counts],
    }


def compute_b0phi(*, dataset=DATASET, b0_params_path=B0_PARAMS):
    """Build the B0phi parameter-table dict from the frozen B0 table and train data."""
    t0 = time.perf_counter()
    b0 = json.loads(Path(b0_params_path).read_text(encoding="utf-8"))
    grid = b0["grid"]
    eta_edges = np.asarray(grid["eta_edges"], dtype=np.float64)
    pt_edges = np.asarray(grid["pt_edges"], dtype=np.float64)
    n_cells = int(grid["n_cells"])

    chunks, load_stats = _load_cell_chunks(dataset, split_value=0)

    def verify(record, values, phi, med_key="med"):
        n = int(values.shape[0])
        if n != int(record["n"]):
            raise AssertionError(
                "cell/bucket %r: recomputed n=%d disagrees with frozen B0 n=%s"
                % (record.get("cell", record.get("q")), n, record["n"]))
        q16, med, q84 = np.percentile(values, [16.0, 50.0, 84.0], axis=0)
        for j, name in enumerate(t6.COMPONENTS):
            frozen = record["params"][name]
            if float(med[j]) != float(frozen["med"]):
                raise AssertionError("cell %r %s med mismatch: %.17g vs %.17g" % (
                    record.get("cell", record.get("q")), name, float(med[j]), float(frozen["med"])))
            sig = 0.5 * (q84[j] - q16[j])
            if float(sig) != float(frozen["sigma68"]):
                raise AssertionError("cell %r %s sigma mismatch: %.17g vs %.17g" % (
                    record.get("cell", record.get("q")), name, float(sig), float(frozen["sigma68"])))

    # ---------------------------------------------------------------- cells
    cells_out = []
    group_cache = {}
    for record in b0["cells"]:
        group = tuple(int(c) for c in (record.get("merged_from") or [record["cell"]]))
        if group not in group_cache:
            values, phi = _concat(chunks, group)
            group_cache[group] = (values, phi)
        values, phi = group_cache[group]
        verify(record, values, phi)
        profile = fit_phi_modulation(values[:, 0], phi, record["params"]["r_k"]["med"])
        params = {}
        params["r_k"] = {
            "med": float(record["params"]["r_k"]["med"]),
            "a": profile["a"],
            "b": profile["b"],
            "sigma68": float(record["params"]["r_k"]["sigma68"]),
        }
        params["d_eta"] = dict(record["params"]["d_eta"])
        params["d_phi"] = dict(record["params"]["d_phi"])
        cells_out.append({
            "cell": int(record["cell"]),
            "label": record["label"],
            "eta_bin": int(record["eta_bin"]),
            "pt_bin": int(record["pt_bin"]),
            "q": int(record["q"]),
            "n": int(record["n"]),
            "merged_from": [int(c) for c in group],
            "eta_range": list(record["eta_range"]),
            "pt_range": list(record["pt_range"]),
            "params": params,
            "phi_profile": {
                "a": profile["a"],
                "b": profile["b"],
                "amplitude": profile["amplitude"],
                "phase_rad": profile["phase_rad"],
                "rms_residual": profile["rms_residual"],
                "n_bins_used": profile["n_bins_used"],
                "bin_medians": profile["bin_medians"],
                "bin_counts": profile["bin_counts"],
            },
        })

    # ---------------------------------------------------------------- outside
    outside_out = []
    for record in b0["outside"]:
        q = int(record["q"])
        q_bit = 0 if q == 1 else 1
        values, phi = _concat(chunks, [n_cells + q_bit])
        verify(record, values, phi)
        profile = fit_phi_modulation(values[:, 0], phi, record["params"]["r_k"]["med"])
        params = {
            "r_k": {
                "med": float(record["params"]["r_k"]["med"]),
                "a": profile["a"],
                "b": profile["b"],
                "sigma68": float(record["params"]["r_k"]["sigma68"]),
            },
            "d_eta": dict(record["params"]["d_eta"]),
            "d_phi": dict(record["params"]["d_phi"]),
        }
        outside_out.append({
            "q": q,
            "n": int(record["n"]),
            "params": params,
            "phi_profile": {
                "a": profile["a"],
                "b": profile["b"],
                "amplitude": profile["amplitude"],
                "phase_rad": profile["phase_rad"],
                "rms_residual": profile["rms_residual"],
                "n_bins_used": profile["n_bins_used"],
                "bin_medians": profile["bin_medians"],
                "bin_counts": profile["bin_counts"],
            },
        })

    # ---------------------------------------------------------------- summary
    amps = np.asarray([c["phi_profile"]["amplitude"] for c in cells_out], dtype=np.float64)
    abs_a = np.asarray([abs(c["phi_profile"]["a"]) for c in cells_out], dtype=np.float64)
    abs_b = np.asarray([abs(c["phi_profile"]["b"]) for c in cells_out], dtype=np.float64)
    rms = np.asarray([c["phi_profile"]["rms_residual"] for c in cells_out], dtype=np.float64)
    sigma_rk = np.asarray([c["params"]["r_k"]["sigma68"] for c in cells_out], dtype=np.float64)
    order = np.argsort(amps)[::-1]
    top = []
    for index in order[:5]:
        record = cells_out[int(index)]
        top.append({
            "cell": record["cell"],
            "label": record["label"],
            "q": record["q"],
            "a": record["phi_profile"]["a"],
            "b": record["phi_profile"]["b"],
            "amplitude": record["phi_profile"]["amplitude"],
            "peak_to_peak": 2.0 * record["phi_profile"]["amplitude"],
            "sigma68": record["params"]["r_k"]["sigma68"],
            "amplitude_over_sigma68": record["phi_profile"]["amplitude"] / record["params"]["r_k"]["sigma68"],
            "rms_residual": record["phi_profile"]["rms_residual"],
        })
    elapsed = time.perf_counter() - t0
    summary = {
        "n_cells": len(cells_out),
        "amplitude_median": float(np.median(amps)),
        "amplitude_max": float(amps.max()),
        "amplitude_max_over_median_sigma68": float(amps.max() / np.median(sigma_rk)),
        "abs_a_median": float(np.median(abs_a)),
        "abs_a_max": float(abs_a.max()),
        "abs_b_median": float(np.median(abs_b)),
        "abs_b_max": float(abs_b.max()),
        "rms_residual_median": float(np.median(rms)),
        "rms_residual_max": float(rms.max()),
        "median_fit_rms_over_sigma68": float(np.median(rms) / np.median(sigma_rk)),
        "top_amplitude_cells": top,
    }

    return {
        "model_id": "b0phi_gauss",
        "params_version": PARAMS_VERSION,
        "schema_version": "io_v1",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": export.git_commit(),
        "regenerated_for": "T7b S3 (PREREG_G2 v1.1 section 3.1)",
        "dataset": dataset,
        "dataset_manifest_sha256": paths.sha256_file(paths.manifest_path(dataset)),
        "dataset_golden_values_sha256": paths.sha256_file(paths.dataset_dir(dataset) / "golden_values.json"),
        "caliber": dict(b0["caliber"]),
        "base_table": {
            "path": "artifacts/b0_gauss_params_v2.json",
            "sha256": paths.sha256_file(Path(b0_params_path)),
            "params_version": b0.get("params_version"),
            "med_sigma_verified_identical": True,
        },
        "cut": dict(b0["cut"]),
        "grid": dict(b0["grid"]),
        "components": list(b0["components"]),
        "phi_bins": {
            "n_bins": N_PHI_BINS,
            "edges": [float(v) for v in PHI_EDGES],
            "centers": [float(v) for v in PHI_CENTERS],
            "width_rad": float(PHI_WIDTH),
            "binning": "index = clip(floor((gen_phi + pi) / (2*pi) * 12), 0, 11); equal width over [-pi, pi)",
            "statistic": "median of r_k per phi bin on the cell's (possibly merged) train sample",
        },
        "cells": cells_out,
        "outside": outside_out,
        "merge_rule": dict(b0["merge_rule"]),
        "phi_fit": {
            "definition": "r_k = med + a*cos(phi) + b*sin(phi); a,b least squares with intercept fixed at the frozen B0 med",
            "weighting": "one equation per non-empty phi bin, unweighted",
            "design_points": "phi bin centres",
            "sigma68_fixed_to_b0": True,
            "d_eta_d_phi_identical_to_b0": True,
        },
        "sampling": {
            "definition": "r_k = med + a*cos(phi) + b*sin(phi) + sigma68*z0; d_eta = med + sigma68*z1; d_phi = med + sigma68*z2; z iid standard normal",
            "residual_definitions": b0["sampling"]["residual_definitions"],
        },
        "seeds": {"params": SEED, "export": SEED},
        "computation": {
            "elapsed_s": float(elapsed),
            "n_rows_total": load_stats["n_rows_total"],
            "n_split_rows": load_stats["n_split_rows"],
            "n_caliber_removed_in_split": load_stats["n_caliber_removed_in_split"],
            "n_rows_used": load_stats["n_rows_used"],
            "n_nonfinite": load_stats["n_nonfinite"],
            "shards": load_stats["shards"],
        },
        "summary": summary,
        "notes": [
            "Parameters computed from the train split only under caliber Bprime "
            "(dR < 0.01 and pass_dxy == 1); the row mask comes from otus_fastsim.caliber, "
            "no dR / pass_dxy condition is hard-coded here. Test split never read (R3).",
            "Seed 20261106; no random numbers are used by the fit itself (deterministic least squares).",
            "Merge rule, cell membership, sigma68, d_eta and d_phi parameters are inherited from the frozen B0 v2 table and recomputed here; every cell/bucket n, med and sigma68 was asserted identical.",
            "The outside bucket is fitted like a cell on its own train sample; it only affects flagged, out-of-grid rows.",
            "Peak-to-peak phi modulation is 2*sqrt(a^2+b^2) at fixed (eta, pT, q).",
            "Supersedes artifacts/b0phi_params_v1.json (caliber B); the v1 file is left untouched.",
        ],
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description="Build the B0phi parameter table")
    parser.add_argument("--out", default=str(DEFAULT_OUT))
    parser.add_argument("--b0", default=str(B0_PARAMS))
    args = parser.parse_args(argv)

    payload = compute_b0phi(b0_params_path=args.b0)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    summary = payload["summary"]
    print("wrote " + str(out))
    print("cells=%d n_used=%d n_nonfinite=%d elapsed_s=%.1f" % (
        len(payload["cells"]), payload["cut"]["n_used"], payload["computation"]["n_nonfinite"],
        payload["computation"]["elapsed_s"]))
    print("|a| median=%.3e max=%.3e |b| median=%.3e max=%.3e amplitude median=%.3e max=%.3e" % (
        summary["abs_a_median"], summary["abs_a_max"], summary["abs_b_median"], summary["abs_b_max"],
        summary["amplitude_median"], summary["amplitude_max"]))
    print("max amplitude cell: " + json.dumps(summary["top_amplitude_cells"][0]))
    print("size_bytes=%d sha256=%s" % (out.stat().st_size, paths.sha256_file(out)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
