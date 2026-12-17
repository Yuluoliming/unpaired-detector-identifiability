#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""H6b: evaluate the frozen B0 per-cell Gaussian baseline on the cross-process
muon subsets (records 12354 TTbar, 12355/12356/12357 W1/W2/W3 JetsToLNu) and
compare each subset truth with the sim12353 val truth.

For every subset the script

  * reads work/datasets/sim1235x_muons_v1/<record_key>/part-*.npz (columns are
    identical to sim12353_muons_v1) and keeps the pass_dxy == 1 rows (口径 B);
    the subset is not split: all of its rows are used as test rows (R3, the
    12353 test split is never read);
  * samples B0 ONCE with z ~ N(0, 1), seed 20261106, from the frozen parameters
    repo/artifacts/b0_gauss_params_v1.json (fitted on the 12353 train split;
    the parameters are NOT refitted here), then computes the residuals
    r_k = gen_pt/reco_pt - 1, d_eta = reco_eta - gen_eta, d_phi = fold(reco_phi
    - gen_phi) and compares them with the reco level truth in the 40 D4 cells
    (metrics.compare_cells, single 5000-point MMD^2 per cell);
  * compares the subset truth itself with the cached sim12353 val truth
    (verify/T6/cache_h4/sample_b0_val.npz, 1,401,582 val cut-B rows) with the
    same 40-cell metric suite.  A bootstrap is not needed: each subset truth
    has only a few 1e5 rows and is compared directly with the full val truth.

Output: verify/T6/H6_b0_crossprocess.json (JSON only; the per-record 40-cell
tables are flattened in the top-level "cell_table" array).

Usage (from the workspace root):
    repo/.venv/Scripts/python.exe code/t6_h6_eval.py
    repo/.venv/Scripts/python.exe code/t6_h6_eval.py --check-only
    repo/.venv/Scripts/python.exe code/t6_h6_eval.py --records 12354,12355_TTbar
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

from otus_fastsim import paths  # noqa: E402
import otus_fastsim.metrics as M  # noqa: E402

SEED = 20261106
MMD_POINTS = 5000
DATASET_ROOT = Path(r"D:\otus_program_data\otus_fastsim\datasets") / "sim1235x_muons_v1"
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T6"
REFERENCE = VERIFY / "cache_h4" / "sample_b0_val.npz"
PARAMS = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_params_v1.json"
OUT = VERIFY / "H6_b0_crossprocess.json"

COLS = (
    "pass_dxy",
    "gen_pt",
    "gen_eta",
    "gen_phi",
    "gen_charge",
    "reco_pt",
    "reco_eta",
    "reco_phi",
)

RECORDS = [
    {
        "record": 12354,
        "key": "12354_TTbar",
        "process": "TTbar",
        "title": "TTbar dataset in reduced NanoAOD format for education and outreach",
    },
    {
        "record": 12355,
        "key": "12355_W1JetsToLNu",
        "process": "W1JetsToLNu",
        "title": "W1JetsToLNu dataset in reduced NanoAOD format for education and outreach",
    },
    {
        "record": 12356,
        "key": "12356_W2JetsToLNu",
        "process": "W2JetsToLNu",
        "title": "W2JetsToLNu dataset in reduced NanoAOD format for education and outreach",
    },
    {
        "record": 12357,
        "key": "12357_W3JetsToLNu",
        "process": "W3JetsToLNu",
        "title": "W3JetsToLNu dataset in reduced NanoAOD format for education and outreach",
    },
]

def log(msg: str) -> None:
    print("[h6 %s] %s" % (time.strftime("%H:%M:%S"), msg), flush=True)


def utcnow() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def rel(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT)).replace("\\", "/")
    except Exception:
        return str(path)


def jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [jsonable(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return jsonable(obj.tolist())
    if isinstance(obj, (np.floating, np.integer)):
        return obj.item()
    if isinstance(obj, np.bool_):
        return bool(obj)
    return obj


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(jsonable(payload), fh, ensure_ascii=False, indent=1)
        fh.write("\n")
    log("wrote %s" % rel(path))


def sha256_of(path: Path) -> str:
    return paths.sha256_file(path)


def git_commit() -> str:
    try:
        from otus_fastsim.export import git_commit as _gc

        return _gc()
    except Exception as exc:  # pragma: no cover
        return "unknown (%s)" % exc


def load_json(path: Path):
    try:
        with open(path, "r", encoding="utf-8") as fh:
            return json.load(fh)
    except FileNotFoundError:
        return None


def select_records(spec: str):
    if not spec or str(spec).strip().lower() == "all":
        return list(RECORDS)
    wanted = [s.strip() for s in str(spec).split(",") if s.strip()]
    out = []
    for item in wanted:
        hit = [r for r in RECORDS
               if str(r["record"]) == item or r["key"] == item
               or r["key"].startswith(item + "_")]
        if not hit:
            raise SystemExit("unknown record %r (known: %s)"
                             % (item, ", ".join(r["key"] for r in RECORDS)))
        out.extend(hit)
    return out


def record_dir(rec) -> Path:
    return DATASET_ROOT / rec["key"]


def load_reference(path: Path) -> dict:
    """Load the cached sim12353 val truth (cut B) used as the H6 reference."""
    if not path.is_file():
        raise FileNotFoundError("reference cache not found: %s" % path)
    with np.load(path) as z:
        keys = ("truth_r_k", "truth_d_eta", "truth_d_phi")
        missing = [k for k in keys if k not in z.files]
        if missing:
            raise KeyError("reference cache lacks %r (has %r)" % (missing, z.files))
        res = {
            "r_k": np.asarray(z["truth_r_k"], dtype=np.float64),
            "d_eta": np.asarray(z["truth_d_eta"], dtype=np.float64),
            "d_phi": np.asarray(z["truth_d_phi"], dtype=np.float64),
        }
        cells = np.asarray(z["cells_d4"], dtype=np.int64)
    if cells.size != res["r_k"].size:
        raise ValueError("reference cells_d4 does not match the residual arrays")
    meta_path = path.with_name(path.stem + "_meta.json")
    meta = load_json(meta_path) or {}
    n_meta = meta.get("n_val_cut_b")
    if n_meta is not None and int(n_meta) != int(res["r_k"].size):
        log("WARNING reference meta n_val_cut_b=%s but cache has %d rows"
            % (n_meta, res["r_k"].size))
    return {
        "path": rel(path),
        "meta_path": rel(meta_path) if meta_path.exists() else None,
        "sha256": sha256_of(path),
        "size_bytes": int(path.stat().st_size),
        "n": int(res["r_k"].size),
        "cells": cells,
        "res": res,
        "meta": meta,
    }


def load_subset(ddir: Path) -> tuple[dict, dict]:
    """Read the pass_dxy == 1 rows of one subset (all shards)."""
    parts = sorted(ddir.glob("part-*.npz"))
    if not parts:
        raise FileNotFoundError("no part-*.npz shards under %s" % ddir)
    chunks = {c: [] for c in COLS}
    files = []
    n_rows = 0
    n_pass = 0
    for part in parts:
        with np.load(part) as z:
            missing = [c for c in COLS if c not in z.files]
            if missing:
                raise KeyError("%s lacks columns %r" % (part.name, missing))
            pass_dxy = np.asarray(z["pass_dxy"]).astype(bool)
            n = int(pass_dxy.size)
            n_rows += n
            n_pass += int(pass_dxy.sum())
            for c in COLS:
                chunks[c].append(np.asarray(z[c][pass_dxy]))
        files.append({
            "file": part.name,
            "rows": n,
            "rows_pass_dxy": int(pass_dxy.sum()),
            "size_bytes": int(part.stat().st_size),
            "sha256": sha256_of(part),
        })
        log("  %s: rows=%d pass_dxy=%d" % (part.name, n, int(pass_dxy.sum())))
    rows = {}
    for c, values in chunks.items():
        if values:
            rows[c] = np.concatenate(values)
        else:
            rows[c] = np.empty(0, dtype=np.float64)
    info = {
        "n_shards": len(parts),
        "files": files,
        "n_rows": int(n_rows),
        "n_rows_pass_dxy": int(n_pass),
    }
    return rows, info


def sample_b0(model, rows: dict, seed: int) -> dict:
    """Sample B0 once; identical input convention to the H4 evaluation."""
    import torch

    n = int(len(rows["gen_pt"]))
    g = torch.Generator()
    g.manual_seed(int(seed))
    z = torch.randn((n, 3), generator=g, dtype=torch.float32)
    q = torch.from_numpy(np.asarray(rows["gen_charge"], dtype=np.int8))
    pt = torch.from_numpy(np.asarray(rows["gen_pt"], dtype=np.float32))
    eta = torch.from_numpy(np.asarray(rows["gen_eta"], dtype=np.float32))
    phi = torch.from_numpy(np.asarray(rows["gen_phi"], dtype=np.float32))
    model = model.float().eval()
    with torch.no_grad():
        out = model(q, pt, eta, phi, z)
    return {k: np.asarray(v.detach().cpu().numpy()) for k, v in out.items()}


def truth_residuals(rows: dict) -> dict:
    return M.residuals(
        rows["gen_pt"], rows["gen_eta"], rows["gen_phi"],
        rows["reco_pt"], rows["reco_eta"], rows["reco_phi"],
    )


def model_residuals(rows: dict, out: dict) -> dict:
    return M.residuals(
        rows["gen_pt"], rows["gen_eta"], rows["gen_phi"],
        out["pt_reco"], out["eta_reco"], out["phi_reco"],
    )


def cells_of(rows: dict, grid) -> np.ndarray:
    return np.asarray(
        M.cell_index(rows["gen_pt"], rows["gen_eta"], rows["gen_charge"], grid),
        dtype=np.int64,
    )


def residual_stats(res: dict, cells: np.ndarray, grid) -> dict:
    out = {key: M.sample_stats(res[key]) for key in M.COMPONENTS}
    out["cells_d4"] = {
        "n_in_grid": int(np.count_nonzero(cells < grid.n_cells)),
        "n_outside": int(np.count_nonzero(cells == grid.outside_index)),
        "outside_index": int(grid.outside_index),
    }
    return out


def flags_stats(flags) -> dict:
    f = np.asarray(flags, dtype=np.uint8).reshape(-1)
    bits = {str(b): int(np.count_nonzero(f & (1 << b))) for b in range(4)}
    hist = np.bincount(f.astype(np.int64), minlength=16)
    return {
        "n_rows": int(f.size),
        "bits": bits,
        "bit_meaning": {
            "0": "pt < 3.5 GeV",
            "1": "pt > 200 GeV",
            "2": "|eta| >= 2.4",
            "3": "r_k <= -1 (invalid pt_reco = 0)",
        },
        "n_zero": int(np.count_nonzero(f == 0)),
        "n_nonzero": int(np.count_nonzero(f != 0)),
        "hist_0_15": [int(x) for x in hist[:16]],
    }


def compare_payload(name: str, model_res: dict, truth_res: dict,
                    model_cells: np.ndarray, truth_cells: np.ndarray,
                    grid, seed: int, mmd_points: int) -> dict:
    t0 = time.perf_counter()
    cmp = M.compare_cells(
        model_res, truth_res, model_cells, truth_cells, grid,
        seed=int(seed), mmd_max_points=int(mmd_points),
    )
    elapsed = time.perf_counter() - t0
    payload = {
        "comparison": name,
        "grid": grid.name,
        "n_model": int(np.asarray(model_cells).size),
        "n_truth": int(np.asarray(truth_cells).size),
        "mmd_max_points": int(mmd_points),
        "seed": int(seed),
        "elapsed_s": float(elapsed),
    }
    payload.update(cmp)
    return payload

def evaluate_record(rec, model, ref: dict, params_sha: str,
                   mmd_points: int) -> dict:
    ddir = record_dir(rec)
    base = {
        "record": rec["record"],
        "record_key": rec["key"],
        "process": rec["process"],
        "title": rec["title"],
        "path": rel(ddir),
    }
    if not ddir.is_dir():
        log("MISSING %s" % ddir)
        return dict(base, status="missing", reason="dataset directory absent")
    if not sorted(ddir.glob("part-*.npz")):
        log("MISSING shards under %s" % ddir)
        return dict(base, status="missing", reason="no part-*.npz shards")

    t0 = time.perf_counter()
    log("loading %s" % rec["key"])
    try:
        rows, info = load_subset(ddir)
    except Exception as exc:
        log("FAILED %s: %s" % (rec["key"], exc))
        return dict(base, status="failed", reason=str(exc))

    manifest_path = ddir / "manifest.json"
    manifest = load_json(manifest_path) or {}
    manifest_sha = sha256_of(manifest_path) if manifest_path.exists() else None
    man_n = manifest.get("n_rows")
    man_pass = manifest.get("n_rows_pass_dxy")
    manifest_consistent = bool(
        (man_n is None or int(man_n) == info["n_rows"])
        and (man_pass is None or int(man_pass) == info["n_rows_pass_dxy"])
    )
    golden_path = ddir / "golden_values.json"
    golden = load_json(golden_path) or {}
    n = int(len(rows["gen_pt"]))
    log("%s: n_rows=%d n_cut_b=%d" % (rec["key"], info["n_rows"], n))

    truth_res = truth_residuals(rows)
    cells = cells_of(rows, M.GRID_D4)
    out = sample_b0(model, rows, SEED)
    model_res = model_residuals(rows, out)

    b0_cmp = compare_payload(
        "b0_vs_truth", model_res, truth_res, cells, cells,
        M.GRID_D4, SEED, mmd_points,
    )
    ref_cmp = compare_payload(
        "truth_vs_12353_val", truth_res, ref["res"], cells, ref["cells"],
        M.GRID_D4, SEED, mmd_points,
    )

    truth_stats = residual_stats(truth_res, cells, M.GRID_D4)
    b0_stats = residual_stats(model_res, cells, M.GRID_D4)
    flags = flags_stats(out["flags"])
    q_reco = np.asarray(out["q_reco"])
    gen_q = np.asarray(rows["gen_charge"])
    q_mismatch = int(np.count_nonzero(q_reco != gen_q.astype(q_reco.dtype)))
    n_nonfinite = {
        "truth": {k: int(np.count_nonzero(~np.isfinite(truth_res[k])))
                  for k in M.COMPONENTS},
        "b0": {k: int(np.count_nonzero(~np.isfinite(model_res[k])))
               for k in M.COMPONENTS},
    }

    payload = dict(base)
    payload.update({
        "status": "ok",
        "n_shards": info["n_shards"],
        "n_rows": info["n_rows"],
        "n_rows_pass_dxy": info["n_rows_pass_dxy"],
        "n_rows_cut_b": n,
        "files": info["files"],
        "manifest": {
            "path": rel(manifest_path) if manifest_path.exists() else None,
            "sha256": manifest_sha,
            "n_rows": man_n,
            "n_rows_pass_dxy": man_pass,
            "golden_values": manifest.get("golden_values"),
            "golden_values_sha256": manifest.get("golden_values_sha256"),
            "consistent_with_npz": manifest_consistent,
        },
        "golden": {
            "path": rel(golden_path) if golden_path.exists() else None,
            "sha256": (sha256_of(golden_path) if golden_path.exists() else None),
            "n_rows_total": (golden.get("n_rows", {}) or {}).get("total"),
            "n_rows_pass_dxy_total":
                (golden.get("n_rows_pass_dxy", {}) or {}).get("total"),
        },
        "cut": {
            "name": "pass_dxy_eq_1",
            "definition": "|dxy| < 0.05 cm",
            "split": "all (H6 subsets are not split; the split column is unused)",
            "n_used": n,
        },
        "truth_stats": truth_stats,
        "b0_stats": b0_stats,
        "flags": flags,
        "q_reco_mismatch": q_mismatch,
        "n_nonfinite": n_nonfinite,
        "params_sha256_matches_reference_meta": bool(
            params_sha == (ref.get("meta", {}) or {}).get("params_sha256")),
        "b0_vs_truth": b0_cmp,
        "truth_vs_12353_val": ref_cmp,
        "runtime_s": float(time.perf_counter() - t0),
    })
    log("%s: done in %.1f s; b0 offset med/max=%s/%s; ref mmd2 med=%s"
        % (rec["key"], payload["runtime_s"],
           b0_cmp["summary"]["offset"]["median"],
           b0_cmp["summary"]["offset"]["max"],
           ref_cmp["summary"]["mmd2"]["median"]))
    return payload


def cell_rows(payload: dict) -> list:
    rows = []
    for name in ("b0_vs_truth", "truth_vs_12353_val"):
        cmp = payload.get(name)
        if not cmp or "cells" not in cmp:
            continue
        for entry in cmp["cells"]:
            ks = entry["ks"]
            mmd = entry["mmd2"]
            rows.append({
                "record": payload["record"],
                "record_key": payload["record_key"],
                "comparison": name,
                "cell": entry["cell"],
                "label": entry["label"],
                "N_truth": entry["N_truth"],
                "N_model": entry["N_model"],
                "offset": entry["offset"],
                "width": entry["width"],
                "d_f3": entry["d_f3"],
                "d_f5": entry["d_f5"],
                "ks_r_k": ks["r_k"]["statistic"],
                "ks_r_k_p": ks["r_k"]["pvalue"],
                "ks_d_eta": ks["d_eta"]["statistic"],
                "ks_d_eta_p": ks["d_eta"]["pvalue"],
                "ks_d_phi": ks["d_phi"]["statistic"],
                "ks_d_phi_p": ks["d_phi"]["pvalue"],
                "mmd2": mmd["mmd2"],
                "mmd2_bandwidth": mmd["bandwidth"],
                "mmd2_n_a": mmd["n_a"],
                "mmd2_n_b": mmd["n_b"],
            })
    return rows


def summary_block(records: list, ref: dict) -> dict:
    per_record = []
    for payload in records:
        item = {
            "record": payload["record"],
            "record_key": payload["record_key"],
            "process": payload["process"],
            "status": payload["status"],
            "n_rows": payload.get("n_rows"),
            "n_rows_pass_dxy": payload.get("n_rows_pass_dxy"),
            "n_rows_cut_b": payload.get("n_rows_cut_b"),
        }
        if payload["status"] == "ok":
            item.update({
                "b0_vs_truth": payload["b0_vs_truth"]["summary"],
                "truth_vs_12353_val": payload["truth_vs_12353_val"]["summary"],
                "truth_stats_r_k": payload["truth_stats"]["r_k"],
                "b0_stats_r_k": payload["b0_stats"]["r_k"],
                "flags": payload["flags"],
            })
        else:
            item["reason"] = payload.get("reason")
        per_record.append(item)
    ok = [p for p in records if p["status"] == "ok"]
    return {
        "records_total": len(records),
        "records_ok": len(ok),
        "records_missing": [p["record_key"] for p in records
                            if p["status"] == "missing"],
        "records_failed": [p["record_key"] for p in records
                           if p["status"] == "failed"],
        "reference": {
            "path": ref["path"],
            "sha256": ref["sha256"],
            "n": ref["n"],
            "dataset": ref.get("meta", {}).get("dataset"),
            "split": "val",
            "cut": "pass_dxy_eq_1",
        },
        "per_record": per_record,
    }

def check_only(recs: list, params_path: Path, ref_path: Path) -> int:
    ok = True
    if params_path.is_file():
        print("PARAMS READY %s" % rel(params_path))
    else:
        print("PARAMS MISSING %s" % params_path)
        ok = False
    if ref_path.is_file():
        print("REFERENCE READY %s" % rel(ref_path))
    else:
        print("REFERENCE MISSING %s" % ref_path)
        ok = False
    for rec in recs:
        ddir = record_dir(rec)
        parts = sorted(ddir.glob("part-*.npz"))
        if parts:
            print("RECORD READY %s shards=%d" % (rec["key"], len(parts)))
        else:
            print("RECORD MISSING %s" % rec["key"])
            ok = False
    print("READY" if ok else "NOT_READY")
    return 0 if ok else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="H6b: B0 cross-process evaluation (12354-12357) vs truth "
                    "and subset truth vs the 12353 val truth.")
    ap.add_argument("--records", default="all",
                    help="comma separated record ids or record keys (default all)")
    ap.add_argument("--out", default=str(OUT), help="output JSON path")
    ap.add_argument("--params", default=str(PARAMS),
                    help="frozen B0 parameter JSON (default repo/artifacts/...)")
    ap.add_argument("--reference", default=str(REFERENCE),
                    help="cached 12353 val truth npz (default verify/T6/cache_h4/...)")
    ap.add_argument("--mmd-max-points", type=int, default=MMD_POINTS,
                    help="max points per side for the per-cell MMD^2 (default 5000)")
    ap.add_argument("--check-only", action="store_true",
                    help="only report whether the parameters, the reference cache "
                         "and the subset shards are present")
    args = ap.parse_args(argv)

    recs = select_records(args.records)
    params_path = Path(args.params)
    ref_path = Path(args.reference)
    if args.check_only:
        return check_only(recs, params_path, ref_path)
    if not params_path.is_file():
        raise SystemExit("B0 parameter file not found: %s" % params_path)
    if not ref_path.is_file():
        raise SystemExit("reference truth cache not found: %s" % ref_path)

    from otus_fastsim.models.b0_gauss import from_params_json

    mmd_points = int(args.mmd_max_points)
    if mmd_points < 1:
        raise SystemExit("--mmd-max-points must be >= 1")

    log("loading reference truth %s" % rel(ref_path))
    ref = load_reference(ref_path)
    params_sha = sha256_of(params_path)
    model = from_params_json(str(params_path))
    params_block = {
        "path": rel(params_path),
        "sha256": params_sha,
        "size_bytes": int(params_path.stat().st_size),
        "model_id": getattr(model, "model_id", "b0_gauss"),
        "params_version": getattr(model, "params_version", None),
        "schema_version": getattr(model, "schema_version", None),
        "source_dataset": getattr(model, "dataset", None),
        "source_manifest_sha256": getattr(model, "dataset_manifest_sha256", None),
        "cut": getattr(model, "cut", None),
        "rk_sample": getattr(model, "rk_sample", None),
        "grid": getattr(model, "grid_summary", None),
        "note": "frozen sim12353 train cut-B parameters; not refitted on the H6 "
                "subsets (task book H6 / lead H6 spec)",
    }
    ref_meta = ref.get("meta", {}) or {}
    reference_block = {
        "path": ref["path"],
        "meta_path": ref["meta_path"],
        "sha256": ref["sha256"],
        "size_bytes": ref["size_bytes"],
        "n": ref["n"],
        "dataset": ref_meta.get("dataset"),
        "split": "val",
        "cut": "pass_dxy_eq_1",
        "seed": ref_meta.get("seed"),
        "n_val_rows": ref_meta.get("n_val_rows"),
        "params_sha256": ref_meta.get("params_sha256"),
        "note": "cached H4 truth residuals of sim12353_muons_v1 val rows with "
                "pass_dxy == 1; used as the reference for the subset truth "
                "comparison (truth_b side).",
    }

    records = []
    for rec in recs:
        try:
            payload = evaluate_record(rec, model, ref, params_sha, mmd_points)
        except Exception as exc:  # keep going: one broken subset is not fatal
            log("FAILED %s: %s" % (rec["key"], exc))
            payload = {
                "record": rec["record"],
                "record_key": rec["key"],
                "process": rec["process"],
                "title": rec["title"],
                "path": rel(record_dir(rec)),
                "status": "failed",
                "reason": str(exc),
            }
        records.append(payload)
        if payload["status"] != "ok":
            log("%s: %s" % (rec["key"], payload["status"]))
        time.sleep(0.05)

    cell_table = []
    for payload in records:
        if payload["status"] == "ok":
            cell_table.extend(cell_rows(payload))

    payload = {
        "task": "H6",
        "title": "B0 per-cell Gaussian baseline on cross-process muon subsets "
                 "(12354 TTbar, 12355/12356/12357 W1/W2/W3 JetsToLNu) vs truth; "
                 "subset truth vs the sim12353 val truth",
        "schema_version": "h6_b0_crossprocess_v1",
        "generated_at_utc": utcnow(),
        "git_commit": git_commit(),
        "dataset_root": rel(DATASET_ROOT),
        "params": params_block,
        "reference": reference_block,
        "seed": SEED,
        "mmd_max_points": mmd_points,
        "sampling": {
            "model": "B0Gauss.from_params_json",
            "z": "torch.randn((n, 3), generator seeded on CPU)",
            "seed": SEED,
            "note": "one draw per subset; gen_pt/gen_eta/gen_phi/gen_charge are "
                    "the gen-level inputs, identical to the H4 evaluation",
        },
        "cut": {
            "name": "pass_dxy_eq_1",
            "definition": "|dxy| < 0.05 cm",
            "note": "口径 B; applied to the reco muon dxy column of each subset",
        },
        "records": records,
        "cell_table": cell_table,
        "summary": summary_block(records, ref),
        "notes": [
            "H6 subsets are cross-process test samples: their split column is "
            "kept only for format compatibility and is not used; every selected "
            "row is available for evaluation (task book H6; R3).",
            "The 12353 test split is never read by this script.",
            "B0 parameters come from sim12353 train cut B and are not refitted.",
            "B0 inputs are the gen-level quantities of the subset; the noise z is "
            "drawn once with seed 20261106.",
            "The reference truth side is the cached 12353 val cut-B truth "
            "(1,401,582 rows); no bootstrap is used because each subset truth has "
            "only a few 1e5 rows and is compared with the full reference.",
            "Per-cell MMD^2 uses at most 5000 points per side (deterministic "
            "subsample with seed 20261106).",
        ],
    }
    out_path = Path(args.out)
    write_json(out_path, payload)
    ok = all(p["status"] == "ok" for p in records)
    log("done: %d/%d records ok; out=%s"
        % (sum(1 for p in records if p["status"] == "ok"), len(records), rel(out_path)))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
