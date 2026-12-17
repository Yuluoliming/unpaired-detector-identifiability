# -*- coding: utf-8 -*-
"""Independent read-in QC for the T4c K4 merge products (smoke snapshot).

Checks, per (state, subset):
  * npz keys: 15 numeric columns + their <state>__ copies, all float64, same length;
  * row count equals manifest qc.n_rows, production.n_stored and sum(batch.stored);
  * sum(batch.csv_rows) equals the row count (protects the per-batch slicing);
  * sum(w) / sum(w^2) equal manifest qc.weight_sum / weight_sum2 and
    production.sumw_stored / sumw2_stored;
  * npz sha256 equals manifest.npz.sha256;
  * prefixed and unprefixed columns are identical;
  * q1,q2 in {-1,+1}, q1*q2 == -1, weight finite and > 0, all physics columns finite;
  * batch csv files exist and their sha256 equals batch.csv_sha256.
The script only reads work/priors/biased_v1; it writes
work/t4c_k56_work/smoke_inputs_check.json.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
BIAS_DIR = os.path.join(ROOT, "work", "priors", "biased_v1")
OUT = os.path.join(HERE, "smoke_inputs_check.json")
SUFFIX = os.environ.get("T4C_VARIANT_SUFFIX", "_smoke")
STATES = ("jpsi", "psi2s", "ups1s")
SUBSETS = ("nofsr", "fsr")
COLS = ("m", "pt", "y", "pt1", "eta1", "phi1", "q1", "pt2", "eta2",
        "phi2", "q2", "m_onium", "n_fsr_gamma", "e_fsr_gamma_sum", "weight")


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def check_one(state, subset):
    stem = "%s_%s_biased_v1%s" % (state, subset, SUFFIX)
    npz_path = os.path.join(BIAS_DIR, stem + ".npz")
    man_path = os.path.join(BIAS_DIR, stem + "_manifest.json")
    bat_path = os.path.join(BIAS_DIR, stem + "_batches.json")
    rec = {"state": state, "subset": subset, "stem": stem,
           "paths": {"npz": os.path.relpath(npz_path, ROOT),
                     "manifest": os.path.relpath(man_path, ROOT),
                     "batches": os.path.relpath(bat_path, ROOT)},
           "errors": [], "warnings": []}
    for p in (npz_path, man_path, bat_path):
        if not os.path.exists(p):
            rec["errors"].append("missing file: %s" % os.path.relpath(p, ROOT))
    if rec["errors"]:
        rec["ok"] = False
        return rec

    with open(man_path, "r", encoding="utf-8") as f:
        man = json.load(f)
    with open(bat_path, "r", encoding="utf-8") as f:
        bat = json.load(f)
    with np.load(npz_path, allow_pickle=False) as z:
        data = {k: z[k] for k in z.files}

    n = len(data["m"]) if "m" in data else 0
    rec["n_rows"] = n
    rec["npz_sha256"] = sha256_file(npz_path)
    rec["npz_size_bytes"] = os.path.getsize(npz_path)
    rec["n_keys"] = len(data)
    rec["dtypes"] = sorted(set(str(v.dtype) for v in data.values()))
    rec["keys"] = sorted(data)

    expected = list(COLS) + ["%s__%s" % (state, c) for c in COLS]
    missing = [k for k in expected if k not in data]
    extra = [k for k in data if k not in expected]
    if missing:
        rec["errors"].append("missing npz keys: %s" % missing)
    if extra:
        rec["warnings"].append("unexpected npz keys: %s" % extra)
    bad_len = {k: len(v) for k, v in data.items() if len(v) != n}
    if bad_len:
        rec["errors"].append("length mismatch vs m: %s" % bad_len)
    bad_dtype = {k: str(v.dtype) for k, v in data.items() if v.dtype != np.float64}
    if bad_dtype:
        rec["errors"].append("non-float64 keys: %s" % bad_dtype)

    mism = []
    for c in COLS:
        a = data.get(c)
        b = data.get("%s__%s" % (state, c))
        if a is None or b is None or len(a) != len(b):
            continue
        d = float(np.max(np.abs(a - b))) if n else 0.0
        if d != 0.0:
            mism.append({c: d})
    if mism:
        rec["errors"].append("prefixed columns differ: %s" % mism)

    # physics sanity
    if n:
        q1, q2 = data["q1"], data["q2"]
        w = data["weight"]
        rec["q1_values"] = sorted(set(np.unique(q1).tolist()))
        rec["q2_values"] = sorted(set(np.unique(q2).tolist()))
        if not set(np.unique(q1).tolist()) <= {-1.0, 1.0}:
            rec["errors"].append("q1 outside {-1,+1}")
        if not set(np.unique(q2).tolist()) <= {-1.0, 1.0}:
            rec["errors"].append("q2 outside {-1,+1}")
        if not np.all(q1 * q2 == -1.0):
            rec["errors"].append("q1*q2 != -1 for %d rows" % int(np.sum(q1 * q2 != -1.0)))
        wmin, wmax = float(np.min(w)), float(np.max(w))
        rec["weight_min"] = wmin
        rec["weight_max"] = wmax
        if not np.all(np.isfinite(w)):
            rec["errors"].append("non-finite weight")
        if not np.all(w > 0):
            rec["errors"].append("non-positive weight (%d rows)" % int(np.sum(w <= 0)))
        nonfinite = {}
        for c in COLS:
            if c in ("n_fsr_gamma",):
                if not np.all(np.isfinite(data[c])):
                    nonfinite[c] = 0
                continue
            v = data[c]
            k = int(np.sum(~np.isfinite(v)))
            if k:
                nonfinite[c] = k
        if nonfinite:
            rec["errors"].append("non-finite physics columns: %s" % nonfinite)
        rec["sum_w"] = float(np.sum(w))
        rec["sum_w2"] = float(np.sum(w * w))
        rec["n_eff"] = rec["sum_w"] ** 2 / rec["sum_w2"] if rec["sum_w2"] > 0 else None
        rec["max_abs_eta_muon"] = float(max(np.max(np.abs(data["eta1"])), np.max(np.abs(data["eta2"]))))
        rec["min_pt_muon"] = float(min(np.min(data["pt1"]), np.min(data["pt2"])))
        rec["max_abs_y"] = float(np.max(np.abs(data["y"])))
        rec["m_min"] = float(np.min(data["m"]))
        rec["m_max"] = float(np.max(data["m"]))

    # manifest cross-checks
    qc = man.get("qc", {})
    prod = man.get("production", {})
    checks = {
        "n_rows_eq_qc_n_rows": n == qc.get("n_rows"),
        "n_rows_eq_production_n_stored": n == prod.get("n_stored"),
        "n_eff_eq_qc_n_eff_total": (n == 0) or abs(rec.get("n_eff", 0) - qc.get("n_eff_total", float("nan"))) <= 1e-6 * max(1.0, abs(qc.get("n_eff_total", 1.0))),
        "sum_w_eq_qc_weight_sum": (n == 0) or abs(rec.get("sum_w", 0) - qc.get("weight_sum", float("nan"))) <= 1e-6 * max(1.0, abs(qc.get("weight_sum", 1.0))),
        "sum_w2_eq_qc_weight_sum2": (n == 0) or abs(rec.get("sum_w2", 0) - qc.get("weight_sum2", float("nan"))) <= 1e-6 * max(1.0, abs(qc.get("weight_sum2", 1.0))),
        "sum_w_eq_production_sumw_stored": (n == 0) or abs(rec.get("sum_w", 0) - prod.get("sumw_stored", float("nan"))) <= 1e-6 * max(1.0, abs(prod.get("sumw_stored", 1.0))),
        "sum_w2_eq_production_sumw2_stored": (n == 0) or abs(rec.get("sum_w2", 0) - prod.get("sumw2_stored", float("nan"))) <= 1e-6 * max(1.0, abs(prod.get("sumw2_stored", 1.0))),
        "sha256_eq_manifest": rec["npz_sha256"] == (man.get("npz") or {}).get("sha256"),
        "manifest_columns_eq_expected": list(man.get("columns", [])) == list(COLS),
        "manifest_npz_keys_eq_actual": sorted(man.get("npz_keys", [])) == sorted(data),
        "suffix_eq_expected": (man.get("merge_options") or {}).get("suffix") == SUFFIX,
        "complete_batches_only": bool((man.get("merge_options") or {}).get("complete_batches_only")),
        "n_incomplete_csv_lines_skipped_zero": qc.get("n_incomplete_csv_lines_skipped", None) == 0,
    }
    rec["manifest_checks"] = checks
    for k, ok in checks.items():
        if not ok:
            rec["errors"].append("manifest check failed: %s" % k)

    batches = bat.get("batches", [])
    rec["n_batches_batches_json"] = len(batches)
    rec["n_batches_manifest"] = prod.get("n_batches")
    if len(batches) != prod.get("n_batches"):
        rec["errors"].append("batch count %d != production.n_batches %r" % (len(batches), prod.get("n_batches")))
    sum_stored = sum(int(b.get("stored", 0)) for b in batches)
    sum_csv_rows = sum(int(b.get("csv_rows", 0)) for b in batches)
    rec["sum_batch_stored"] = sum_stored
    rec["sum_batch_csv_rows"] = sum_csv_rows
    if sum_stored != n:
        rec["errors"].append("sum(batch.stored)=%d != n_rows=%d" % (sum_stored, n))
    if sum_csv_rows != n:
        rec["errors"].append("sum(batch.csv_rows)=%d != n_rows=%d (per-batch slicing would misalign)" % (sum_csv_rows, n))
    seeds = [int(b["seed"]) for b in batches]
    rec["seeds"] = [min(seeds), max(seeds)] if seeds else []
    rec["n_unique_seeds"] = len(set(seeds))
    if len(set(seeds)) != len(seeds):
        rec["errors"].append("duplicate seeds in batches")
    rec["batches_sorted_by_seed"] = seeds == sorted(seeds)

    bad_csv = []
    for b in batches:
        p = b.get("csv")
        if not p:
            bad_csv.append({"tag": b.get("tag"), "reason": "no csv path"})
            continue
        ap = p if os.path.isabs(p) else os.path.join(ROOT, p)
        if not os.path.exists(ap):
            bad_csv.append({"tag": b.get("tag"), "reason": "missing %s" % p})
            continue
        got = sha256_file(ap)
        if got != b.get("csv_sha256"):
            bad_csv.append({"tag": b.get("tag"), "reason": "sha256 mismatch"})
    rec["n_csv_checked"] = len(batches)
    if bad_csv:
        rec["errors"].append("csv checks failed: %s" % bad_csv[:5])
    rec["ok"] = not rec["errors"]
    return rec


def main():
    out = {"task": "T4c K5/K6 smoke input read-in QC",
           "generated_at_utc": __import__("datetime").datetime.utcnow().strftime("%Y-%m-%dT%H:%M:%SZ"),
           "script": os.path.relpath(os.path.abspath(__file__), ROOT),
           "suffix": SUFFIX, "root": ROOT, "files": []}
    for state in STATES:
        for subset in SUBSETS:
            rec = check_one(state, subset)
            out["files"].append(rec)
            print("%-16s %-6s ok=%-5s n=%-7s batches=%-4s %s" % (
                state, subset, rec.get("ok"), rec.get("n_rows"),
                rec.get("n_batches_batches_json"), ("; ".join(rec["errors"]) if rec["errors"] else "")))
    out["summary"] = {
        "n_files": len(out["files"]),
        "n_ok": sum(1 for r in out["files"] if r.get("ok")),
        "all_ok": all(r.get("ok") for r in out["files"]),
        "errors": {r["stem"]: r["errors"] for r in out["files"] if r["errors"]},
    }
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=1, sort_keys=False)
        f.write("\n")
    print("wrote", OUT)
    print("all_ok =", out["summary"]["all_ok"], "(%d/%d)" % (out["summary"]["n_ok"], out["summary"]["n_files"]))
    return 0 if out["summary"]["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
