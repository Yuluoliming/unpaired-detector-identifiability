# -*- coding: utf-8 -*-
"""T7a J5: download verification and derive-set summary artefacts.

Two outputs:
  * verify/T7a/J5_download.json      -- the four cross-process ROOT files:
    size, expected/got adler32, download wall time and mean speed, disk-space
    bookkeeping (first observed free space and final free space, with the
    caveat that the first observation was taken 2 min after the downloads
    started), plus an independent adler32 re-check when available;
  * verify/T7a/J5_derive_full.json   -- per-record summary of the derived full
    datasets work/datasets/sim1235x_muons_full_v1/<key>/ (rows, caliber A/B
    rows, events read, tree entries, shards, size, timings, golden sha256,
    column-schema check against sim12353_muons_v1).

Independent adler32 re-check (reads the four files again, ~33 GB):
    py -3.10 code/t7a_j5_post.py --adler
writes verify/T7a/J5_adler_independent.json; the default run merges it in when
present.

    py -3.10 code/t7a_j5_post.py
"""
import argparse
import hashlib
import json
import os
import sys
import time
import zlib
from datetime import datetime, timezone

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RAW_ROOT = os.path.join(ROOT, "data", "mc_raw")
FULL_ROOT = os.path.join(ROOT, "work", "datasets", "sim1235x_muons_full_v1")
OUT_DIR = os.path.join(ROOT, "verify", "T7a")
DL_JSON = os.path.join(OUT_DIR, "J5_download.json")
DERIVE_JSON = os.path.join(OUT_DIR, "J5_derive_full.json")
ADLER_JSON = os.path.join(OUT_DIR, "J5_adler_independent.json")
RECORDS = [("12354", "TTbar.root", "TTbar"),
           ("12355", "W1JetsToLNu.root", "W1JetsToLNu"),
           ("12356", "W2JetsToLNu.root", "W2JetsToLNu"),
           ("12357", "W3JetsToLNu.root", "W3JetsToLNu")]
# first observation of the target drive free space, taken at 17:52:55 local
# (UTC-8) while the four downloads were already running; part sizes at that
# instant are recorded so the pre-download free space can be estimated.
FIRST_OBS = {
    "at_local": "2026-11-06T17:52:55-08:00",
    "free_bytes": 188746924032,
    "part_bytes": {"12354": 687865856, "12355": 788529152,
                   "12356": 2181038080, "12357": 377487360},
}
CHUNK = 16 << 20


def load_json(path):
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


def dump_json(path, doc):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(doc, fh, ensure_ascii=False, indent=1)
    return os.path.getsize(path)


def utcnow():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def record_meta(record):
    doc = load_json(os.path.join(ROOT, "data_inventory", "raw",
                                 "record_%s.json" % record))
    f = doc["metadata"]["_files"][0]
    return f


def adler32_file(path):
    value = 1
    total = 0
    t0 = time.time()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(CHUNK)
            if not block:
                break
            value = zlib.adler32(block, value)
            total += len(block)
    return value & 0xFFFFFFFF, total, time.time() - t0


def adler_mode():
    doc = {
        "schema": "t7a_j5_adler_independent_v1",
        "generated_by": "code/t7a_j5_post.py --adler",
        "generated_at_utc": utcnow(),
        "note": "independent adler32 re-read of the four downloaded files "
                "(separate from the verification already done by "
                "code/t7a_download.py at the end of each download)",
        "files": {}, "n_ok": 0, "n_files": 0,
    }
    for record, key, title in RECORDS:
        path = os.path.join(RAW_ROOT, record, key)
        f = record_meta(record)
        expected = int(f["checksum"].split(":", 1)[1], 16)
        t0 = time.time()
        got, nbytes, dur = adler32_file(path)
        ok = (got == expected) and (nbytes == int(f["size"]))
        doc["files"][record] = {
            "key": key, "title": title,
            "path": os.path.relpath(path, ROOT).replace("\\", "/"),
            "size_bytes": nbytes, "expected_size_bytes": int(f["size"]),
            "size_ok": nbytes == int(f["size"]),
            "adler32_expected": "0x%08x" % expected,
            "adler32_got": "0x%08x" % got,
            "adler32_ok": bool(got == expected),
            "ok": bool(ok),
            "hash_duration_s": round(dur, 1),
            "hash_speed_MBps": round(nbytes / 1e6 / max(dur, 1e-9), 2),
        }
        doc["n_files"] += 1
        doc["n_ok"] += int(ok)
        print("[%s] independent adler32 %s (%.1f s, %.0f MB/s)"
              % (record, "OK" if ok else "MISMATCH", dur,
                 nbytes / 1e6 / max(dur, 1e-9)), flush=True)
    doc["total_bytes"] = sum(v["size_bytes"] for v in doc["files"].values())
    doc["all_ok"] = doc["n_ok"] == doc["n_files"]
    dump_json(ADLER_JSON, doc)
    print("wrote %s" % ADLER_JSON, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adler", action="store_true")
    args = ap.parse_args()
    if args.adler:
        return adler_mode()

    os.makedirs(OUT_DIR, exist_ok=True)
    adler_ind = load_json(ADLER_JSON) if os.path.exists(ADLER_JSON) else None
    import shutil
    final_free = shutil.disk_usage("C:\\").free
    final_at = utcnow()

    dl = {
        "schema": "t7a_j5_download_v1",
        "generated_by": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j5_post.py",
        "generated_at_utc": final_at,
        "description": "Download of the four cross-process reduced-NanoAOD "
                       "files for T7a J5 (82,142,903 events, 32.967 GB), from "
                       "CERN Open Data EOS over HTTPS with Range resume and "
                       "adler32 verification.",
        "target_dir": "data/mc_raw/<record>/<key>",
        "download_script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_download.py",
        "records": {}, "totals": {},
    }
    records = {}
    for record, key, title in RECORDS:
        f = record_meta(record)
        path = os.path.join(RAW_ROOT, record, key)
        dpath = path + ".download.json"
        d = load_json(dpath) if os.path.exists(dpath) else {}
        size_on_disk = os.path.getsize(path) if os.path.exists(path) else None
        rec = {
            "record": record, "title": title, "key": key,
            "expected_size_bytes": int(f["size"]),
            "expected_adler32": f["checksum"],
            "size_bytes": size_on_disk,
            "size_ok": size_on_disk == int(f["size"]),
            "download": d,
            "state": d.get("state"),
            "adler32_ok": bool(d.get("adler32_ok", False)),
            "duration_s": d.get("duration_s"),
            "mean_speed_MBps": d.get("mean_speed_MBps"),
            "resume_prefix_s": d.get("resume_prefix_s"),
            "verify_s": d.get("verify_s"),
            "attempts": d.get("attempts"),
        }
        if adler_ind and record in adler_ind.get("files", {}):
            rec["independent_adler32"] = adler_ind["files"][record]
        records[record] = rec
        dl["records"][record] = rec

    durations = [r["duration_s"] for r in records.values()
                 if isinstance(r.get("duration_s"), (int, float))]
    speeds = [r["mean_speed_MBps"] for r in records.values()
              if isinstance(r.get("mean_speed_MBps"), (int, float))]
    total_bytes = sum(r["size_bytes"] or 0 for r in records.values())
    part_bytes = sum(FIRST_OBS["part_bytes"].values())
    pre_free = FIRST_OBS["free_bytes"] + part_bytes
    dl["totals"] = {
        "n_records": len(records),
        "n_events": 82142903,
        "size_bytes": total_bytes,
        "size_GB_decimal": round(total_bytes / 1e9, 3),
        "expected_size_bytes": sum(r["expected_size_bytes"] for r in records.values()),
        "all_size_ok": all(r["size_ok"] for r in records.values()),
        "all_adler32_ok": all(r["adler32_ok"] for r in records.values()),
        "max_duration_s": max(durations) if durations else None,
        "sum_duration_s": round(sum(durations), 1) if durations else None,
        "mean_speed_MBps_mean_of_files": round(sum(speeds) / len(speeds), 2) if speeds else None,
        "aggregate_speed_MBps_sum": round(sum(speeds), 2) if speeds else None,
    }
    dl["disk"] = {
        "drive": "C:",
        "first_observation_at_local": FIRST_OBS["at_local"],
        "first_observation_free_bytes": FIRST_OBS["free_bytes"],
        "first_observation_part_bytes": sum(FIRST_OBS["part_bytes"].values()),
        "first_observation_note": "downloads started 2026-11-06 17:50:41 local; "
                                  "the first free-space observation is 2.2 min later, "
                                  "with 4.03 GB already written; pre-download free "
                                  "space is therefore estimated, not measured directly",
        "pre_download_free_estimate_bytes": pre_free,
        "final_free_bytes": final_free,
        "final_observed_at_utc": final_at,
        "observed_free_delta_bytes": final_free - FIRST_OBS["free_bytes"],
        "downloaded_bytes": total_bytes,
        "implied_other_usage_bytes": (
            FIRST_OBS["free_bytes"] - final_free) - total_bytes,
    }
    n = dump_json(DL_JSON, dl)
    print("wrote %s (%d B)" % (DL_JSON, n), flush=True)

    # ---------------- derive summary ----------------
    if not os.path.isdir(FULL_ROOT):
        print("derive root not present yet: %s" % FULL_ROOT, flush=True)
        return 0
    der = {
        "schema": "t7a_j5_derive_full_v1",
        "generated_by": "code/t7a_derive_full.py (written by code/t7a_j5_post.py)",
        "generated_at_utc": utcnow(),
        "description": "Full-record cross-process derived muon datasets "
                       "(sim1235x_muons_full_v1), same selection/columns as "
                       "sim12353_muons_v1; no train/val/test split is applied "
                       "(the split column is carried but unused).",
        "out_root": "D:/otus_program_data/otus_fastsim/datasets/sim1235x_muons_full_v1",
        "records": {}, "totals": {},
    }
    ref_man = load_json(os.path.join(ROOT, "work", "datasets",
                                     "sim12353_muons_v1", "manifest.json"))
    ref_cols = [(c["name"], c["dtype"]) for c in ref_man["columns"]]
    all_rows = all_pass = all_events = all_size = 0
    all_wall = 0.0
    for record, key, title in RECORDS:
        keydir = os.path.join(FULL_ROOT, "%s_%s" % (record, title))
        man_path = os.path.join(keydir, "manifest.json")
        if not os.path.exists(man_path):
            der["records"]["%s_%s" % (record, title)] = {"state": "missing"}
            continue
        man = load_json(man_path)
        gol_path = os.path.join(keydir, "golden_values.json")
        golden = load_json(gol_path)
        with open(gol_path, "rb") as fh:
            golden_sha = hashlib.sha256(fh.read()).hexdigest()
        cols = [(c["name"], c["dtype"]) for c in man["columns"]]
        entry = {
            "record": man["record"], "key": man["record_key"], "title": title,
            "dir": os.path.relpath(keydir, ROOT).replace("\\", "/"),
            "n_rows": man["n_rows"],
            "n_rows_cut_a": man.get("n_rows_cut_a"),
            "n_rows_cut_b": man.get("n_rows_cut_b"),
            "n_rows_pass_dxy": man["n_rows_pass_dxy"],
            "n_events_processed": man["source"]["n_events_processed"],
            "tree_num_entries": man["source"]["tree_num_entries"],
            "entry_stop": man["source"].get("entry_stop"),
            "source_size_bytes": man["source"]["size_bytes"],
            "source_adler32": man["source"].get("adler32"),
            "source_adler32_ok": man["source"].get("adler32_ok"),
            "n_shards": man["n_shards"],
            "shards": [{"file": s["file"], "rows": s["rows"],
                        "size_bytes": s["size_bytes"], "sha256": s["sha256"]}
                       for s in man["shards"]],
            "total_size_bytes": man["total_size_bytes"],
            "timing": man["timing"],
            "golden_values_sha256": golden_sha,
            "golden_sha_matches_manifest": golden_sha == man.get("golden_values_sha256"),
            "columns_equal_12353_v1": (cols == ref_cols),
            "self_checks": man.get("self_checks"),
            "split_used": man.get("split", {}).get("used"),
            "changes_vs_12353_v1": man.get("changes_vs_12353_v1"),
            "changes_vs_t6_prefix": man.get("changes_vs_t6_prefix"),
        }
        der["records"]["%s_%s" % (record, title)] = entry
        all_rows += man["n_rows"]
        all_pass += man["n_rows_pass_dxy"]
        all_events += man["source"]["n_events_processed"]
        all_size += man["total_size_bytes"]
        all_wall += man["timing"].get("total_wall_s", 0.0)
    der["reference"] = {
        "dataset": "sim12353_muons_v1",
        "n_rows": ref_man["n_rows"],
        "n_rows_pass_dxy": ref_man["n_rows_pass_dxy"],
        "columns": len(ref_cols),
        "source": ref_man["source"].get("uri") or ref_man["source"].get("path"),
    }
    der["totals"] = {
        "n_records": len([r for r in der["records"].values()
                          if r.get("n_rows") is not None]),
        "n_rows": all_rows,
        "n_rows_pass_dxy": all_pass,
        "n_rows_pass_dxy_fraction": round(all_pass / all_rows, 6) if all_rows else None,
        "n_events_processed": all_events,
        "total_size_bytes": all_size,
        "total_size_GB_decimal": round(all_size / 1e9, 3),
        "total_wall_s_sum_of_records": round(all_wall, 1),
        "all_columns_equal_12353_v1": all(
            r.get("columns_equal_12353_v1", False)
            for r in der["records"].values() if r.get("n_rows") is not None),
        "all_golden_sha_match": all(
            r.get("golden_sha_matches_manifest", False)
            for r in der["records"].values() if r.get("n_rows") is not None),
        "all_source_adler32_ok": all(
            r.get("source_adler32_ok", False)
            for r in der["records"].values() if r.get("n_rows") is not None),
    }
    n = dump_json(DERIVE_JSON, der)
    print("wrote %s (%d B)" % (DERIVE_JSON, n), flush=True)
    print(json.dumps(der["totals"], indent=1), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
