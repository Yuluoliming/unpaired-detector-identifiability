# -*- coding: utf-8 -*-
"""T7a J5.2: download the four cross-process ROOT files from CERN Open Data.

Records 12354 (TTbar), 12355/12356/12357 (W1/2/3JetsToLNu).  The files are
served by EOS over HTTPS; the public endpoint presents a self-signed certificate
chain, so verification is disabled for read-only access (same policy as
code/eos_remote.py, recorded there in T1/T3).

Downloads are resumable (`*.part` + checkpoint), and each completed file is
checked against the adler32 value stored in data_inventory/raw/record_<id>.json.
On mismatch the file is re-downloaded once; a second mismatch is BLOCKED.

Usage:
    python code/t7a_download.py --record 12354
    python code/t7a_download.py --all
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zlib
from datetime import datetime, timezone

import requests
import urllib3

urllib3.disable_warnings()
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHUNK = 8 << 20
CHECKPOINT_BYTES = 256 << 20


def record_meta(record: str) -> dict:
    path = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw", "record_%s.json" % record)
    with open(path, encoding="utf-8") as fh:
        doc = json.load(fh)
    f = doc["metadata"]["_files"][0]
    uri = f["uri"]
    https = "https://" + uri[len("root://"):] if uri.startswith("root://") else uri
    https = https.replace("https://eospublic.cern.ch//", "https://eospublic.cern.ch//")
    checksum = f["checksum"]
    assert checksum.startswith("adler32:"), checksum
    return {
        "record": record,
        "key": f["key"],
        "uri": uri,
        "https_url": https,
        "size": int(f["size"]),
        "adler32_hex": checksum.split(":", 1)[1].lower(),
        "adler32_expected": int(checksum.split(":", 1)[1], 16),
        "checksum": checksum,
    }


def adler32_prefix(path: str, stop: int) -> int:
    """adler32 of the first `stop` bytes of `path` (streaming)."""
    value = 1
    remaining = stop
    with open(path, "rb") as fh:
        while remaining > 0:
            block = fh.read(min(CHUNK, remaining))
            if not block:
                raise IOError("file shorter than %d bytes: %s" % (stop, path))
            value = zlib.adler32(block, value)
            remaining -= len(block)
    return value & 0xFFFFFFFF


def download(rec: dict, out_root: str, retry_policy: int = 1) -> dict:
    out_dir = os.path.join(out_root, rec["record"])
    os.makedirs(out_dir, exist_ok=True)
    final = os.path.join(out_dir, rec["key"])
    part = final + ".part"
    meta_path = final + ".download.json"
    total = rec["size"]

    attempts = 0
    while True:
        attempts += 1
        # ---- resume point -------------------------------------------------
        have = os.path.getsize(part) if os.path.exists(part) else 0
        t0 = time.time()
        adler = adler32_prefix(part, have) if have else 1
        t_hash = time.time() - t0
        if have:
            print("[%s] resuming at %.2f GB (adler of prefix computed in %.0f s)"
                  % (rec["record"], have / 1e9, t_hash), flush=True)
        else:
            print("[%s] starting %.3f GB download" % (rec["record"], total / 1e9),
                  flush=True)

        session = requests.Session()
        session.verify = False
        headers = {"Range": "bytes=%d-" % have} if have else {}
        t_start = time.time()
        bytes_new = 0
        last_log = t_start
        last_ckpt = t_start
        mode = "ab" if have else "wb"
        try:
            with session.get(rec["https_url"], headers=headers, stream=True,
                             timeout=180) as resp:
                if resp.status_code not in (200, 206):
                    raise IOError("HTTP %s for %s" % (resp.status_code, rec["https_url"]))
                with open(part, mode) as fh:
                    for block in resp.iter_content(chunk_size=CHUNK):
                        if not block:
                            continue
                        fh.write(block)
                        adler = zlib.adler32(block, adler)
                        bytes_new += len(block)
                        now = time.time()
                        if now - last_log > 60:
                            got = os.path.getsize(part)
                            speed = bytes_new / max(1e-9, now - t_start)
                            print("[%s] %.2f/%.2f GB  %.1f MB/s  elapsed %.0f s"
                                  % (rec["record"], got / 1e9, total / 1e9,
                                     speed / 1e6, now - t_start), flush=True)
                            last_log = now
                        if now - last_ckpt > 300:
                            last_ckpt = now
                            with open(meta_path, "w", encoding="utf-8") as mh:
                                json.dump({"record": rec["record"], "bytes": None,
                                           "state": "downloading",
                                           "updated_at_utc": datetime.now(timezone.utc).isoformat()},
                                          mh)
        except (requests.RequestException, IOError) as exc:
            print("[%s] download interrupted: %r" % (rec["record"], exc), flush=True)
            session.close()
            if os.path.exists(part) and os.path.getsize(part) >= total:
                pass  # fall through to verification
            else:
                if attempts > 6:
                    raise
                time.sleep(3.0 * attempts)
                continue
        session.close()

        size = os.path.getsize(part)
        if size < total:
            print("[%s] incomplete: %d / %d bytes; resuming" % (rec["record"], size, total), flush=True)
            if attempts > 6:
                raise IOError("download kept failing: %s" % rec["key"])
            time.sleep(3.0 * attempts)
            continue

        # ---- verify -------------------------------------------------------
        t_v0 = time.time()
        adler = adler32_prefix(part, size)
        t_verify = time.time() - t_v0
        ok = (adler & 0xFFFFFFFF) == rec["adler32_expected"]
        print("[%s] adler32 %s (expected 0x%08x, got 0x%08x) in %.0f s"
              % (rec["record"], "OK" if ok else "MISMATCH",
                 rec["adler32_expected"], adler & 0xFFFFFFFF, t_verify), flush=True)
        if not ok:
            os.remove(part)
            if attempts > retry_policy:
                result = {"record": rec["record"], "key": rec["key"], "state": "BLOCKED",
                          "reason": "adler32 mismatch after %d attempts" % attempts,
                          "expected": rec["adler32_hex"],
                          "got": "0x%08x" % (adler & 0xFFFFFFFF)}
                with open(meta_path, "w", encoding="utf-8") as mh:
                    json.dump(result, mh, indent=1)
                return result
            continue

        os.replace(part, final)
        wall = time.time() - t_start
        result = {
            "record": rec["record"], "key": rec["key"], "state": "done",
            "path": os.path.relpath(final, ROOT).replace("\\", "/"),
            "size_bytes": size,
            "adler32": "0x%08x" % (adler & 0xFFFFFFFF),
            "adler32_expected": rec["adler32_hex"],
            "adler32_ok": True,
            "duration_s": round(wall, 1),
            "mean_speed_MBps": round(size / 1e6 / max(wall, 1e-9), 2),
            "resume_prefix_s": round(t_hash, 1),
            "verify_s": round(t_verify, 1),
            "https_url": rec["https_url"],
            "attempts": attempts,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        }
        with open(meta_path, "w", encoding="utf-8") as mh:
            json.dump(result, mh, indent=1)
        print("[%s] DONE %.3f GB in %.0f s (%.2f MB/s)"
              % (rec["record"], size / 1e9, wall, size / 1e6 / wall), flush=True)
        return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--record", action="append", default=[])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "mc_raw"))
    args = ap.parse_args()
    records = ["12354", "12355", "12356", "12357"] if args.all else args.record
    if not records:
        ap.error("give --record or --all")
    free = __import__("shutil").disk_usage(os.path.splitdrive(ROOT)[0] + os.sep).free
    print("free space on target drive: %.1f GB" % (free / 1e9), flush=True)
    if free < 40e9:
        print("BLOCKED: less than 40 GB free", flush=True)
        return 2
    out = []
    for r in records:
        rec = record_meta(r)
        res = download(rec, args.out)
        out.append(res)
        print(json.dumps({k: res[k] for k in ("record", "key", "state", "size_bytes")}), flush=True)
    print("ALL:", json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
