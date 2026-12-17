# -*- coding: utf-8 -*-
"""D3.1 下载约化 NanoAOD 样本文件（遵守 R2：每 record 1 个文件，总计 <= 3 GB）。

只用 opendata.cern.ch 的 /record/<id>/files/<key> 通道（该通道不支持 Range，
所以只能整文件下载）。对总大小超过剩余预算的 record 不下，留待远程 Range 读取。

运行：py -3.10 code\\d3_download_samples.py
"""
import hashlib
import json
import os
import sys
import time
import zlib

import requests

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from opendata_api import record, RAW  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLES = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\samples")
BASE = "https://opendata.cern.ch/record/%d/files/%s"

BUDGET_GB = 3.0
BUDGET_B = int(BUDGET_GB * 1024 ** 3)

# 11 条约化 NanoAOD 模拟 record，按文件大小升序：先小后大，保证预算花在能下完的样本上
RECORDS = [12361, 12363, 12364, 12362, 12351, 12352, 12354, 12357, 12353, 12355, 12356]

# 本机已有同 checksum 副本的 record（D1 盘点发现），不算下载、不占 R2 配额
LOCAL_COPY = {12353: r"D:\cms_opendata\12353\DYJetsToLL.root"}


def adler32_of(path, bufsize=1 << 20):
    v = 1
    with open(path, "rb") as f:
        while True:
            b = f.read(bufsize)
            if not b:
                break
            v = zlib.adler32(b, v)
    return v & 0xFFFFFFFF


def main():
    os.makedirs(SAMPLES, exist_ok=True)
    manifest_path = os.path.join(r"D:\otus_program_data\otus_fastsim\data_inventory\raw", "D3_download_manifest.json")
    manifest = {"budget_bytes": BUDGET_B, "budget_gb": BUDGET_GB, "items": []}
    used = 0
    sess = requests.Session()

    for rid in RECORDS:
        j = record(rid)
        m = j["metadata"]
        files = m.get("files") or []
        if not files:
            manifest["items"].append({"record": rid, "status": "NO_FILES"})
            continue
        f0 = files[0]
        key, size = f0["key"], int(f0["size"])
        item = {
            "record": rid,
            "title": m.get("title"),
            "key": key,
            "size": size,
            "checksum": f0.get("checksum"),
            "uri": f0.get("uri"),
        }
        dest = os.path.join(SAMPLES, key)

        if rid in LOCAL_COPY:
            lp = LOCAL_COPY[rid]
            if os.path.exists(lp) and os.path.getsize(lp) == size:
                ad = adler32_of(lp)
                ok = ("adler32:%08x" % ad) == item["checksum"]
                item.update(status="LOCAL_COPY_ALREADY_ON_DISK", path=lp,
                            adler32="adler32:%08x" % ad, checksum_ok=ok,
                            note="本机已有同大小同 adler32 的副本，未重复下载，不占 R2 配额")
                manifest["items"].append(item)
                print("[local] %d %s -> %s adler32_ok=%s" % (rid, key, lp, ok))
                continue

        if os.path.exists(dest) and os.path.getsize(dest) == size:
            item.update(status="ALREADY_PRESENT", path=dest)
            used += size
            manifest["items"].append(item)
            print("[skip] %d %s already present" % (rid, key))
            continue

        if used + size > BUDGET_B:
            item.update(status="SKIPPED_BUDGET",
                        reason="累计已达 %.2f GB，再加 %d 字节会超过 R2 上限 %.1f GB"
                               % (used / 1024 ** 3, size, BUDGET_GB))
            manifest["items"].append(item)
            print("[over-budget] %d %s size=%.2f GB (used %.2f GB)"
                  % (rid, key, size / 1024 ** 3, used / 1024 ** 3))
            continue

        url = BASE % (rid, key)
        item["url"] = url
        t0 = time.time()
        tmp = dest + ".part"
        try:
            with sess.get(url, stream=True, timeout=120) as r:
                r.raise_for_status()
                got = 0
                with open(tmp, "wb") as fh:
                    for chunk in r.iter_content(1 << 20):
                        if chunk:
                            fh.write(chunk)
                            got += len(chunk)
            os.replace(tmp, dest)
            dt = time.time() - t0
            ad = adler32_of(dest)
            ok = ("adler32:%08x" % ad) == item["checksum"]
            item.update(status="OK" if ok else "CHECKSUM_MISMATCH",
                        bytes=got, seconds=round(dt, 1),
                        mb_per_s=round(got / 1048576 / dt, 2),
                        adler32="adler32:%08x" % ad, checksum_ok=ok, path=dest)
            used += got
            print("[ok] %d %s %.1f MB in %.0fs (%.2f MB/s) adler32_ok=%s"
                  % (rid, key, got / 1048576, dt, got / 1048576 / dt, ok))
        except Exception as e:  # noqa: BLE001
            item.update(status="FAILED", error="%s: %s" % (type(e).__name__, e))
            if os.path.exists(tmp):
                os.remove(tmp)
            print("[fail] %d %s %s: %s" % (rid, key, type(e).__name__, e))
        manifest["items"].append(item)
        with open(manifest_path, "w", encoding="utf-8") as fh:
            json.dump(manifest, fh, ensure_ascii=False, indent=1)

    manifest["used_bytes"] = used
    manifest["used_gb"] = round(used / 1024 ** 3, 3)
    with open(manifest_path, "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=1)
    print("TOTAL used %.3f GB -> %s" % (manifest["used_gb"], manifest_path))


if __name__ == "__main__":
    main()
