#!/usr/bin/env python
"""Which of record 7744's files are actually addressable, and is the online one real?

Reads only the record metadata (no data download) and prints the real ROOT keys
with their availability flags.
"""

from __future__ import annotations

import json
import sys
import urllib.request

API = "https://opendata.cern.ch/api/records/7744?expand=true"


def main() -> int:
    with urllib.request.urlopen(API, timeout=90) as handle:
        payload = json.load(handle)
    meta = payload["metadata"]
    entries = []
    for index in meta.get("_file_indices", []):
        entries.extend(index.get("files", []))
    print(f"file entries: {len(entries)}")
    online = [f for f in entries if f.get("availability") == "online"]
    print(f"online: {len(online)} | on demand: {len(entries) - len(online)}")
    for entry in entries[:5]:
        print("  key:", entry.get("key"))
        print("      size %.2f GiB | availability %s | uri %s" % (
            entry.get("size", 0) / 1024 ** 3, entry.get("availability"), entry.get("uri")))
    if online:
        print("\n=== the online file ===")
        entry = online[0]
        print("key :", entry.get("key"))
        print("size: %.3f GiB" % (entry.get("size", 0) / 1024 ** 3))
        print("uri :", entry.get("uri"))
    # what does the record's distribution say again?
    print("\ndistribution:", json.dumps(meta.get("distribution")))
    return 0


if __name__ == "__main__":
    sys.exit(main())
