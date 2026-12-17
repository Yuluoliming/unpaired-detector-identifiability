#!/usr/bin/env python
"""Write a CERN Open Data record's file list as a CSV.

Columns: key (the portal download path component), real root filename, size,
availability (online / on demand), checksum, the direct EOS URI, and the portal
download URL. Lets a human download a chosen subset by hand without the UI.

    python scripts/paired/p1b_write_file_list.py --record 7744
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", default="7744")
    parser.add_argument("--show", type=int, default=6, help="how many download lines to print")
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args()

    api = f"https://opendata.cern.ch/api/records/{args.record}?expand=true"
    portal = f"https://opendata.cern.ch/record/{args.record}/files/"
    out = args.output or Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / f"cms{args.record}_file_list.csv"

    with urllib.request.urlopen(api, timeout=120) as handle:
        payload = json.load(handle)
    meta = payload["metadata"]
    entries = []
    for index in meta.get("_file_indices", []):
        entries.extend(index.get("files", []))
    if not entries:
        # some records (e.g. single-file derived datasets) list files directly
        entries.extend(meta.get("_files") or meta.get("files") or [])

    rows = []
    for entry in entries:
        uri = entry.get("uri") or ""
        rows.append({
            "key": entry.get("key", ""),
            "root_filename": Path(uri).name if uri else "",
            "size_gib": round(entry.get("size", 0) / 1024 ** 3, 3),
            "availability": entry.get("availability", ""),
            "checksum": entry.get("checksum", ""),
            "eos_uri": uri,
            "portal_url": portal + entry.get("key", ""),
        })
    rows.sort(key=lambda row: row["key"])
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    distribution = meta.get("distribution") or {}
    print(f"record {args.record}: {meta.get('title')}")
    print(f"  events {distribution.get('number_events')} | files {distribution.get('number_files')} "
          f"| {sum(row['size_gib'] for row in rows):.1f} GiB "
          f"| online {sum(1 for r in rows if r['availability'] == 'online')}")
    print(f"  wrote {out} ({len(rows)} rows)")
    print(f"\nfirst {args.show} downloads:")
    for row in rows[:args.show]:
        print(f"  {row['size_gib']:6.2f} GiB  {row['availability']:9s}  {row['checksum']}")
        print(f"      {row['portal_url']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
