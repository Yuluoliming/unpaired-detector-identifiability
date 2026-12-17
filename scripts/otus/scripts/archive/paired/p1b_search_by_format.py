#!/usr/bin/env python
"""List CERN Open Data simulation records by *format*, looking for readable
generator+reco paired dimuon samples.

Motivation: the 2012 AODSIM generator branch cannot be read by uproot, so the
P1b truth/reco pair has to come from a NanoAOD-format record. This queries the
API by the format strings actually used by the portal
(``nanoaodsim-reduced`` for the education samples, ``nanoaodsim`` for Run-2).
"""

from __future__ import annotations

import sys

import requests

API = "https://opendata.cern.ch/api/records"


def query(term: str, size: int = 100) -> list[dict]:
    response = requests.get(API, params={"q": term, "size": size, "sort": "mostrecent"}, timeout=180)
    response.raise_for_status()
    return response.json().get("hits", {}).get("hits", [])


def main() -> int:
    wanted_formats = ("nanoaodsim-reduced", "nanoaodsim")
    keywords = tuple(sys.argv[1:]) or ("mu", "muon", "jpsi", "upsilon", "dy", "z")
    seen: set[int] = set()
    for term in ("nanoaodsim-reduced", "nanoaodsim", "NanoAOD"):
        try:
            hits = query(term)
        except Exception as error:
            print(f"[{term}] query failed: {error}")
            continue
        for hit in hits:
            record = hit.get("id")
            if record in seen:
                continue
            meta = hit.get("metadata", {})
            distribution = meta.get("distribution") or {}
            formats = [str(f).lower() for f in (distribution.get("formats") or [])]
            title = str(meta.get("title", ""))
            if not any(f in formats for f in wanted_formats):
                continue
            if not any(key in title.lower() for key in keywords):
                continue
            seen.add(record)
            print(f"{record:>7} | {title[:100]}")
            print(f"          formats {formats} | events {distribution.get('number_events')} "
                  f"| files {distribution.get('number_files')} | {meta.get('type', {}).get('primary')}")
        print(f"[{term}] scanned {len(hits)} hits, cumulative matches {len(seen)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
