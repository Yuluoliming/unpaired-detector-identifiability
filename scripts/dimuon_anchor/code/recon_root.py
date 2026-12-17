"""Read-only reconnaissance of the CMS open-data ROOT files.

Primary dataset DOI: 10.7483/OPENDATA.CMS.IQLN.DBT8.  This script inspects
locally downloaded copies only; it does not download them.  See data/README.md
for the file list and access route.

Emits: data/catalog/recon.json  (machine-readable) and a human summary on stdout.
No modification of source data.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import uproot

ROOT = Path(__file__).resolve().parents[1]
DATA = Path(r"D:\otus_program_data\dimuon_anchor\data")
OUT = DATA / "catalog"
OUT.mkdir(parents=True, exist_ok=True)


def probe(path: Path) -> dict:
    info: dict = {"file": path.name, "size_bytes": path.stat().st_size, "trees": {}}
    with uproot.open(path) as f:
        info["keys"] = [k.split(";")[0] for k in f.keys(cycle=False)]
        for key in info["keys"]:
            obj = f[key]
            if not hasattr(obj, "num_entries"):
                continue
            tree = obj
            branches = {}
            for name, br in tree.items():
                d = {
                    "typename": br.typename,
                    "interpretation": type(br.interpretation).__name__,
                }
                try:
                    d["branch_types"] = [str(x) for x in br.interpretation.type_shapes()] if False else None
                except Exception:
                    pass
                if hasattr(br, "count_branch") and br.count_branch is not None:
                    d["counter"] = br.count_branch.name
                branches[name] = d
            info["trees"][key] = {
                "num_entries": tree.num_entries,
                "num_branches": len(branches),
                "branches": branches,
            }
    return info


def main() -> int:
    files = sorted(DATA.glob("*.root"))
    if not files:
        print("NO ROOT FILES FOUND", file=sys.stderr)
        return 1
    catalog = {"files": []}
    for p in files:
        print(f"########## {p.name} ({p.stat().st_size/1e9:.2f} GB)")
        entry = probe(p)
        catalog["files"].append(entry)
        for tname, t in entry["trees"].items():
            print(f"  TREE {tname}: entries={t['num_entries']} branches={t['num_branches']}")
            for bname, b in sorted(t["branches"].items()):
                print(f"    - {bname:45s} {b['typename']}")
    (OUT / "recon.json").write_text(json.dumps(catalog, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'recon.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
