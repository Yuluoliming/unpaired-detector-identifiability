# -*- coding: utf-8 -*-
"""T8a U0 probes: locate the data source and check whether run/lumi/event survive.

One-off script (R8).  Read-only: opens external ROOT files and prints a summary.
"""
import glob
import json
import os
import sys

import uproot

CANDIDATES = [
    r"C:\Users\AhrixMarin\Desktop\dimuon_anchor\data\Run2012BC_DoubleMuParked_Muons.root",
    r"C:\Users\AhrixMarin\Desktop\otus\data\Run2012BC_DoubleMuParked_Muons.root",
    r"D:\cms_opendata\7744\00C16D3B-361A-E411-9C87-001E67397A76.root",
]


def info(path):
    out = {"path": path, "size": os.path.getsize(path) if os.path.exists(path) else None}
    if not os.path.exists(path):
        out["missing"] = True
        return out
    f = uproot.open(path)
    out["top_keys"] = [str(k) for k in f.keys()]
    for k in f.keys():
        obj = f[k]
        if hasattr(obj, "keys") and hasattr(obj, "num_entries"):
            out["tree"] = str(k)
            out["entries"] = int(obj.num_entries)
            out["branches"] = [str(b) for b in obj.keys()]
            break
    return out


def main():
    res = [info(p) for p in CANDIDATES]
    print(json.dumps(res, indent=1, ensure_ascii=False))
    # any other large root files that might hold the original NanoAOD
    return 0


if __name__ == "__main__":
    sys.exit(main())
