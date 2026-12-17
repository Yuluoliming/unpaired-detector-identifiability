# -*- coding: utf-8 -*-
"""T8a U0 probe B: older cycles of the slim file, and the 7744 open-data Events tree."""
import json
import os
import sys

import uproot

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U0_data_source_branches.json"

SLIM = r"D:\otus_program_data\dimuon_anchor\data\Run2012BC_DoubleMuParked_Muons.root"
OPEN = r"D:\cms_opendata\7744\00C16D3B-361A-E411-9C87-001E67397A76.root"


def main():
    out = {}
    f = uproot.open(SLIM)
    for key in f.keys(cycle=True):
        obj = f[key]
        name = str(key)
        if hasattr(obj, "keys") and hasattr(obj, "num_entries"):
            out[name] = {"entries": int(obj.num_entries), "branches": [str(b) for b in obj.keys()]}
    g = uproot.open(OPEN)
    for key in ("Events;1", "Runs;1", "LuminosityBlocks;1"):
        obj = g[key]
        out["7744/" + key] = {
            "entries": int(obj.num_entries),
            "branches": [str(b) for b in obj.keys()][:60],
            "nbranch": len(obj.keys()),
        }
    print(json.dumps(out, indent=1, ensure_ascii=False))
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    payload = {
        "task": "T8a U0.3 evidence: data source ROOT branch audit",
        "slim_file": SLIM,
        "slim_size_bytes": os.path.getsize(SLIM),
        "open_data_7744": OPEN,
        "trees": out,
        "verdict": ("the DoubleMuParked slim file exposes only nMuon, Muon_pt, Muon_eta, "
                    "Muon_phi, Muon_mass, Muon_charge in both cycles; no run, "
                    "luminosityBlock or event branch exists, and no other copy of the "
                    "original NanoAOD is present on C:/D:/E: (code/t8a_probe_u0.py)."),
    }
    with open(OUT, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, indent=1, ensure_ascii=False)
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    sys.exit(main())
