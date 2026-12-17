#!/usr/bin/env python
"""List the muon and generator-particle branches of an AOD `Events` tree."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import uproot

PATH = Path(sys.argv[1] if len(sys.argv) > 1 else
             r"D:\cms_opendata\7744\00C16D3B-361A-E411-9C87-001E67397A76.root")
PATTERNS = {
    "muon": re.compile(r"muon", re.I),
    "genparticle": re.compile(r"genparticle|genpart|genp", re.I),
    "twiki": re.compile(r"^(nMuon|nGenPart)", re.I),
}

with uproot.open(PATH) as handle:
    tree = handle["Events"]
    names = [b.split(".")[0] for b in tree.keys()]
    print(f"Events: {tree.num_entries} entries, {len(names)} top-level branch names")
    for label, pattern in PATTERNS.items():
        matches = sorted({name for name in names if pattern.search(name)})
        print(f"\n=== {label}: {len(matches)} matches ===")
        for name in matches[:60]:
            print("   ", name)
    # how is a four-vector stored? look at the full sub-branch paths of one candidate
    for candidate in ("recoMuons", "recoMuons_slimmedMuons", "muons", "genParticles"):
        sub = [b for b in tree.keys() if b.startswith(candidate + "_") or b.startswith(candidate + ".")]
        if sub:
            print(f"\n=== sub-branches of {candidate}: {len(sub)} ===")
            for name in sorted(sub)[:40]:
                print("   ", name)
