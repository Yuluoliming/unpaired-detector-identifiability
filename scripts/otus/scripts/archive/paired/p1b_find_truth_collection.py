#!/usr/bin/env python
"""Find a *readable* generator-level collection in the AOD file.

The gen-particle collection is written unsplit (three keys only), so the truth
side has to come from somewhere else. Candidates: the Geant4 input tracks
(`SimTracks_g4SimHits__SIM`), the simulated vertices, or a tracking-particle
collection. Print the leaves of each candidate and try to read a couple of
entries from the most promising ones.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import uproot

PATH = Path(r"D:\cms_opendata\7744\00C16D3B-361A-E411-9C87-001E67397A76.root")
CANDIDATES = ("SimTracks_g4SimHits__SIM", "SimVertices_g4SimHits__SIM",
              "TrackingParticle", "recoGenParticles_genParticles__SIM",
              "SimG4Core", "genParticles")

with uproot.open(PATH) as handle:
    tree = handle["Events"]
    keys = list(tree.keys())
    seen = set()
    for candidate in CANDIDATES:
        matches = sorted({key for key in keys if key.startswith(candidate)})
        if not matches or candidate in seen:
            continue
        seen.add(candidate)
        leaves = [key for key in matches if key.count(".") >= 3]
        print(f"=== {candidate}: {len(matches)} keys, {len(leaves)} leaf-like ===")
        for key in leaves[:25]:
            print("   ", key[len(candidate):])
        print()

    # try to actually read the Geant4 input tracks
    for name in ("SimTracks_g4SimHits__SIM", "SimVertices_g4SimHits__SIM"):
        matches = [key for key in keys if key.startswith(name) and key.count(".") >= 3]
        if not matches:
            continue
        wanted = [key for key in matches
                  if re.search(r"(fP$|fEta|fPhi|fPdgId|fTrackId|fVtx|fPos)", key)][:12]
        if not wanted:
            wanted = matches[:8]
        print(f"=== reading {name}: {wanted} ===")
        try:
            arrays = tree.arrays(wanted, entry_stop=4)
            for key in wanted:
                value = arrays[key]
                print(f"    {key[len(name):]}: {value}")
        except Exception as error:
            print(f"    read failed: {type(error).__name__}: {str(error)[:200]}")
        print()

    # can uproot read the unsplit generator branch at all?
    print("=== attempt to read the unsplit gen branch ===")
    try:
        value = tree["recoGenParticles_genParticles__SIM.obj"].array(entry_stop=2)
        print("   ", value)
    except Exception as error:
        print(f"    failed: {type(error).__name__}: {str(error)[:300]}")
sys.stdout.flush()
