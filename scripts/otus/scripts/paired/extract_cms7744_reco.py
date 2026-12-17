#!/usr/bin/env python
"""Reco-level dimuon spectrum from the 2012 AOD (real CMS simulation, Upsilon scale).

The generator branch of record 7744 cannot be read by uproot, so this extractor
takes what *is* readable - the reconstructed muon four-momenta from the
``recoMuons_muons__RECO`` collection - and builds the opposite-sign dimuon
spectrum in the same envelope the rest of the project uses. That gives a
reco-level CMS-simulation reference at the Upsilon mass scale (9,861 events in
the online file), which is enough to ask whether the data's Upsilon peak looks
like the simulation's, and how the pinned Delphes card compares with both.

Writes an HDF5 package with the leading opposite-sign pair per event plus the
full pair-mass spectrum; read-only with respect to the input file.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import uproot

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"), Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired"):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_delphes import ENVELOPE  # noqa: E402

PREFIX = "recoMuons_muons__RECO./recoMuons_muons__RECO.obj/recoMuons_muons__RECO.obj"
LEAVES = {
    "px": f"{PREFIX}.pfP4_.fCoordinates.fX",
    "py": f"{PREFIX}.pfP4_.fCoordinates.fY",
    "pz": f"{PREFIX}.pfP4_.fCoordinates.fZ",
    "energy": f"{PREFIX}.pfP4_.fCoordinates.fT",
    "pdg": f"{PREFIX}.pdgId_",
}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "opendata" / "cms7744_reco.h5")
    parser.add_argument("--step-size", default="200 MB")
    parser.add_argument("--max-events", type=int, default=0)
    args = parser.parse_args()

    start = datetime.now(timezone.utc)
    source = args.input.expanduser().resolve()
    n_events = 0
    n_with_pair = 0
    n_extra = 0
    pair_masses: list[np.ndarray] = []
    pairs: list[np.ndarray] = []
    event_numbers: list[int] = []

    with uproot.open(source) as handle:
        tree = handle["Events"]
        missing = [key for key in LEAVES.values() if key not in tree.keys()]
        if missing:
            raise SystemExit(f"missing leaves: {missing}")
        branches = list(LEAVES.values()) + ["event", "run", "luminosityBlock"]
        branches = [name for name in branches if name in tree.keys()]
        for arrays in tree.iterate(branches, step_size=args.step_size, library="ak"):
            entry_count = len(arrays[LEAVES["px"]])
            for index in range(entry_count):
                n_events += 1
                px = np.asarray(arrays[LEAVES["px"]][index], dtype=np.float64)
                if px.size < 2:
                    continue
                py = np.asarray(arrays[LEAVES["py"]][index], dtype=np.float64)
                pz = np.asarray(arrays[LEAVES["pz"]][index], dtype=np.float64)
                energy = np.asarray(arrays[LEAVES["energy"]][index], dtype=np.float64)
                pdg = np.asarray(arrays[LEAVES["pdg"]][index], dtype=np.int64)
                pt = np.hypot(px, py)
                magnitude = np.sqrt(px * px + py * py + pz * pz)
                eta = 0.5 * np.log((magnitude + pz) / np.maximum(magnitude - pz, 1e-12))
                keep = (pt > ENVELOPE["pt_min_gev"]) & (np.abs(eta) <= ENVELOPE["abs_eta_max"])
                if keep.sum() < 2:
                    continue
                vectors = np.stack([px, py, pz, energy], axis=-1)[keep]
                charge = np.where(pdg[keep] > 0, -1.0, 1.0)
                n_extra += int(keep.sum() - 2) if keep.sum() > 2 else 0
                # leading opposite-sign pair: largest sum of the two pT
                best = None
                for i in range(len(vectors)):
                    for j in range(i + 1, len(vectors)):
                        if charge[i] * charge[j] > 0:
                            continue
                        score = pt[keep][i] + pt[keep][j]
                        if best is None or score > best[0]:
                            best = (score, i, j)
                if best is None:
                    continue
                _, i, j = best
                first, second = (i, j) if charge[i] < 0 else (j, i)   # mu- first
                pair = np.stack([vectors[first], vectors[second]])
                total = pair.sum(axis=0)
                mass = float(np.sqrt(max(total[3] ** 2 - float(np.sum(total[:3] ** 2)), 0.0)))
                pair_masses.append(np.array([mass]))
                pairs.append(pair)
                event_numbers.append(int(arrays["event"][index]) if "event" in arrays.fields
                                      else index)
                n_with_pair += 1
            if args.max_events and n_events >= args.max_events:
                break
            if n_events % 2000 == 0:
                print(f"  ... {n_events} events, {n_with_pair} pairs")

    masses = np.concatenate(pair_masses) if pair_masses else np.zeros(0)
    pair_array = (np.stack(pairs) if pairs else np.zeros((0, 2, 4)))
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        group = handle.require_group("cms7744_reco")
        group.create_dataset("pair", data=pair_array.astype(np.float32))
        group.create_dataset("mass", data=masses.astype(np.float32))
        group.create_dataset("event", data=np.asarray(event_numbers, dtype=np.int64))
        group.attrs["source_file"] = str(source)
        group.attrs["collection"] = "recoMuons_muons__RECO.obj.pfP4_"
        group.attrs["envelope"] = json.dumps(ENVELOPE)
        group.attrs["selection"] = ("leading opposite-sign pair among muons with "
                                    f"pT > {ENVELOPE['pt_min_gev']} GeV and "
                                    f"|eta| <= {ENVELOPE['abs_eta_max']}; mu- first")
        group.attrs["n_events"] = n_events
        group.attrs["n_pairs"] = n_with_pair
        group.attrs["extra_muon_instances"] = n_extra
        group.attrs["note"] = ("generator level is NOT readable in this format "
                               "(AsVector(reco::GenParticle) is unsplit), so these are "
                               "reco-level quantities only")
        handle.attrs["created_utc"] = start.isoformat()
        handle.attrs["elapsed_seconds"] = (datetime.now(timezone.utc) - start).total_seconds()

    print(f"events {n_events:,} | opposite-sign pairs {n_with_pair:,} "
          f"| extra muon instances {n_extra:,}")
    if masses.size:
        window = (masses > 8.0) & (masses < 12.0)
        print(f"mass: median {np.median(masses):.3f} | in [8,12) GeV {int(window.sum()):,} "
              f"({window.mean():.4f}) | in [9.2,9.7] {int(((masses > 9.2) & (masses < 9.7)).sum()):,}")
    print(f"wrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
