#!/usr/bin/env python
"""Map CMS Open Data simulation into the P1a paired contract.

The P1a bench already owns the contract, the audit and the figures. What was
missing for P1b is the piece that turns an Open Data file into the *same*
schema, so the same statistics apply to a real CMS simulation:

    truth/reco (N, 2, 4) in GeV, charge ordered mu- then mu+,
    match_status in {0 both, 1 one, 2 none, 3 ambiguous, 4 outside envelope},
    row_index (grouping id), component_id, split.

Formats handled (discovered, not assumed)
-----------------------------------------
* reduced NanoAOD (record 12353): ``nMuon`` / ``Muon_pt`` / ``Muon_eta`` /
  ``Muon_phi`` / ``Muon_mass`` / ``Muon_charge`` / ``Muon_genPartIdx`` and
  ``nGenPart`` / ``GenPart_*``.
* AODSIM-era naming (record 7744 and friends): several ``*_muon*`` /
  ``*Muons_*`` / ``recoMuons*`` prefixes with either flat ``_pt/_eta/_phi``
  branches or a four-vector sub-branch, plus ``genParticles*`` /
  ``GenParticle*`` for the generator level.

Because the two eras name things differently, the adapter *probes* the file
first (``--probe``) and reports every branch it can see plus its classification.
Nothing is assumed silently: whatever the extraction used is written into the
output attributes so a reader can audit it.

Read-only with respect to the input file; writes only into --output.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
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

from paired_delphes import ENVELOPE, group_split  # noqa: E402

MU = 0.105658
DR_MAX = 0.1
STATUS = {"both": 0, "one": 1, "none": 2, "ambiguous": 3, "outside_envelope": 4}

# --- branch name patterns -------------------------------------------------
RECO_PREFIXES = (
    "Muon", "muon", "Muons", "muons", "recoMuon", "recoMuons", "patMuon", "patMuons",
    "slimmedMuons", "muonCollection", "MuonCollection",
)
GEN_PREFIXES = (
    "GenPart", "genPart", "GenParticle", "genParticle", "genParticles", "GenParticles",
    "genparticles", "prunedGenParticles", "packedGenParticles",
)
COUNT_PREFIX = {"Muon": "nMuon", "muon": "nMuon", "Muons": "nMuon", "muons": "nMuon",
                "recoMuon": "nMuon", "recoMuons": "nMuon", "patMuon": "nMuon",
                "patMuons": "nMuon", "slimmedMuons": "nMuon",
                "GenPart": "nGenPart", "genPart": "nGenPart", "GenParticle": "nGenPart",
                "genParticle": "nGenPart", "genParticles": "nGenPart",
                "GenParticles": "nGenPart", "genparticles": "nGenPart",
                "prunedGenParticles": "nGenPart", "packedGenParticles": "nGenPart"}
SCALAR_COLUMNS = (("pt", ("pt", "Pt", "PT", "p4_pt")), ("eta", ("eta", "Eta")),
                  ("phi", ("phi", "Phi")), ("mass", ("mass", "Mass", "M", "p4_mass")),
                  ("charge", ("charge", "Charge", "q")))
LINK_COLUMNS = ("genPartIdx", "genPartIndex", "genIdx", "genMatchIdx")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def adler32_file(path: Path) -> str:
    import zlib
    value = 1
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            value = zlib.adler32(chunk, value)
    return f"adler32:{value & 0xFFFFFFFF:08x}"


def classify(branch_names: list[str]) -> dict:
    """Group the branches of one tree into reco / gen collections."""
    reco, gen = {}, {}
    for prefix in RECO_PREFIXES:
        columns = {}
        for label, candidates in SCALAR_COLUMNS:
            for candidate in candidates:
                name = f"{prefix}_{candidate}"
                if name in branch_names:
                    columns[label] = name
                    break
        link = next((f"{prefix}_{c}" for c in LINK_COLUMNS if f"{prefix}_{c}" in branch_names), None)
        if len(columns) >= 4:
            reco[prefix] = {"columns": columns, "gen_link": link,
                            "count": COUNT_PREFIX.get(prefix)}
    for prefix in GEN_PREFIXES:
        columns = {}
        for label, candidates in SCALAR_COLUMNS:
            for candidate in candidates:
                name = f"{prefix}_{candidate}"
                if name in branch_names:
                    columns[label] = name
                    break
        pdg = next((f"{prefix}_{c}" for c in ("pdgId", "PdgId", "pdgid", "pdg") if f"{prefix}_{c}" in branch_names), None)
        status = next((f"{prefix}_{c}" for c in ("status", "Status") if f"{prefix}_{c}" in branch_names), None)
        if len(columns) >= 3 and pdg:
            gen[prefix] = {"columns": columns, "pdg": pdg, "status": status,
                           "count": COUNT_PREFIX.get(prefix)}
    return {"reco": reco, "gen": gen}


def probe(path: Path, limit: int | None = None) -> dict:
    with uproot.open(path) as handle:
        report = {"file": str(path), "keys": [k.split(";")[0] for k in handle.keys()], "trees": {}}
        for key in handle.keys():
            name = key.split(";")[0]
            obj = handle[key]
            if not hasattr(obj, "keys"):
                continue
            branches = [b.split(".")[0] for b in obj.keys()]
            entry = {
                "n_branches": len(branches),
                "n_entries": int(getattr(obj, "num_entries", 0)),
                "classified": classify(branches),
                "branch_sample": branches[:60],
            }
            report["trees"][name] = entry
    return report


def four_vector_from_columns(pt, eta, phi, mass):
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    mass = np.asarray(mass, dtype=np.float64)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    energy = np.sqrt(pt * pt * np.cosh(eta) ** 2 + mass * mass)
    return np.stack([px, py, pz, energy], axis=-1)


def eta_of(vector) -> float:
    px, py, pz = float(vector[0]), float(vector[1]), float(vector[2])
    pt = math.hypot(px, py)
    magnitude = math.sqrt(pt * pt + pz * pz)
    if magnitude - abs(pz) <= 0:
        return math.copysign(1e9, pz)
    return 0.5 * math.log((magnitude + pz) / (magnitude - pz))


def delta_r(a, b) -> float:
    if math.hypot(float(a[0]), float(a[1])) <= 0 or math.hypot(float(b[0]), float(b[1])) <= 0:
        return float("inf")
    d_eta = eta_of(a) - eta_of(b)
    d_phi = math.atan2(float(a[1]), float(a[0])) - math.atan2(float(b[1]), float(b[0]))
    while d_phi > math.pi:
        d_phi -= 2 * math.pi
    while d_phi < -math.pi:
        d_phi += 2 * math.pi
    return math.hypot(d_eta, d_phi)


def in_envelope(vector) -> bool:
    pt = math.hypot(float(vector[0]), float(vector[1]))
    return abs(eta_of(vector)) <= ENVELOPE["abs_eta_max"] and pt > ENVELOPE["pt_min_gev"]


def mass_of_pair(pair: np.ndarray) -> float:
    """Invariant mass of a single (2, 4) pair array in GeV."""
    total = np.asarray(pair, dtype=np.float64).sum(axis=0)
    return float(np.sqrt(max(total[3] ** 2 - float(np.sum(total[:3] ** 2)), 0.0)))


def build_events(reco_events: list[np.ndarray], gen_events: list[np.ndarray],
                 reco_charge: list[np.ndarray] | None = None,
                 gen_links: list[np.ndarray] | None = None,
                 gen_pdg: list[np.ndarray] | None = None,
                 gen_status: list[np.ndarray] | None = None) -> dict:
    """Match reco muons to generator muons and emit the P1a event contract.

    Generator muons are ``|pdgId| = 13`` with status 1 (final state) and are
    ordered mu- then mu+; reco candidates must carry the matching charge when a
    charge branch exists. The link branch (``genPartIdx``) is used when present,
    otherwise a charge + DeltaR match against the generator direction.
    """
    n_events = len(reco_events)
    truth = np.full((n_events, 2, 4), np.nan, dtype=np.float64)
    reco = np.full((n_events, 2, 4), np.nan, dtype=np.float64)
    status = np.full(n_events, STATUS["none"], dtype=np.int8)
    extra = np.zeros(n_events, dtype=np.int16)
    links_out = np.full((n_events, 2), -1, dtype=np.int64)

    for index in range(n_events):
        keep = [position for position, vector in enumerate(reco_events[index]) if in_envelope(vector)]
        extra[index] = max(len(keep) - 2, 0)

        # --- generator muons, P1a order (mu- first) --------------------------
        gen_candidates = []
        for position, vector in enumerate(gen_events[index]):
            if gen_pdg is not None and abs(int(gen_pdg[index][position])) != 13:
                continue
            if gen_status is not None and int(gen_status[index][position]) != 1:
                continue
            if gen_pdg is not None:
                # PDG convention: 13 is mu-, -13 is mu+ (charge = -sign(pdgId))
                charge = -1.0 if int(gen_pdg[index][position]) > 0 else 1.0
            else:
                charge = -1.0 if position == 0 else 1.0
            gen_candidates.append((charge, vector, position))
        if not gen_candidates:
            status[index] = STATUS["none"]
            continue
        # Reduced-NanoAOD samples store the *same* generator muon several times
        # (one entry per history step, with identical kinematics), so taking the
        # first two by charge can select two copies of one muon and produce a
        # spurious near-zero pair mass. Take the leading mu- and the leading mu+
        # instead, which is also the physically right pair for a resonance sample.
        def leading(candidates):
            if not candidates:
                return None
            return max(candidates, key=lambda item: math.hypot(float(item[1][0]), float(item[1][1])))

        negatives = [item for item in gen_candidates if item[0] < 0]
        positives = [item for item in gen_candidates if item[0] > 0]
        slots = [leading(negatives), leading(positives)]
        if slots[0] is not None and slots[1] is not None:
            slot_items = [(0, slots[0]), (1, slots[1])]
        else:
            # only one charge present: keep it in its own slot and report status 1
            only = slots[0] if slots[0] is not None else slots[1]
            if only is None:
                status[index] = STATUS["none"]
                continue
            slot_items = [(0 if only[0] < 0 else 1, only)]
        if not all(in_envelope(item[1]) for _slot, item in slot_items):
            status[index] = STATUS["outside_envelope"]
            continue

        chosen: dict[int, int] = {}
        ambiguous = False
        link_row = [int(v) for v in gen_links[index]] if gen_links is not None else None
        for slot, item in slot_items:
            charge, gen_vector, gen_position = item
            candidates = keep
            if reco_charge is not None:
                candidates = [p for p in keep if float(reco_charge[index][p]) == charge]
            # (a) explicit generator link
            if link_row is not None and gen_position in link_row:
                link_position = link_row.index(gen_position)
                if link_position in candidates:
                    chosen[slot] = link_position
                    links_out[index, slot] = gen_position
                    continue
            # (b) charge + DeltaR against the generator direction
            distances = [(delta_r(gen_vector, reco_events[index][p]), p) for p in candidates]
            if not distances:
                continue
            best_distance, best_position = min(distances)
            if best_distance > DR_MAX:
                continue
            if sum(1 for distance, _ in distances if distance <= DR_MAX) > 1:
                ambiguous = True
            chosen[slot] = best_position
            links_out[index, slot] = gen_position

        if ambiguous:
            status[index] = STATUS["ambiguous"]
            continue
        filled = 0
        for slot, item in slot_items:
            if slot in chosen:
                reco[index, slot] = reco_events[index][chosen[slot]]
                truth[index, slot] = item[1]
                filled += 1
        status[index] = STATUS["both"] if filled == 2 else (STATUS["one"] if filled == 1 else STATUS["none"])
    return {"truth": truth, "reco": reco, "match_status": status,
            "extra_reco_muons": extra, "gen_index": links_out}


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--tree", default=None, help="tree name (default: first tree with a muon collection)")
    parser.add_argument("--probe-only", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="read only the first N events (0 = all)")
    parser.add_argument("--sample-name", default=None)
    parser.add_argument("--split-seed", type=int, default=20261008)
    parser.add_argument("--check-checksum", default=None, help="expected adler32:xxxxxxxx from the CSV")
    args = parser.parse_args()

    source = args.input.expanduser().resolve()
    start = datetime.now(timezone.utc)
    report = probe(source)
    print(f"file {source.name} | keys {report['keys']}")
    for name, entry in report["trees"].items():
        print(f"  tree {name}: {entry['n_entries']} entries, {entry['n_branches']} branches")
        for kind in ("reco", "gen"):
            for prefix, info in entry["classified"][kind].items():
                print(f"    {kind:4s} {prefix}: {info}")
    if args.probe_only:
        print(json.dumps(report, indent=2)[:4000])
        return 0

    checksum = None
    if args.check_checksum:
        checksum = adler32_file(source)
        ok = checksum == args.check_checksum
        print(f"checksum {checksum} vs expected {args.check_checksum}: {'OK' if ok else 'MISMATCH'}")
        if not ok:
            return 3

    with uproot.open(source) as handle:
        tree_name = args.tree
        if tree_name is None:
            for name, entry in report["trees"].items():
                if entry["classified"]["reco"]:
                    tree_name = name
                    break
        if tree_name is None:
            print("no tree with a recognisable muon collection", file=sys.stderr)
            return 4
        tree = handle[tree_name]
        classified = report["trees"][tree_name]["classified"]
        reco_prefix = next(iter(classified["reco"]))
        gen_prefix = next(iter(classified["gen"])) if classified["gen"] else None
        reco_info = classified["reco"][reco_prefix]
        gen_info = classified["gen"].get(gen_prefix, {}) if gen_prefix else {}
        branches = list(reco_info["columns"].values())
        if reco_info["gen_link"]:
            branches.append(reco_info["gen_link"])
        branches += list(gen_info.get("columns", {}).values())
        if gen_info.get("pdg"):
            branches.append(gen_info["pdg"])
        if gen_info.get("status"):
            branches.append(gen_info["status"])
        arrays = tree.arrays(branches, entry_stop=args.limit or None)
        print(f"reading tree {tree_name}: {len(branches)} branches, {len(arrays)} events")

        def to_events(prefix_info, layer):
            columns = prefix_info["columns"]
            pt = arrays[columns["pt"]]
            eta = arrays[columns["eta"]]
            phi = arrays[columns["phi"]]
            mass = arrays[columns["mass"]] if "mass" in columns else None
            out = []
            for index in range(len(pt)):
                if mass is None:
                    m = np.full(len(pt[index]), MU)
                else:
                    m = np.asarray(mass[index], dtype=np.float64)
                out.append(four_vector_from_columns(pt[index], eta[index], phi[index], m))
            return out

        reco_events = to_events(reco_info, "reco")
        reco_charge = ([np.asarray(arrays[reco_info["columns"]["charge"]][i]) for i in range(len(reco_events))]
                       if "charge" in reco_info["columns"] else None)
        gen_events = to_events(gen_info, "gen") if gen_info else []
        gen_pdg = [np.asarray(arrays[gen_info["pdg"]][i]) for i in range(len(gen_events))] if gen_info else None
        gen_pdg = [np.asarray(arrays[gen_info["pdg"]][i]) for i in range(len(gen_events))] if gen_info else None
        gen_status = ([np.asarray(arrays[gen_info["status"]][i]) for i in range(len(gen_events))]
                      if gen_info.get("status") else None)
        links = ([np.asarray(arrays[reco_info["gen_link"]][i]) for i in range(len(reco_events))]
                 if reco_info["gen_link"] else None)
        event_numbers = None
        for candidate in ("event", "EventNumber", "evt"):
            if candidate in tree.keys():
                event_numbers = np.asarray(tree[candidate].array())
                break
        del arrays

    block = build_events(reco_events, gen_events, reco_charge=reco_charge, gen_links=links,
                         gen_pdg=gen_pdg, gen_status=gen_status)
    n_events = len(block["match_status"])
    row_index = event_numbers if event_numbers is not None else np.arange(n_events)
    sample = args.sample_name or source.stem
    counts = {name: int((block["match_status"] == code).sum()) for name, code in STATUS.items()}
    print(f"match status: {counts} | extra reco muons (events with >2 in envelope): "
          f"{int((block['extra_reco_muons'] > 0).sum())}")

    output = args.output or (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "opendata" / f"{sample}_pairs.h5")
    output.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(output, "w") as handle:
        group = handle.require_group(sample)
        group.create_dataset("truth", data=block["truth"].astype(np.float32))
        group.create_dataset("reco", data=block["reco"].astype(np.float32))
        group.create_dataset("match_status", data=block["match_status"])
        group.create_dataset("row_index", data=row_index)
        group.create_dataset("gen_index", data=block["gen_index"])
        group.create_dataset("extra_reco_muons", data=block["extra_reco_muons"])
        group.create_dataset("split", data=group_split(row_index, args.split_seed))
        group.attrs["source_file"] = str(source)
        group.attrs["source_sha256"] = sha256_file(source)
        group.attrs["source_adler32"] = checksum or adler32_file(source)
        group.attrs["tree"] = tree_name
        group.attrs["reco_prefix"] = reco_prefix
        group.attrs["gen_prefix"] = gen_prefix or ""
        group.attrs["matching"] = ("genPartIdx link when available, else charge+DeltaR < "
                                  f"{DR_MAX} against the generator muon")
        group.attrs["envelope"] = json.dumps(ENVELOPE)
        group.attrs["truth_convention"] = ("generator muons with |pdgId| = 13 and status 1, "
                                          "mu- first, (px,py,pz,E) in GeV")
        group.attrs["status_codes"] = json.dumps(STATUS)
        group.attrs["counts"] = json.dumps(counts)
        group.attrs["n_events"] = n_events
        handle.attrs["created_utc"] = start.isoformat()
        handle.attrs["elapsed_seconds"] = (datetime.now(timezone.utc) - start).total_seconds()
    print(f"wrote {output}")
    print(f"  truth/reco (N,2,4) float32, match_status, row_index, split; "
          f"acceptance both-muon = {counts['both'] / max(n_events, 1):.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
