#!/usr/bin/env python
"""Build the P1a paired data package from Delphes output + truth sidecars.

Contract (see ``docs/paired_pilot_contract.md``):

* truth is the exact four-vector written to the HepMC2 file (sidecar ``.truth.npz``),
  post-FSR bare muons, ordered mu- then mu+;
* reco is the Delphes ``Muon`` collection, re-ordered by charge to the same
  convention - never joined by row or pT rank; matching is by charge + DeltaR
  against the truth direction, with failed and ambiguous matches stored;
* one row index in the truth prior is one *group*; every detector replica of a
  group inherits the group's split, so replicas can never leak across splits;
* the run manifest (card/input/output hashes, wall time, bytes) is carried into
  the package for provenance.

Output: a single HDF5 with ``/truth``, ``/reco``, ``/flags``, ``/meta`` and, for
the fixed-truth replay samples, ``/replica`` (R, N, 2, 4).

Read-only with respect to Delphes output and the priors.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import uproot

REPO_ROOT = Path(__file__).resolve().parents[2]
MU = 0.105658
DR_MAX = 0.1
SAMPLES = ("jpsi", "z", "upsilon1s")
ENVELOPE = {"abs_eta_max": 2.4, "pt_min_gev": 2.0}
SPLIT_NAMES = {0: "train", 1: "val", 2: "test"}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def four_vector(pt, eta, phi, mass):
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    energy = np.sqrt(pt * pt * np.cosh(eta) ** 2 + mass * mass)
    return np.stack([px, py, pz, energy], axis=-1)


def truth_envelope_mask(truth: np.ndarray) -> np.ndarray:
    """(N, 2) bool: truth muon inside the declared detector envelope."""
    pt = np.hypot(truth[..., 0], truth[..., 1])
    pz = truth[..., 2]
    magnitude = np.sqrt(pt * pt + pz * pz)
    with np.errstate(divide="ignore", invalid="ignore"):
        eta = 0.5 * np.log((magnitude + pz) / np.maximum(magnitude - pz, 1e-12))
    return (np.abs(eta) <= ENVELOPE["abs_eta_max"]) & (pt > ENVELOPE["pt_min_gev"])


def delta_r(truth_four_vector: np.ndarray, reco_four_vector: np.ndarray) -> float:
    def eta_of(vec):
        pt = float(np.hypot(vec[0], vec[1]))
        pz = float(vec[2])
        magnitude = float(np.hypot(pt, pz))
        if magnitude - abs(pz) <= 0:
            return float(np.copysign(1e9, pz))
        return 0.5 * float(np.log((magnitude + pz) / (magnitude - pz)))

    if float(np.hypot(truth_four_vector[0], truth_four_vector[1])) <= 0:
        return float("inf")
    if float(np.hypot(reco_four_vector[0], reco_four_vector[1])) <= 0:
        return float("inf")
    d_eta = eta_of(truth_four_vector) - eta_of(reco_four_vector)
    d_phi = float(np.arctan2(truth_four_vector[1], truth_four_vector[0]) -
                  np.arctan2(reco_four_vector[1], reco_four_vector[0]))
    while d_phi > np.pi:
        d_phi -= 2 * np.pi
    while d_phi < -np.pi:
        d_phi += 2 * np.pi
    return float(np.hypot(d_eta, d_phi))


def read_delphes_muons(path: Path) -> dict[str, np.ndarray]:
    with uproot.open(path) as handle:
        tree = handle["Delphes"]
        branches = set(tree.keys())
        needed = {
            "PT": "Muon/Muon.PT",
            "Eta": "Muon/Muon.Eta",
            "Phi": "Muon/Muon.Phi",
            "Charge": "Muon/Muon.Charge",
        }
        for label, branch in needed.items():
            if branch not in branches:
                raise KeyError(f"{path.name}: missing branch {branch}; available: {sorted(b for b in branches if 'Muon' in b)}")
        out = {label: tree[branch].array() for label, branch in needed.items()}
        # optional gen-level cross-check
        for label, branch in (
            ("gen_pid", "Particle/Particle.PID"),
            ("gen_pt", "Particle/Particle.PT"),
            ("gen_eta", "Particle/Particle.Eta"),
            ("gen_phi", "Particle/Particle.Phi"),
        ):
            if branch in branches:
                out[label] = tree[branch].array()
    return out


def match_sample(truth: np.ndarray, muons: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, float, float]:
    """Return (reco (N,2,4), status (N,), dr (N,), max_dr_used, envelope_fraction)."""
    events = len(truth)
    reco = np.full((events, 2, 4), np.nan)
    status = np.full(events, -1, dtype=np.int8)
    dr = np.full((events, 2), np.nan)
    envelope = truth_envelope_mask(truth)
    max_dr = 0.0
    for index in range(events):
        if not bool(envelope[index].all()):
            status[index] = 4  # truth outside the declared envelope
            continue
        pt = np.asarray(muons["PT"][index], dtype=np.float64)
        eta = np.asarray(muons["Eta"][index], dtype=np.float64)
        phi = np.asarray(muons["Phi"][index], dtype=np.float64)
        charge = np.asarray(muons["Charge"][index], dtype=np.float64)
        if len(pt) == 0:
            status[index] = 2
            continue
        vectors = four_vector(pt, eta, phi, MU)
        # truth order is mu- then mu+; the Delphes collection is not ordered,
        # so candidates are selected by charge and matched by DeltaR.
        wanted = (-1.0, 1.0)
        chosen = []
        ambiguous = False
        for slot, sign in enumerate(wanted):
            candidates = np.where(charge == sign)[0]
            if len(candidates) == 0:
                chosen.append(None)
                continue
            distances = [delta_r(truth[index, slot], vectors[c]) for c in candidates]
            best = int(np.argmin(distances))
            if distances[best] > DR_MAX:
                chosen.append(None)
                continue
            if sum(1 for value in distances if value <= DR_MAX) > 1:
                ambiguous = True
            chosen.append(candidates[best])
            dr[index, slot] = distances[best]
            max_dr = max(max_dr, distances[best])
        if ambiguous:
            status[index] = 3
            continue
        if chosen[0] is None and chosen[1] is None:
            status[index] = 2
        elif chosen[0] is None or chosen[1] is None:
            status[index] = 1
        else:
            status[index] = 0
            reco[index, 0] = vectors[chosen[0]]
            reco[index, 1] = vectors[chosen[1]]
    return reco, status, dr, max_dr, float(envelope.all(axis=1).mean())


def group_split(row_indices: np.ndarray, seed: int) -> np.ndarray:
    """Deterministic 70/10/20 split by group (= truth row index)."""
    unique = np.unique(row_indices)
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(unique))
    n_train = int(round(0.7 * len(unique)))
    n_val = int(round(0.1 * len(unique)))
    assignment = {}
    for rank, position in enumerate(order):
        if rank < n_train:
            value = 0
        elif rank < n_train + n_val:
            value = 1
        else:
            value = 2
        assignment[int(unique[position])] = value
    return np.array([assignment[int(value)] for value in row_indices], dtype=np.int8)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root-dir", type=Path, required=True, help="directory with Delphes output")
    parser.add_argument("--hepmc2-dir", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "hepmc2")
    parser.add_argument("--manifest", type=Path, required=True, help="RUN_MANIFEST.tsv")
    parser.add_argument("--output", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--split-seed", type=int, default=20261007)
    args = parser.parse_args()

    root_dir = args.root_dir.expanduser().resolve()
    manifest_rows = []
    with args.manifest.open(encoding="utf-8") as handle:
        header = handle.readline().rstrip("\n").split("\t")
        for line in handle:
            fields = line.rstrip("\n").split("\t")
            if len(fields) == len(header):
                manifest_rows.append(dict(zip(header, fields)))
    if not manifest_rows:
        raise ValueError(f"empty manifest {args.manifest}")

    def manifest_for(label: str) -> dict:
        for row in manifest_rows:
            if row["label"] == label:
                return row
        raise KeyError(f"no manifest row for {label}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    summary: dict[str, dict] = {}

    with h5py.File(args.output, "w") as output:
        output.attrs["schema_version"] = 1
        output.attrs["created_utc"] = datetime.now(timezone.utc).isoformat()
        output.attrs["envelope"] = json.dumps(ENVELOPE)
        output.attrs["truth_convention"] = (
            "post-FSR bare muons, mu- then mu+, (px,py,pz,E) in GeV, float32"
        )
        output.attrs["matching"] = (
            f"charge exact + DeltaR < {DR_MAX} against the truth direction; "
            "status 0=both matched, 1=one, 2=none, 3=ambiguous, 4=truth outside envelope"
        )
        output.attrs["split_seed"] = args.split_seed
        output.attrs["manifest_path"] = str(args.manifest)

        for sample in SAMPLES:
            row = manifest_for(f"main_{sample}")
            truth_sidecar = np.load(args.hepmc2_dir / f"{sample}.hepmc2.truth.npz")
            truth = truth_sidecar["four_vectors"].astype(np.float64)
            row_index = truth_sidecar["row_index"]
            component = truth_sidecar["component_id"]
            provenance = json.loads(
                (args.hepmc2_dir / f"{sample}.hepmc2.json").read_text(encoding="utf-8")
            )
            muons = read_delphes_muons(root_dir / row["output"])
            reco, status, dr, max_dr, envelope_fraction = match_sample(truth, muons)
            split = group_split(row_index, args.split_seed)

            group = output.require_group(sample)
            group.create_dataset("truth", data=truth.astype(np.float32))
            group.create_dataset("reco", data=reco.astype(np.float32))
            group.create_dataset("match_status", data=status)
            group.create_dataset("delta_r", data=dr.astype(np.float32))
            group.create_dataset("row_index", data=row_index)
            group.create_dataset("component_id", data=component)
            group.create_dataset("split", data=split)
            group.attrs["card"] = row["card"]
            group.attrs["card_sha256"] = row["card_sha256"]
            group.attrs["input"] = row["input"]
            group.attrs["input_sha256"] = row["input_sha256"]
            group.attrs["output"] = row["output"]
            group.attrs["output_sha256"] = row["output_sha256"]
            group.attrs["wall_seconds"] = float(row["wall_s"]) if row["wall_s"] else None
            group.attrs["maxrss_kb"] = int(row["maxrss_kb"]) if row["maxrss_kb"] else None
            group.attrs["prior_path"] = provenance["prior_path"]
            group.attrs["prior_sha256"] = provenance["prior_sha256"]
            group.attrs["truth_variant"] = provenance["truth_variant"]
            group.attrs["generation_cuts"] = json.dumps(provenance["generation_cuts"])
            group.attrs["max_delta_r"] = max_dr
            group.attrs["envelope_fraction_2mu"] = envelope_fraction

            # gen-level cross-check: do the gen muons in the Delphes file equal the input truth?
            gen_check = None
            if "gen_pid" in muons:
                gen_ok = 0
                considered = 0
                for index in range(len(truth)):
                    pid = np.asarray(muons["gen_pid"][index])
                    if len(pid) != 2 or sorted(int(v) for v in pid) != [-13, 13]:
                        continue
                    considered += 1
                    pt = np.asarray(muons["gen_pt"][index], dtype=np.float64)
                    eta = np.asarray(muons["gen_eta"][index], dtype=np.float64)
                    phi = np.asarray(muons["gen_phi"][index], dtype=np.float64)
                    vectors = four_vector(pt, eta, phi, MU)
                    order = [0, 1] if int(pid[0]) == 13 else [1, 0]
                    if all(delta_r(truth[index, slot], vectors[source]) < 1e-4
                           for slot, source in enumerate(order)):
                        gen_ok += 1
                gen_check = gen_ok / considered if considered else -1.0
            group.attrs["gen_muon_events_considered"] = considered if "gen_pid" in muons else 0
            group.attrs["gen_muon_matches_input_fraction"] = -1.0 if gen_check is None else gen_check

            summary[sample] = {
                "events": int(len(truth)),
                "status_counts": {str(k): int((status == k).sum()) for k in range(5)},
                "acceptance_2mu": float((status == 0).mean()),
                "envelope_fraction_2mu": envelope_fraction,
                "max_delta_r": max_dr,
                "gen_muon_matches_input_fraction": gen_check,
                "wall_seconds": float(row["wall_s"]) if row["wall_s"] else None,
                "output_bytes": int(row["bytes"]),
                "prior": provenance["prior_path"],
            }

            # ---- fixed-truth replay replicas ---------------------------------
            replica_rows = [r for r in manifest_rows if r["label"].startswith(f"replay_{sample}_r")]
            if not replica_rows:
                continue
            replica_rows.sort(key=lambda r: r["label"])
            replay_sidecar = np.load(args.hepmc2_dir / f"replay_{sample}.hepmc2.truth.npz")
            replay_truth = replay_sidecar["four_vectors"].astype(np.float64)
            replay_index = replay_sidecar["row_index"]
            stack = np.full((len(replica_rows), len(replay_truth), 2, 4), np.nan, dtype=np.float32)
            replica_status = np.full((len(replica_rows), len(replay_truth)), -1, dtype=np.int8)
            for position, replica in enumerate(replica_rows):
                replica_muons = read_delphes_muons(root_dir / replica["output"])
                replica_reco, replica_st, _, _, _ = match_sample(replay_truth, replica_muons)
                stack[position] = replica_reco.astype(np.float32)
                replica_status[position] = replica_st
            replay_group = output.require_group(f"replay_{sample}")
            replay_group.create_dataset("truth", data=replay_truth.astype(np.float32))
            replay_group.create_dataset("reco", data=stack)
            replay_group.create_dataset("match_status", data=replica_status)
            replay_group.create_dataset("row_index", data=replay_index)
            replay_group.create_dataset(
                "split", data=group_split(replay_index, args.split_seed + 1)
            )
            replay_group.attrs["replicas"] = len(replica_rows)
            replay_group.attrs["card"] = replica_rows[0]["card"]
            replay_group.attrs["card_sha256"] = replica_rows[0]["card_sha256"]
            replay_group.attrs["outputs"] = json.dumps([r["output"] for r in replica_rows])
            replay_group.attrs["output_sha256"] = json.dumps([r["output_sha256"] for r in replica_rows])
            summary[f"replay_{sample}"] = {
                "events": int(len(replay_truth)),
                "replicas": len(replica_rows),
                "acceptance_2mu": float((replica_status[0] == 0).mean()),
            }

        # ---- misspecification control samples --------------------------------
        for sample in ("jpsi", "z"):
            row = manifest_for(f"misspec_{sample}")
            truth_sidecar = np.load(args.hepmc2_dir / f"{sample}.hepmc2.truth.npz")
            truth = truth_sidecar["four_vectors"].astype(np.float64)
            muons = read_delphes_muons(root_dir / row["output"])
            reco, status, dr, max_dr, envelope_fraction = match_sample(truth, muons)
            group = output.require_group(f"misspec_{sample}")
            group.create_dataset("truth", data=truth.astype(np.float32))
            group.create_dataset("reco", data=reco.astype(np.float32))
            group.create_dataset("match_status", data=status)
            group.create_dataset("row_index", data=truth_sidecar["row_index"])
            group.attrs["card"] = row["card"]
            group.attrs["card_sha256"] = row["card_sha256"]
            group.attrs["max_delta_r"] = max_dr
            group.attrs["envelope_fraction_2mu"] = envelope_fraction
            summary[f"misspec_{sample}"] = {
                "events": int(len(truth)),
                "acceptance_2mu": float((status == 0).mean()),
                "max_delta_r": max_dr,
            }

        output.attrs["summary"] = json.dumps(summary, indent=2, sort_keys=True)

    print(f"wrote {args.output}")
    for name, block in summary.items():
        print(f"  {name:18s} {json.dumps(block)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
