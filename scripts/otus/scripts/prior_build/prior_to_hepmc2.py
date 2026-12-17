#!/usr/bin/env python
"""Convert a truth prior HDF5 (FDL/zData) into HepMC2 IO_GenEvent ASCII.

Why this exists: the P1a pilot needs paired truth/reco at the Upsilon mass
scale, and the cheapest truth source is the *same* prior ensemble the models are
trained on (``data/jpsi_unified_bare_tms10.hdf5``,
``data/z_unified_bare_tms22p8.hdf5``,
``data/upsilon_prior_continuumReweighted.hdf5``). Those files store post-FSR
bare muons as ``FDL/zData`` with shape (N, 8) float32 and the column order
``mu_minus_px, mu_minus_py, mu_minus_pz, mu_minus_E, mu_plus_px, ...``, i.e.
exactly two muons per row - which is what a muon-only Delphes card needs.

The HepMC2 IO_GenEvent ASCII layout written here is the one this repository
already parses in ``scripts/prior_build/hepmc_to_prior_hdf5.py`` and
synthesizes in ``tests/test_hepmc_to_prior_hdf5.py``. It was verified against
Delphes 3.5.1 (conda-forge) in the 2026-10-06 preflight.

A sidecar ``<output>.truth.npz`` records the exact truth four-vectors, the source
row indices and the provenance (prior sha256, dataset, seed, component filter),
so the paired adapter never has to re-derive truth by parsing the ASCII back.

Read-only with respect to every prior: nothing under ``data/`` is written.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np

MU = 0.105658
COLUMNS = (
    "mu_minus_px,mu_minus_py,mu_minus_pz,mu_minus_E,"
    "mu_plus_px,mu_plus_py,mu_plus_pz,mu_plus_E"
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_hepmc2(path: Path, four_vectors: np.ndarray, weights: np.ndarray) -> None:
    """Write (N, 2, 4) mu- / mu+ four-vectors as HepMC2 IO_GenEvent ASCII."""
    lines = [
        "HepMC::Version 2.06.09\n",
        "HepMC::IO_GenEvent-START_EVENT_LISTING\n",
    ]
    for number, (event, weight) in enumerate(zip(four_vectors, weights)):
        lines.append(f"E {number} -1 -1.0 -1.0 -1.0 0 0 1 1 2 0 1 {float(weight):.16e}\n")
        lines.append('N 1 "Weight" \n')
        lines.append("U GEV MM\n")
        lines.append(f"C {1.0:.16e} {0.0:.16e}\n")
        lines.append("V -1 0 0 0 0 0 0 2 0\n")
        for barcode, pdg, vector in ((1, 13, event[0]), (2, -13, event[1])):
            px, py, pz, energy = (float(v) for v in vector)
            lines.append(
                f"P {barcode} {pdg} {px:.16e} {py:.16e} {pz:.16e} {energy:.16e} "
                f"{MU:.16e} 1 0 0 0 0\n"
            )
    lines.append("HepMC::IO_GenEvent-END_EVENT_LISTING\n")
    output = "".join(lines)
    path.write_text(output, encoding="ascii")
    return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--events", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=20261007)
    parser.add_argument("--dataset", default="FDL/zData")
    parser.add_argument("--component-dataset", default="FDL/component_id")
    parser.add_argument("--weight-dataset", default="FDL/weight")
    parser.add_argument(
        "--component-id",
        type=int,
        default=None,
        help="restrict to one component (e.g. 0 = upsilon1s in the continuum-reweighted prior)",
    )
    parser.add_argument(
        "--rows",
        default=None,
        help="explicit row indices (comma separated) - used to make a replay file "
        "of exactly the same truth events as another file",
    )
    args = parser.parse_args()

    prior_path = args.prior.expanduser().resolve()
    if not prior_path.exists():
        raise FileNotFoundError(prior_path)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    with h5py.File(prior_path, "r") as handle:
        data = np.asarray(handle[args.dataset], dtype=np.float64)
        attrs = {key: (value.item() if hasattr(value, "item") else value) for key, value in handle.attrs.items()}
        component = None
        if args.component_dataset in handle:
            component = np.asarray(handle[args.component_dataset])
        weight = None
        if args.weight_dataset in handle:
            weight = np.asarray(handle[args.weight_dataset], dtype=np.float64)

    if data.ndim != 2 or data.shape[1] != 8:
        raise ValueError(f"expected (N, 8) truth array, got {data.shape}")

    pool = np.arange(len(data))
    if args.component_id is not None:
        if component is None:
            raise ValueError("--component-id given but no component dataset in the prior")
        pool = pool[component[pool] == args.component_id]
        if len(pool) == 0:
            raise ValueError(f"component {args.component_id} is empty")
    if args.rows:
        requested = np.array([int(v) for v in args.rows.split(",") if v.strip()], dtype=int)
        if requested.max(initial=-1) >= len(data):
            raise IndexError("row index out of range")
        if args.component_id is not None and np.any(component[requested] != args.component_id):
            raise ValueError("--rows contains rows outside the requested component")
        selected = requested
    else:
        if args.events > len(pool):
            raise ValueError(f"requested {args.events} events but only {len(pool)} available")
        rng = np.random.default_rng(args.seed)
        selected = np.sort(rng.choice(pool, size=args.events, replace=False))

    four_vectors = data[selected].reshape(-1, 2, 4)
    if weight is None:
        weights = np.ones(len(selected))
    else:
        weights = weight[selected]

    write_hepmc2(args.output, four_vectors, weights)
    sidecar = args.output.with_suffix(args.output.suffix + ".truth.npz")
    np.savez_compressed(
        sidecar,
        four_vectors=four_vectors.astype(np.float32),
        row_index=selected.astype(np.int64),
        component_id=(np.full(len(selected), -1, dtype=np.int16) if component is None else component[selected].astype(np.int16)),
        weight=weights,
    )

    mass = np.sqrt(
        np.maximum(
            (four_vectors[:, 0, 3] + four_vectors[:, 1, 3]) ** 2
            - np.sum((four_vectors[:, 0, :3] + four_vectors[:, 1, :3]) ** 2, axis=1),
            0.0,
        )
    )
    pt = np.hypot(four_vectors[:, :, 0], four_vectors[:, :, 1])
    provenance = {
        "schema_version": 1,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "prior_path": str(prior_path),
        "prior_sha256": sha256_file(prior_path),
        "dataset": args.dataset,
        "events": int(len(selected)),
        "seed": args.seed,
        "component_id_filter": args.component_id,
        "columns": attrs.get("columns", COLUMNS),
        "particle_order": attrs.get("particle_order", "mu- (PDG 13) first; mu+ (PDG -13) second"),
        "truth_variant": attrs.get("truth_variant", "bare"),
        "truth_variant_definition": attrs.get("truth_variant_definition", "status-1 muon after final-state QED radiation"),
        "generation_cuts": attrs.get("generation_cuts"),
        "shower_settings": attrs.get("shower_settings"),
        "hep_version": attrs.get("HepMC_version"),
        "prior_region": attrs.get("region"),
        "sidecar": str(sidecar),
        "mass_mean_gev": float(mass.mean()),
        "mass_std_gev": float(mass.std()),
        "single_muon_pt_median_gev": float(np.median(pt)),
        "single_muon_pt_min_gev": float(pt.min()),
        "single_muon_abs_eta_max": float(
            np.max(np.abs(0.5 * np.log((np.hypot(pt, four_vectors[:, :, 2]) + four_vectors[:, :, 2]) /
                                       np.maximum(np.hypot(pt, four_vectors[:, :, 2]) - four_vectors[:, :, 2], 1e-12))))
        ),
    }
    provenance_path = args.output.with_suffix(args.output.suffix + ".json")
    provenance_path.write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")

    print(
        f"{args.output.name}: {len(selected)} events | mass {mass.mean():.3f} +/- {mass.std():.3f} GeV "
        f"| single-muon pT median {np.median(pt):.2f} GeV, min {pt.min():.2f} GeV "
        f"| |eta| max {provenance['single_muon_abs_eta_max']:.2f}"
    )
    print(f"  sidecar  : {sidecar.name}")
    print(f"  provenance: {provenance_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
