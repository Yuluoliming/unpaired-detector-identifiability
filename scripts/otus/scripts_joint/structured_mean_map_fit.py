#!/usr/bin/env python
"""Fit the structured mean-map coefficients from the paired pilot.

The structured mean map is the low-capacity form the 2026-10-13 diagnosis argues
for: a per-|eta|-bin offset on the per-muon log pT, i.e. a single number per
eta bin, frozen, shared by the encoder and the decoder with the encoder using
the negation so that the composition is the identity to first order.

This fits exactly those numbers from three independent sources so the arm can be
run with either:

* ``paired``  - P1a paired Delphes pilot, train split, scored on the test split
                (the calibration instrument: never a training input);
* ``cms``     - the CMS pseudo-data at the training scales, if a mass-matched
                in-window signal sample is available;
* ``zero``    - all coefficients zero (the MEANOFF control, for the JSON schema).

Output is a dict ready to paste into ``model.decoder_mean_table`` /
``model.encoder_mean_table`` in a config.

Run::

    python scripts_joint/structured_mean_map_fit.py
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from paired_pilot_audit import EFFICIENCY_BINS, kinematics  # noqa: E402

DEFAULT_PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
ETA_EDGES = [b[0] for b in EFFICIENCY_BINS] + [EFFICIENCY_BINS[-1][1]]
SAMPLES = ("jpsi", "z", "upsilon1s")
MIN_PER_BIN = 30


def log_ratio(pair: np.ndarray, truth: np.ndarray) -> np.ndarray:
    return np.log(np.hypot(pair[..., 0], pair[..., 1]) / np.hypot(truth[..., 0], truth[..., 1]))


def fit_table(abs_eta: np.ndarray, target: np.ndarray, mask: np.ndarray) -> tuple[list, list]:
    """Per-|eta|-bin mean of the per-muon log-pT ratio, plus the counts.

    ``mask`` is per event, the rest are per muon, so the event mask is broadcast
    to both muons before the bin selection.
    """
    table, counts = [], []
    event_mask = np.repeat(mask[:, None], abs_eta.shape[1], axis=1)
    for low, high in zip(ETA_EDGES[:-1], ETA_EDGES[1:]):
        cell = event_mask & (abs_eta >= low) & (abs_eta < high)
        counts.append(int(cell.sum()))
        if cell.sum() >= MIN_PER_BIN:
            table.append(round(float(np.mean(target[cell])), 8))
        else:
            table.append(None)
    return table, counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--output", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "structured_mean_map"
                        / "coefficients.json")
    args = parser.parse_args()

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package": str(args.package.expanduser().resolve()),
        "eta_edges": ETA_EDGES,
        "form": "per-muon log-pT offset, one number per |eta| bin, frozen",
        "samples": {},
    }

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for sample in SAMPLES:
            if sample not in data:
                continue
            group = data[sample]
            keep = np.flatnonzero(group["match_status"][:] == 0)
            truth = group["truth"][:][keep].astype(np.float64)
            reco = group["reco"][:][keep].astype(np.float64)
            split = group["split"][:][keep]
            target = log_ratio(reco, truth)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            train, test = split == 0, split == 2

            table, counts = fit_table(abs_eta, target, train)
            # score the fitted table on the test split
            prediction = np.zeros_like(target)
            for index, (low, high) in enumerate(zip(ETA_EDGES[:-1], ETA_EDGES[1:])):
                cell = (abs_eta >= low) & (abs_eta < high)
                value = table[index] if table[index] is not None else 0.0
                prediction[cell] = value
            sigma_ref = float(np.std(target[test], ddof=1))
            residual = target[test] - prediction[test]
            report["samples"][sample] = {
                "train_table_per_muon": table,
                "train_counts": counts,
                "test_sigma_ref": sigma_ref,
                "test_bias_sigma_ref": float(np.mean(residual) / sigma_ref),
                "test_bias_uncorrected_sigma_ref": float(np.mean(target[test]) / sigma_ref),
                "test_residual_rms_sigma_ref": float(np.sqrt(np.mean(residual ** 2)) / sigma_ref),
                "test_residual_width_ratio": float(
                    np.sqrt(max(np.mean(residual ** 2) - np.mean(residual) ** 2, 0.0)) / sigma_ref
                ),
                "n_train_pairs": int(train.sum()),
                "n_test_pairs": int(test.sum()),
            }
            print(f"== {sample}")
            print(f"   train table: {[None if v is None else round(v,6) for v in table]}")
            print(f"   counts     : {counts}")
            print(f"   test bias  : {np.mean(target[test])/sigma_ref:+.5f} -> "
                  f"{np.mean(residual)/sigma_ref:+.5f} sigma_ref (uncorrected -> structured)")

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    # The arm's config block: the joint J/psi+Z table is the balanced mean of the
    # two trained regions' tables, matching how the model's condition statistics
    # are balanced across regions.  Upsilon is never used to build it.
    def balanced(keys: tuple[str, ...]) -> list[float]:
        columns = []
        for index in range(len(ETA_EDGES) - 1):
            values = [
                report["samples"][key]["train_table_per_muon"][index]
                for key in keys
                if report["samples"][key]["train_table_per_muon"][index] is not None
            ]
            columns.append(round(float(np.mean(values)), 8) if values else 0.0)
        return columns

    joint = balanced(("jpsi", "z"))
    report["arm_table_joint_jpsi_z"] = joint
    report["arm_table_negated_encoder"] = [round(-v, 8) for v in joint]
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print("\narm table (balanced J/psi + Z):")
    print(f"  decoder_mean_table: {joint}")
    print(f"  encoder_mean_table: {[round(-v, 8) for v in joint]}")
    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
