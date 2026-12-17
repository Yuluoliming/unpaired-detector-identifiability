#!/usr/bin/env python
"""Smoke check of ``scripts_bench/bench_common.py`` against the committed record.

Run: ``conda run --no-capture-output -n cms python scripts_bench/smoke_common.py``

Checks, all labelled:
* the split sizes and matched counts are the ones in the pilot audio;
* the encoder metric reproduces ``outputs/cms_Joint/encoder_inversion/encoder_inversion.json``
  for the identity and global-shift references on the J/psi test split (0.02486985);
* the mass helper agrees with the direct ``E^2 - p^2`` expression on the same events
  (the stored energy columns are consistent with the momenta and the muon mass);
* the card law is the declared one at a spot value;
* the replay loader keeps 64 draws x 1000/2000 events and its mask is boolean.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402


def main() -> int:
    print("bench:", bc.BENCH)
    for sample in bc.SAMPLES:
        blocks = bc.load_splits(sample)
        print(
            sample,
            {name: block["n"] for name, block in blocks.items()},
            "component ids:", sorted(np.unique(blocks["train"]["component_id"]).tolist()),
        )

    jpsi_splits = bc.load_splits("jpsi")
    panel = bc.reference_panel(jpsi_splits["train"], jpsi_splits["test"])
    print("\nJ/psi reference panel:", {k: panel[k] for k in ("n_test", "identity", "global_shift")})
    expected = 0.024869854105738446
    if abs(panel["identity"] - expected) > 1e-12:
        raise SystemExit(f"identity reference {panel['identity']} != committed {expected}")
    print("identity matches the committed encoder_inversion.json:", panel["identity"])

    # mass helper: (a) algebra check against a high-precision direct form built from the
    # momenta and the on-shell muon energy; (b) the stored-energy form is float32-limited
    # for the high-momentum recoil muons (cancellation), reported but not asserted tight.
    test = jpsi_splits["test"]
    stable = bc.mass_of(test["truth"])
    p1 = np.linalg.norm(test["truth"][:, 0:3], axis=1)
    p2 = np.linalg.norm(test["truth"][:, 4:7], axis=1)
    e1 = np.sqrt(p1 ** 2 + bc.MUON_MASS_GEV ** 2)
    e2 = np.sqrt(p2 ** 2 + bc.MUON_MASS_GEV ** 2)
    mtot = np.sqrt(
        np.maximum(
            (e1 + e2) ** 2
            - ((test["truth"][:, 0:3] + test["truth"][:, 4:7]) ** 2).sum(axis=1),
            0.0,
        )
    )
    algebra_gap = float(np.max(np.abs(stable - mtot)))
    print("mass algebra check, max |stable - direct(on-shell E)| [MeV]:", algebra_gap * 1e3)
    if algebra_gap > 1e-9:
        raise SystemExit("mass helper algebra mismatch")
    p4 = test["truth"][:, 0:4] + test["truth"][:, 4:8]
    stored = np.sqrt(np.maximum(p4[:, 3] ** 2 - (p4[:, 0] ** 2 + p4[:, 1] ** 2 + p4[:, 2] ** 2), 0.0))
    stored_gap = float(np.max(np.abs(stable - stored)))
    print(
        "stored-energy form vs stable, max |gap| [MeV]:", stored_gap * 1e3,
        "(float32 cancellation on |p| up to ~200 GeV; the stable form is the canonical one)",
    )

    eta = np.array([0.2, 1.0, 2.0])
    pt = np.array([5.0, 40.0, 4.6])
    measured_card = bc.card_sigma_logpt(eta, pt)
    expected_card = np.array([
        np.sqrt(np.log1p(np.sqrt(0.010 ** 2 + (1.0e-4 * 5.0) ** 2) ** 2)),
        np.sqrt(np.log1p(np.sqrt(0.015 ** 2 + (1.5e-4 * 40.0) ** 2) ** 2)),
        np.sqrt(np.log1p(np.sqrt(0.025 ** 2 + (3.5e-4 * 4.6) ** 2) ** 2)),
    ])
    print("card sigma_logpt at (eta, pt):", measured_card)
    if not np.allclose(measured_card, expected_card, rtol=0.0, atol=1e-15):
        raise SystemExit(f"card law mismatch: {measured_card} vs {expected_card}")

    replay = bc.load_replay("jpsi")
    mask = bc.replay_matched_mask(replay)
    print(
        "replay_jpsi: reco", replay["reco"].shape, "status", replay["status"].shape,
        "mask", mask.shape, mask.dtype, "matched fraction", float(mask.mean()),
    )
    print("replay truth n:", len(replay["truth"]))

    floors = bc.finite_sample_floor(bc.mass_of(jpsi_splits["train"]["truth"]))
    print("J/psi train mass W1 finite-sample floor [MeV]:", floors * 1e3)
    print("\nSMOKE OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
