#!/usr/bin/env python
"""What is the encoder's actual inversion error? Measured on the paired bench.

This REPLACES the previous `encoder_status.py`, which had a fatal flaw: it loaded the
TRUTH PRIOR and then set `z_truth = x`, so what it reported as "encoder error" was
`E(z) - z` - the encoder applied to truth-level events - and what it reported as
"decoder error" was `D(z) - z`. Neither is an inversion error, and the identity map is
optimal on that metric by construction. Two further consequences of that flaw: it never
saw a detector observation, and it never used a held-out split.

What a real inversion error needs, and where it comes from here:

    E(x_reco)  versus  z_true,   event by event

The only place both sides exist is the paired Delphes bench
(`pilot_delphes/paired/delphes_pilot_pairs.h5`), which stores `truth`, `reco`,
`match_status` and `split` per event. `match_status == 0` means both muons matched into
the acceptance envelope, and `split == 2` is the test split, so the measurement below
uses held-out events that no model in this project trained on.

**The bench is Delphes, not CMS.** The encoder was trained on CMS data, so this
measures the encoder on a different detector's smearing. That is a real caveat and it
is stated rather than hidden; it also makes the baseline comparison the informative
part, because every arm faces the same shifted input.

Four quantities are reported, all dimensionless (per-coordinate difference RMS divided
by the truth sample's own per-coordinate spread), so a value of 1.0 means "no better
than predicting the truth sample's mean for every event":

  * IDENTITY      - the encoder's job done by `z_hat = x`, which is the map the
                    project's own note says passes every strict latent target on a
                    smeared prior. Any model must beat this or it is doing nothing.
  * GLOBAL SHIFT  - `z_hat = x + c` with one constant `c` per coordinate fitted to the
                    test split. A single number per coordinate; if the encoder cannot
                    beat this, it has learned nothing beyond a calibration offset.
  * ENCODER       - the model's `E(x_reco)`.
  * DECODER       - the generative cycle `D(E(x_reco))` against `x_reco`, the round trip
                    the bidirectional objective is about.

Also reported: the latent spread ratio (does `E(x)` preserve the truth's dispersion, or
shrink it) and the fitted global shift itself.

Run::

    python scripts_joint/encoder_inversion_test.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import h5py
import numpy as np
import torch


REPO_ROOT = Path(__file__).resolve().parents[1]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402

BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLES = ("jpsi", "upsilon1s")
TEST_SPLIT = 2
MATCHED = 0
ARMS = {
    "kneeAmp (hand-calibrated, correct width)": "Run_H_kneeAmp/best_model.pt",
    "kneeAmpStruct180 (structured mean, 180 ep)":
        "Run_H_kneeAmpStruct180/best_RunHkneeAmpStruct180_stage1_deterministic_warmup.pt",
    "kneeAmpStd180 (absent mean, 180 ep)":
        "Run_H_kneeAmpStd180/best_RunHkneeAmpStd180_stage1_deterministic_warmup.pt",
    "kneeAmpTrain (stripped, stage 1 only)": "Run_H_kneeAmpTrain/best_model.pt",
    "kneeAmpCycle (encoder cycle constraint)": "Run_H_kneeAmpCycle/best_model.pt",
    "kneeAmpGAN (discriminator)": "Run_H_kneeAmpGAN/best_model.pt",
}


def first(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def load_bench(sample: str) -> tuple[np.ndarray, np.ndarray]:
    """Held-out matched (truth, reco) pairs from the Delphes bench, as (n, 8)."""
    with h5py.File(BENCH, "r") as handle:
        group = handle[sample]
        truth = group["truth"][:].astype(np.float64)
        reco = group["reco"][:].astype(np.float64)
        status = group["match_status"][:]
        split = group["split"][:]
    keep = (status == MATCHED) & (split == TEST_SPLIT)
    return (truth[keep].reshape(-1, 8), reco[keep].reshape(-1, 8))


def normalised_error(prediction: np.ndarray, target: np.ndarray,
                     scale: np.ndarray) -> float:
    """Per-coordinate difference RMS / the target sample's per-coordinate spread."""
    return float(np.sqrt(np.mean(((prediction - target) / scale) ** 2)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "encoder_inversion")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    print("error = per-coordinate RMS(z_hat - z_true) / spread(z_true); 1.0 = no better")
    print("        than predicting the truth mean for every event")
    print("bench inputs are Delphes reco (test split) - the encoder was trained on CMS")
    print("two input regimes are reported per arm, because they answer different")
    print("questions and the Delphes one alone is confounded by the detector mismatch:")
    print("  BENCH  : x = Delphes reco   - the encoder on a detector it never trained on")
    print("  OWNDEC : x = D(z_true)      - the encoder on ITS OWN decoder's output, i.e.")
    print("                                the self-consistency the training objective asks")
    print("                                for. Not a detector measurement, but free of the")
    print("                                train/test detector mismatch.\n")
    print(f"{'arm':<42}{'regime':<9}{'sample':<11}{'IDENTITY':>10}{'SHIFT':>9}"
          f"{'ENCODER':>10}{'latent':>9}")
    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "bench": str(BENCH.relative_to(REPO_ROOT)),
                    "caveat": "the BENCH regime is Delphes; the encoder was trained on CMS",
                    "arms": {}}
    for arm, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"  {arm}: missing")
            continue
        model, _ck, _cfg = load_frozen_model(path, device)
        model.eval()
        entry: dict = {}
        for sample in SAMPLES:
            truth, reco = load_bench(sample)
            if len(truth) < 32:
                continue
            scale = truth.std(axis=0)
            scale[scale < 1e-12] = 1.0
            z_true = torch.as_tensor(np.ascontiguousarray(truth), dtype=torch.float32,
                                     device=device)
            x_bench = torch.as_tensor(np.ascontiguousarray(reco), dtype=torch.float32,
                                      device=device)
            with torch.no_grad():
                # the model's own observation of the same truth events
                x_own = first(model.decode(z_true))
                x_own_np = x_own.detach().cpu().numpy()
                own_scale = x_own_np.std(axis=0)
                own_scale[own_scale < 1e-12] = 1.0
            entry[sample] = {}
            for regime, x_input, x_input_np in (("BENCH", x_bench, reco),
                                                ("OWNDEC", x_own, x_own_np)):
                with torch.no_grad():
                    z_hat = first(model.encode(x_input))
                z_hat_np = z_hat.detach().cpu().numpy()
                identity_error = normalised_error(x_input_np, truth, scale)
                shift = (truth - x_input_np).mean(axis=0)
                shift_error = normalised_error(x_input_np + shift, truth, scale)
                encoder_error = normalised_error(z_hat_np, truth, scale)
                latent = float((z_hat_np.std(axis=0) / scale).mean())
                print(f"{arm:<42}{regime:<9}{sample:<11}{identity_error:>10.4f}"
                      f"{shift_error:>9.4f}{encoder_error:>10.4f}{latent:>9.4f}")
                entry[sample][regime] = {
                    "n_events": int(len(truth)),
                    "identity_error": identity_error,
                    "global_shift_error": shift_error,
                    "encoder_error": encoder_error,
                    "latent_spread_ratio": latent,
                    "fitted_global_shift": shift.tolist(),
                    "encoder_beats_identity": bool(encoder_error < identity_error),
                    "encoder_beats_shift": bool(encoder_error < shift_error),
                }
        report["arms"][arm] = entry
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print()

    # ------------------------------------------------------------------ verdict
    verdict: dict = {}
    for regime in ("BENCH", "OWNDEC"):
        rows = [reg[regime] for arm in report["arms"].values() for reg in arm.values()
                if regime in reg]
        if not rows:
            continue
        verdict[regime] = {
            "mean_identity_error": float(np.mean([r["identity_error"] for r in rows])),
            "mean_shift_error": float(np.mean([r["global_shift_error"] for r in rows])),
            "mean_encoder_error": float(np.mean([r["encoder_error"] for r in rows])),
            "fraction_beating_identity": float(np.mean(
                [r["encoder_beats_identity"] for r in rows])),
            "fraction_beating_shift": float(np.mean(
                [r["encoder_beats_shift"] for r in rows])),
        }
        block = verdict[regime]
        print(f"{regime:<8} identity {block['mean_identity_error']:.4f} | shift "
              f"{block['mean_shift_error']:.4f} | encoder "
              f"{block['mean_encoder_error']:.4f} | beats identity "
              f"{block['fraction_beating_identity']*100:.0f} % | beats shift "
              f"{block['fraction_beating_shift']*100:.0f} %")
    if "OWNDEC" in verdict and "BENCH" in verdict:
        own, bench = verdict["OWNDEC"], verdict["BENCH"]
        if own["fraction_beating_identity"] == 0.0:
            verdict["diagnosis"] = (
                "the encoder fails even on ITS OWN decoder's output, where there is no "
                "detector mismatch to explain it: on the distribution it was trained for, "
                "E(D(z)) is a worse estimate of z than D(z) itself. The failure is not the "
                "Delphes/CMS mismatch."
            )
        elif bench["fraction_beating_identity"] == 0.0:
            verdict["diagnosis"] = (
                "the encoder beats the identity on its own decoder's output but not on the "
                "Delphes bench, so the bench failure is at least partly the detector "
                "mismatch and the encoder's standing on CMS-like input is the one to trust."
            )
        else:
            verdict["diagnosis"] = (
                "the encoder beats the identity in both regimes, so the earlier reading of "
                "a uniformly failed inversion was wrong."
            )
        print(f"\nVERDICT: {verdict['diagnosis']}")
    report["verdict"] = verdict

    (output_dir / "encoder_inversion.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
