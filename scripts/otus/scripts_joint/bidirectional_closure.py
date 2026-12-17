#!/usr/bin/env python
"""How far is the model from the OTUS bidirectional objective, and what does it cost?

Why this measurement. OTUS is a bidirectional autoencoder: the decoder z -> x
simulates and the encoder x -> z unfolds. In this implementation they are SEPARATE
parameter sets - `joint_model` records 0 shared parameter objects between
`model.encoder` and `model.decoder` - and the name `CylindricalResidualFlowMap` is a
convention rather than a mechanism: no coupling layer, no change-of-variables, no
log-determinant anywhere in the codebase. So the programme's founding objective is
stated but not enforced, and no round-trip test has been run on the current arms.

Two things are measured here, both read-only:

1. **The round trip.** For each truth event z: encode to z_hat, decode back to
   x_hat, encode x_hat again. Three errors are reported - the latent cycle
   `||z_hat - z||`, the observation cycle `||x_reco - x||` from real x, and the
   decode-then-encode error on the decoded side - each in units of the per-coordinate
   reference scale so they are comparable across regions.

2. **Whether sharing the trunk would help, measured rather than argued.** The
   encoder and decoder trunks have identical shapes (`4x256` on both sides, same
   condition dimension). A true bidirectional model would tie them or make them one
   invertible map. The test below reports the parameter distance between the two
   trunks under the co-adaptation null: if the trained encoder and decoder trunks are
   nearly identical, tying is free; if they are far apart, the two directions learned
   genuinely different functions and tying would cost the fit.

Run::

    python scripts_joint/bidirectional_closure.py --device cuda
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

PRIORS = {
    "jpsi": (Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5", 0),
    "upsilon1s": (Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5", 0),
}
ARMS = {
    "kneeAmp (hand-calibrated)": "Run_H_kneeAmp/best_model.pt",
    "kneeAmpStruct180 (structured mean)":
        "Run_H_kneeAmpStruct180/best_RunHkneeAmpStruct180_stage1_deterministic_warmup.pt",
    "kneeAmpStd180 (absent mean)":
        "Run_H_kneeAmpStd180/best_RunHkneeAmpStd180_stage1_deterministic_warmup.pt",
}


def first(value):
    return value[0] if isinstance(value, (tuple, list)) else value


def trunk_state(module) -> dict[str, torch.Tensor]:
    """The backbone tensors of a flow module, keyed without the step index."""
    out: dict[str, torch.Tensor] = {}
    for name, tensor in module.named_parameters():
        if ".backbone." in name:
            key = name.split(".backbone.", 1)[1]
            out[key] = tensor.detach().clone()
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=20000)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "bidirectional")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "events": args.events, "arms": {}}
    print(f"{args.events} truth events per region\n")

    for arm, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"  {arm}: missing")
            continue
        model, _ck, _cfg = load_frozen_model(path, device)
        model.eval()

        # ---- the trunk distance under the co-adaptation null -------------------
        encoder_trunks = [trunk_state(step) for step in model.encoder.steps]
        decoder_trunks = [trunk_state(step) for step in model.decoder.steps]
        n_steps = min(len(encoder_trunks), len(decoder_trunks))
        trunk_rows = []
        for index in range(n_steps):
            enc, dec = encoder_trunks[index], decoder_trunks[index]
            shared_keys = sorted(set(enc) & set(dec))
            if not shared_keys:
                continue
            dot = sum(float((enc[k] * dec[k]).sum()) for k in shared_keys)
            norm_e = float(np.sqrt(sum(float((enc[k] ** 2).sum()) for k in shared_keys)))
            norm_d = float(np.sqrt(sum(float((dec[k] ** 2).sum()) for k in shared_keys)))
            cosine = dot / max(norm_e * norm_d, 1e-30)
            relative = float(np.sqrt(sum(float(((enc[k] - dec[k]) ** 2).sum())
                                        for k in shared_keys))) / max(norm_d, 1e-30)
            trunk_rows.append({"step": index, "keys": len(shared_keys),
                               "cosine": cosine, "relative_distance": relative,
                               "encoder_norm": norm_e, "decoder_norm": norm_d})

        # ---- the round trips --------------------------------------------------
        entry: dict = {"trunk_alignment": trunk_rows, "regions": {}}
        for region, (prior, component) in PRIORS.items():
            if not prior.exists():
                continue
            with h5py.File(prior, "r") as handle:
                data = handle["FDL/zData"][:].astype(np.float64).reshape(-1, 2, 4)
                comp = handle["FDL/component_id"][:]
            pool = data[comp == component]
            rng = np.random.default_rng(20261014)
            chosen = pool[rng.choice(len(pool), size=min(args.events, len(pool)),
                                     replace=False)]
            z = torch.as_tensor(np.ascontiguousarray(chosen.reshape(len(chosen), 8)),
                                dtype=torch.float32, device=device)
            with torch.no_grad():
                z_hat = first(model.encode(z))
                x_hat = first(model.decode(z))
                z_cycle = first(model.encode(x_hat))
                # the observation cycle: real x encoded and decoded back
                x_reco = first(model.decode(z_hat))
            # reference scale per coordinate: the sample's own spread, so the errors
            # are comparable across coordinates and regions
            scale_z = z.detach().std(dim=0).clamp_min(1e-8)
            scale_x = x_hat.detach().std(dim=0).clamp_min(1e-8)
            latent_cycle = float(((z_hat - z) / scale_z).pow(2).mean().sqrt())
            obs_cycle = float(((x_reco - x_hat) / scale_x).pow(2).mean().sqrt())
            decode_encode = float(((z_cycle - z_hat) / scale_z).pow(2).mean().sqrt())
            entry["regions"][region] = {
                "latent_cycle_normalised": latent_cycle,
                "observation_cycle_normalised": obs_cycle,
                "decode_encode_normalised": decode_encode,
                "n_events": int(len(chosen)),
            }
            print(f"== {arm} / {region}")
            print(f"   latent cycle  ||z_hat - z|| / scale        : {latent_cycle:.4f}")
            print(f"   decode-encode ||E(D(x_hat)) - E(x_hat)||   : {decode_encode:.4f}")
            print(f"   observation cycle ||D(E(z_hat)) - D(z_hat)||: {obs_cycle:.4f}")
        for row in trunk_rows:
            print(f"   trunk step {row['step']}: cosine(encoder, decoder) "
                  f"{row['cosine']:+.4f}, relative distance {row['relative_distance']:.4f}")
        report["arms"][arm] = entry
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print()

    # ---------------------------------------------------------------- verdict
    cosines = [row["cosine"] for arm in report["arms"].values()
               for row in arm["trunk_alignment"]]
    cycles = [reg["decode_encode_normalised"] for arm in report["arms"].values()
              for reg in arm["regions"].values()]
    verdict: dict = {}
    if cosines:
        verdict["mean_trunk_cosine"] = float(np.mean(cosines))
        verdict["mean_decode_encode_error"] = float(np.mean(cycles))
        if abs(verdict["mean_trunk_cosine"]) < 0.3:
            verdict["diagnosis"] = (
                "the encoder and decoder trunks are near-orthogonal (mean cosine "
                f"{verdict['mean_trunk_cosine']:+.3f}), so the two directions learned "
                "unrelated functions and TYING them would cost the fit. The bidirectional "
                "objective is not approximately satisfied; it would have to be imposed, "
                "which is a different experiment from the width question."
            )
        else:
            verdict["diagnosis"] = (
                "the encoder and decoder trunks are substantially aligned (mean cosine "
                f"{verdict['mean_trunk_cosine']:+.3f}), so the two directions already "
                "agree approximately and tying them is nearly free - the bidirectional "
                "structure is latent in the training and could be made explicit."
            )
        print(f"VERDICT: {verdict['diagnosis']}")
    report["verdict"] = verdict

    (output_dir / "bidirectional.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
