"""Does the amplitude path stay alive when the mean map is ON, at FULL size?

Why this probe exists, before a 180-epoch run is spent. On 2026-10-14 a decoder
gradient defect was found: with `head.weight[:6] = 0` the mean pre-activation was
identically zero, so `d mean_delta / d hidden = 0` and 406,016 of 415,268 decoder
parameters were inert while the run still advertised 830,536 trainable. The fix was
to STRIP the mean rows. Every arm of the self-constraint line is therefore
mean-map-stripped, and re-enabling the mean map is exactly the change that could
reintroduce the defect.

`--smoke` cannot answer this: it builds a miniature model (`hidden_dims [64, 64]`,
`flow_steps 1`, 12,964 parameters) rather than the full `[256, 256, 256, 256]` with
two steps and 830,536, so its activity report is about a different network.

This probe builds the FULL model for both settings, runs one real forward/backward
on the amplitude path, and reports which tensors receive a gradient.

Run::

    python scripts_joint/mean_map_gradient_probe.py --config configs_joint/cms_Joint_runH_kneeAmpMeanOn.yaml
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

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


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH_kneeAmpMeanOn.yaml")
    parser.add_argument("--baseline-config", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH_kneeAmpTrain.yaml")
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--events", type=int, default=512)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "mean_map_gradient")
    args = parser.parse_args()
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    from cms_data import load_config  # noqa: E402
    from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
    from joint_model import apply_declared_strips, build_joint_autoencoder  # noqa: E402

    report: dict = {"configs": {}, "device": str(device)}
    for tag, path in (("mean_on", args.config), ("stripped_baseline", args.baseline_config)):
        config = resolve_joint_config(load_config(path))
        model_config = config["model"]
        print(f"\n== {tag}: hidden={model_config.get('hidden_dims')} "
              f"steps={model_config.get('flow_steps')} "
              f"mean_mode={model_config.get('mean_mode', 'neural')} "
              f"disable_mean_map={model_config.get('disable_mean_map')}")

        region_arrays, _cache_info, _region_configs, _pair = load_joint_regions(
            config, num_samples=args.events, use_cache=True
        )
        model = build_joint_autoencoder(
            model_config, region_arrays,
            config.get("muon_mass", 0.1056583755),
            config.get("daughter_masses"),
        ).to(device)
        apply_declared_strips(model, config)
        model.train()

        total = sum(p.numel() for p in model.parameters())
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"   total parameters {total}, requires_grad {trainable}")

        # One real batch from one region, and the amplitude path the trainer uses:
        # the decoder's noise correction is a function of the condition through the
        # shared trunk, so a gradient to the trunk is what "the amplitude is
        # learnable" means.
        region = config["region_order"][0]
        z_raw = region_arrays[region]["z_train"]
        n = min(args.events, len(z_raw))
        z = torch.as_tensor(
            np.ascontiguousarray(z_raw[:n].reshape(n, -1)), dtype=torch.float32,
            device=device,
        )
        for parameter in model.parameters():
            parameter.grad = None
        decoded = model.decode(z)
        # A term that reaches the amplitude: the dispersion of the decoded pair
        # mass depends on the injected sigma, so its gradient must flow through the
        # same trunk the sigma head uses.
        total_p4 = decoded.reshape(n, 2, 4).sum(dim=1)
        mass = torch.sqrt(torch.clamp(
            total_p4[:, 3] ** 2 - (total_p4[:, :3] ** 2).sum(-1), min=1e-12
        ))
        loss = mass.var()
        loss.backward()

        rows = []
        for name, parameter in model.named_parameters():
            if not parameter.requires_grad:
                continue
            grad = parameter.grad
            magnitude = float(grad.abs().sum()) if grad is not None else 0.0
            rows.append({"name": name, "numel": parameter.numel(),
                         "grad_abs_sum": magnitude})
        live = [r for r in rows if r["grad_abs_sum"] > 0.0]
        dead = [r for r in rows if r["grad_abs_sum"] == 0.0]
        decoder_live = [r for r in live if r["name"].startswith("decoder")]
        decoder_dead = [r for r in dead if r["name"].startswith("decoder")]

        print(f"   tensors with a gradient: {len(live)} / {len(rows)}")
        print(f"   DECODER tensors live: {len(decoder_live)}, dead: {len(decoder_dead)}"
              f"  ({sum(r['numel'] for r in decoder_dead)} dead parameters)")
        for row in sorted(decoder_live, key=lambda r: -r["numel"])[:6]:
            print(f"      live  {row['name']:<50} numel={row['numel']:<8} "
                  f"|grad|={row['grad_abs_sum']:.3e}")
        for row in sorted(decoder_dead, key=lambda r: -r["numel"])[:8]:
            print(f"      DEAD  {row['name']:<50} numel={row['numel']}")

        report["configs"][tag] = {
            "config": str(path.relative_to(REPO_ROOT)),
            "hidden_dims": model_config.get("hidden_dims"),
            "flow_steps": model_config.get("flow_steps"),
            "mean_mode": model_config.get("mean_mode", "neural"),
            "disable_mean_map": model_config.get("disable_mean_map"),
            "total_parameters": int(total),
            "trainable_parameters": int(trainable),
            "tensors_with_gradient": len(live),
            "tensors_total": len(rows),
            "decoder_tensors_live": len(decoder_live),
            "decoder_tensors_dead": len(decoder_dead),
            "decoder_dead_parameters": int(sum(r["numel"] for r in decoder_dead)),
            "dead_parameter_names": [r["name"] for r in dead][:40],
        }
        del model

    mean_on = report["configs"].get("mean_on", {})
    verdict = {
        "amplitude_path_alive": mean_on.get("decoder_tensors_dead", 1) == 0,
        "decoder_dead_parameters": mean_on.get("decoder_dead_parameters"),
        "full_size_model": (mean_on.get("flow_steps") or 0) >= 2,
    }
    if not verdict["full_size_model"]:
        verdict["diagnosis"] = (
            "the probe did not build the full-size model, so it says nothing about "
            "the run that would be launched"
        )
    elif verdict["amplitude_path_alive"]:
        verdict["diagnosis"] = (
            "every decoder tensor receives a gradient with the mean map ON at full "
            "size, so a 180-epoch run measures the mean map and not the 2026-10-14 "
            "defect"
        )
    else:
        verdict["diagnosis"] = (
            "the mean map re-opens the 2026-10-14 defect: decoder tensors are inert "
            "at full size, so the arm would waste 180 epochs"
        )
    report["verdict"] = verdict
    print(f"\nVERDICT: {verdict['diagnosis']}")

    (output_dir / "mean_map_gradient.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
