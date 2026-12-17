#!/usr/bin/env python
"""Would the stage-2/3 schedule re-widen the response? Measure it, do not assume.

The question this answers. Six arms of this goal (memory 1.58-1.65) all measured
the delivered 1S peak BELOW the CMS width, with the injected per-muon sigma and
the delivered peak corresponding one-to-one (r = 0.98). Every one of those arms
ran stage 1 only. The natural hope is that stages 2 and 3 widen the response back,
because they are named after noise.

WHAT THE SCHEDULE ACTUALLY DOES, read from `config.resolved.json` on the one run
that executed all three stages (`Run_H_kneeStd`, 180 epochs):

    stage                            epochs   core   tail
    runH_stage1_deterministic_warmup     20    1.0    0.25
    runH_stage2_stochastic_core          80    1.0    0.25
    runH_stage3_stochastic_tail          80    1.0    0.5

So the core multiplier is 1.0 in every stage, which means stage 1 already runs the
full core noise and the "deterministic warmup" name is misleading; stage 2 changes
nothing about noise at all; and the only change in the whole 180-epoch schedule is
stage 3 lifting the TAIL multiplier from 0.25 to 0.5. `Run_H_kneeStd`'s own history
confirms it - the tail multiplier steps 0.25 -> 0.5 around epoch 140 and the core
multiplier never leaves 1.0.

So the honest expectation is that little re-widening is available. This probe
measures how much, by setting the tail multiplier directly on a shipped checkpoint
and reading the delivered 1S peak - no training required.

Run::

    python scripts_joint/tail_noise_widening_probe.py --device cuda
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


try:
    from noise_layout import sigma_offset as noise_sigma_offset
except ImportError:  # scripts_joint/ added directly to sys.path
    from noise_layout import sigma_offset as noise_sigma_offset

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

UPSILON = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
CMS_PEAK_GEV = 0.084416
FIT_WINDOW = (9.00, 9.90)
BIN_MEV = 20.0

ARMS = {
    "free MLP (kneeStd, 180 ep full schedule)": "Run_H_kneeStd/best_model.pt",
    "free MLP (kneeAmpTrain, stage 1 only)": "Run_H_kneeAmpTrain/best_model.pt",
    "reference (kneeAmp, hand 1.10)": "Run_H_kneeAmp/best_model.pt",
}
# The tail multipliers the schedule can actually reach, plus 1.0 as an upper bound
# that NO stage in this programme uses.
TAIL_LADDER = (0.25, 0.5, 1.0)


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    squared = total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


def gaussian_plus_line(counts: np.ndarray, edges: np.ndarray) -> tuple[float, float]:
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    weight = 1.0 / np.sqrt(np.maximum(y, 1.0))
    guess = float(x[np.argmax(y)])
    span = float(x[-1] - x[0])

    def solve(mu, sigma):
        columns = [np.exp(-0.5 * ((x - mu) / sigma) ** 2), np.ones_like(x), x - guess]
        matrix = np.stack(columns, axis=1) * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(matrix, y * weight, rcond=None)
        residual = matrix @ coefficients - y * weight
        return float(residual @ residual)

    best = None
    for mu in np.linspace(guess - 0.10 * span, guess + 0.10 * span, 41):
        for sigma in np.linspace(0.02 * span, 0.30 * span, 45):
            chi2 = solve(mu, sigma)
            if best is None or chi2 < best[0]:
                best = (chi2, mu, sigma)
    chi2, mu, sigma = best
    for mu2 in np.linspace(mu - 0.01 * span, mu + 0.01 * span, 9):
        for s2 in np.linspace(max(sigma - 0.01 * span, 1e-5), sigma + 0.01 * span, 9):
            value = solve(mu2, s2)
            if value < chi2:
                chi2, mu, sigma = value, mu2, s2
    return float(sigma), float(chi2) / max(len(x) - 3, 1)


def decode_pairs(model, values: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 8)
    blocks = []
    for start in range(0, len(flat), batch):
        block = flat[start:start + batch]
        tensor = torch.as_tensor(block, dtype=torch.float32, device=device)
        with torch.no_grad():
            decoded = model.decode(tensor).detach().cpu().numpy()
        blocks.append(decoded.reshape(len(block), 2, 4))
    return np.concatenate(blocks, axis=0)


def set_multipliers(model, tail: float, core: float | None = None) -> dict:
    """Set the decoder's stage multipliers, returning the previous values."""
    previous = {}
    for role, module in (("decoder", model.decoder), ("encoder", model.encoder)):
        for index, step in enumerate(module.steps):
            previous[f"{role}{index}_tail"] = float(step.tail_noise_multiplier)
            previous[f"{role}{index}_core"] = float(step.core_noise_multiplier)
            step.tail_noise_multiplier = float(tail)
            if core is not None:
                step.core_noise_multiplier = float(core)
    return previous


def restore_multipliers(model, previous: dict) -> None:
    for role, module in (("decoder", model.decoder), ("encoder", model.encoder)):
        for index, step in enumerate(module.steps):
            step.tail_noise_multiplier = previous[f"{role}{index}_tail"]
            step.core_noise_multiplier = previous[f"{role}{index}_core"]


def injected_total(model, sample: np.ndarray, device) -> float:
    """Total per-muon injected sigma, both steps, core and tail, in quadrature."""
    flat = torch.as_tensor(
        np.ascontiguousarray(sample, dtype=np.float32).reshape(-1, 8),
        dtype=torch.float32, device=device,
    )
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for index, step in enumerate(model.decoder.steps):
        def make(idx, module):
            def hook(_m, inputs, _o):
                coordinates, condition = inputs[0], inputs[1]
                with torch.no_grad():
                    floor = module._sigma_floor(coordinates)
                    mode = str(getattr(module, "noise_amplitude_mode", ""))
                    if mode == "kernel_trainable":
                        _sig_off = noise_sigma_offset(module.head)
                        raw = module.head(module.backbone(condition))[:, _sig_off:_sig_off + 6]
                        core = floor * (1.0 + float(module.amplitude_epsilon)
                                        * torch.tanh(raw))
                    else:
                        core = floor
                    tail_ratio = float(getattr(module, "tail_sigma_ratio", 0.25) or 0.25)
                    core = core * float(module.core_noise_multiplier)
                    tail = core * tail_ratio * float(module.tail_noise_multiplier)
                    sigma = torch.sqrt(core ** 2 + tail ** 2)
                captured[idx] = sigma[:, 0].detach().cpu().numpy()
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    return float(np.sqrt(sum(np.mean(captured[i] ** 2) for i in sorted(captured))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=150000)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "tail_noise_widening")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(UPSILON, "r") as handle:
        data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
        component = handle["FDL/component_id"][: args.events]
    sample = data[component == 0]
    edges = np.arange(FIT_WINDOW[0], FIT_WINDOW[1] + 1e-9, BIN_MEV / 1000.0)
    print(f"Upsilon 1S: {len(sample)} pairs; CMS peak {CMS_PEAK_GEV*1000:.2f} MeV")
    print(f"tail multiplier ladder: {TAIL_LADDER}   (the schedule reaches 0.5 at most)\n")

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "cms_peak_gev": CMS_PEAK_GEV, "tail_ladder": list(TAIL_LADDER),
                    "schedule": {
                        "stage1_deterministic_warmup": {"core": 1.0, "tail": 0.25},
                        "stage2_stochastic_core": {"core": 1.0, "tail": 0.25},
                        "stage3_stochastic_tail": {"core": 1.0, "tail": 0.5},
                    }, "arms": {}}
    for name, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"  {name}: missing checkpoint")
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)
        print(f"== {name}")
        rows = []
        for tail in TAIL_LADDER:
            previous = set_multipliers(model, tail)
            injected = injected_total(model, sample, device)
            decoded = decode_pairs(model, sample, device)
            counts, _ = np.histogram(np.asarray(mass_of(decoded)).reshape(-1), bins=edges)
            peak, chi2 = gaussian_plus_line(counts, edges)
            restore_multipliers(model, previous)
            rows.append({"tail_multiplier": tail, "injected": injected,
                         "peak_gev": peak, "peak_over_cms": peak / CMS_PEAK_GEV,
                         "chi2_per_dof": chi2})
            print(f"   tail x{tail:4.2f} -> injected {injected:.6f} | peak "
                  f"{peak*1000:7.2f} MeV ({peak/CMS_PEAK_GEV:.3f} x CMS) | "
                  f"chi2/dof {chi2:.2f}")
        gain = rows[-1]["peak_over_cms"] / rows[0]["peak_over_cms"] if rows[0]["peak_over_cms"] else float("nan")
        # the widest the ACTUAL schedule can go: tail 0.25 -> 0.5
        scheduled = rows[1]["peak_over_cms"] / rows[0]["peak_over_cms"] if len(rows) > 1 else float("nan")
        report["arms"][name] = {"rows": rows,
                                "widening_full_tail_range": gain,
                                "widening_available_in_schedule": scheduled}
        print(f"   -> the schedule can widen it by x{scheduled:.4f} (tail 0.25 -> 0.5);")
        print(f"      an unused tail 1.0 would give x{gain:.4f}\n")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    gains = [row["widening_available_in_schedule"] for row in report["arms"].values()]
    if gains:
        report["schedule_widening_max"] = float(max(gains))
        print(f"largest widening the ACTUAL schedule can produce: "
              f"x{max(gains):.4f} ({max(gains)*100:.2f} %)")

    (output_dir / "tail_noise_widening.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
