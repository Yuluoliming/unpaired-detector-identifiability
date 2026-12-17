#!/usr/bin/env python
"""Map the decoder's INJECTED per-muon resolution to the peak width it DELIVERS.

Why this replaces the analytic route. Section 1.58 ran the self-derived anchor and
got a 1S peak 39 % too wide while the anchor reported success. The candidate cause
was a functional mismatch, and the natural fix was to swap the constant `G` for one
measured on the paired bench. `peak_functional_factor.py` tried that and FAILED:
K came out 1.7559 (J/psi) against 6.1390 (Upsilon), a 3.5x spread, because the
Upsilon truth-level width cannot be fitted by the same estimator (chi2/dof 5.84 on
a near-delta truth distribution). A constant that moves 3.5x between two samples is
not a constant.

So measure the relation where it is unambiguous: sweep the DECODER's amplitude on
the real prior and record the peak width it delivers. That is the map the anchor
needs - it converts "the peak I must deliver" into "the per-muon resolution I must
inject" using the model itself, on the same prior the anchor is applied to.

Two arms are swept so the relation can be checked for consistency:
  * Run_H_kneeAmp (frozen kernel, the hand-calibrated 1.10) - a pure kernel sweep;
  * Run_H_kneeAmpTrain (bounded multiplicative amplitude) - the arm the anchor
    would steer.
If the two give the same slope, the map is a property of the response and not of
the parameterisation, which is what makes it usable as an anchor constant.

Run::

    python scripts_joint/injected_to_peak_map.py --device cuda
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

ARMS = {
    "kneeAmp (kernel 1.10)": "Run_H_kneeAmp/best_model.pt",
    "kneeAmpTrain (bounded)": "Run_H_kneeAmpTrain/best_model.pt",
}
PRIOR = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
CMS_PEAK = 0.084416      # our three-Gaussian fit, cms_upsilon_fit_results.csv
LADDER = (0.4, 0.6, 0.8, 1.0, 1.3, 1.7, 2.2, 3.0)
FIT_WINDOW = (9.15, 9.80)
BIN_MEV = 10.0


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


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
    dof = max(len(x) - 3, 1)
    return float(sigma), float(chi2) / dof


def scale_amplitude(model, multiplier: float) -> list[float]:
    """Set every step's amplitude scaling, returning the previous values."""
    previous = []
    for step in model.decoder.steps:
        if hasattr(step, "amplitude_epsilon"):
            previous.append(float(step.amplitude_epsilon))
            step.amplitude_epsilon = float(step.amplitude_epsilon) * multiplier
        else:
            previous.append(float("nan"))
    # the frozen-kernel arms carry the amplitude in the spec tables instead
    for step in model.decoder.steps:
        spec = getattr(step, "sigma_floor_spec", None)
        if spec and str(getattr(step, "noise_amplitude_mode", "")) != "kernel_trainable":
            previous.append(0.0)  # marker
    return previous


def set_kernel_scale(model, multiplier: float, base: list[list[float]]) -> None:
    for step in model.decoder.steps:
        spec = getattr(step, "sigma_floor_spec", None)
        if spec is None:
            continue
        if not hasattr(spec, "_base_offsets"):
            spec["_base_offsets"] = list(spec["linear_offset"])
            spec["_base_slopes"] = list(spec["linear_slope"])
        spec["linear_offset"] = [v * multiplier for v in spec["_base_offsets"]]
        spec["linear_slope"] = [v * multiplier for v in spec["_base_slopes"]]


def injected_total(model, flat: torch.Tensor) -> float:
    """Total per-muon injected sigma, both steps in quadrature."""
    captured: dict[int, torch.Tensor] = {}
    handles = []
    for index, step in enumerate(model.decoder.steps):
        def make(idx, module):
            def hook(_m, inputs, _o):
                coordinates, condition = inputs[0], inputs[1]
                with torch.no_grad():
                    floor = module._sigma_floor(coordinates)
                    if str(getattr(module, "noise_amplitude_mode", "")) == "kernel_trainable":
                        _sig_off = noise_sigma_offset(module.head)
                        raw = module.head(module.backbone(condition))[:, _sig_off:_sig_off + 6]
                        sigma = floor * (1.0 + float(module.amplitude_epsilon)
                                         * torch.tanh(raw))
                    else:
                        sigma = floor
                captured[idx] = sigma.detach().cpu()
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    return float(np.sqrt(sum(float((captured[i][:, 0] ** 2).mean())
                            for i in sorted(captured))))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=200000)
    parser.add_argument("--draws", type=int, default=4)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "injected_to_peak")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    with h5py.File(PRIOR, "r") as handle:
        data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
        component = handle["FDL/component_id"][: args.events]
    sample = data[component == 0]
    flat = torch.as_tensor(np.ascontiguousarray(sample.reshape(len(sample), 8)),
                           dtype=torch.float32, device=device)
    edges = np.arange(FIT_WINDOW[0], FIT_WINDOW[1] + 1e-9, BIN_MEV / 1000.0)
    print(f"sample: Upsilon 1S, {len(sample)} pairs; CMS peak reference "
          f"{CMS_PEAK*1000:.2f} MeV; {args.draws} draws per ladder point")

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "cms_peak_gev": CMS_PEAK, "n_pairs": int(len(sample)),
                    "ladder": list(LADDER), "arms": {}}
    for name, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)
        rows = []
        print(f"\n== {name}")
        for multiplier in LADDER:
            set_kernel_scale(model, multiplier, [])
            scale_amplitude(model, multiplier)
            injected = injected_total(model, flat)
            with torch.no_grad():
                decoded = torch.stack(
                    [model.decode(flat) for _ in range(args.draws)], dim=0
                ).reshape(args.draws, len(sample), 2, 4)
                merged = mass_of(decoded.cpu().numpy()).reshape(-1)
            counts, _ = np.histogram(merged, bins=edges)
            sigma, chi2 = gaussian_plus_line(counts, edges)
            rows.append({"multiplier": multiplier, "injected": injected,
                         "peak_sigma_gev": sigma, "chi2_per_dof": chi2,
                         "peak_over_cms": sigma / CMS_PEAK,
                         "K_peak_over_injected": sigma / injected if injected > 0 else float("nan")})
            print(f"   amp x{multiplier:4.2f} -> injected {injected:.5f} | peak "
                  f"{sigma*1000:7.2f} MeV ({sigma/CMS_PEAK:.3f} x CMS) | "
                  f"K {rows[-1]['K_peak_over_injected']:.3f} | chi2/dof {chi2:.2f}")
        injected = np.array([r["injected"] for r in rows])
        peaks = np.array([r["peak_sigma_gev"] for r in rows])
        # the map the anchor needs: peak ~ K * injected, through the origin
        K = float(np.sum(injected * peaks) / np.sum(injected * injected))
        residual = peaks - K * injected
        # the injected value that would deliver the CMS peak
        required = CMS_PEAK / K
        report["arms"][name] = {
            "rows": rows,
            "K_peak_over_injected": K,
            "K_rms_residual_gev": float(np.sqrt(np.mean(residual ** 2))),
            "injected_required_for_cms_peak": required,
        }
        print(f"   -> K = {K:.4f} (rms residual {np.sqrt(np.mean(residual**2))*1000:.2f} MeV); "
              f"to deliver the CMS peak the arm must inject {required:.6f}")

    ks = [row["K_peak_over_injected"] for row in report["arms"].values()]
    if len(ks) > 1:
        report["K_consistency"] = float(max(ks) / min(ks))
        print(f"\nK consistency across arms: {report['K_consistency']:.3f} "
              f"(1.0 would mean the map is parameterisation-independent)")
    print(f"\ncross-check against the hand calibration: the correct arm injects "
          f"0.016141 at J/psi and delivers {0.084416:.6f} at Upsilon; "
          f"G = 0.705 implied a J/psi target of 0.010898")

    (output_dir / "injected_to_peak.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
