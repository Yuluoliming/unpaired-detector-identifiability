#!/usr/bin/env python
"""Is the injected-sigma-to-peak relation universal, or does each model have its own?

Why this probe. The mean-map control pair (`Run_H_kneeAmpMeanOn` versus
`Run_H_kneeAmpStd180`) isolated the mean map at 8.2 %, below the pre-declared 10 %
threshold, so the mean map is not the widening channel. But the same read left a
much larger anomaly standing:

    arm                          injected s_l   peak       K = peak / injected
    Run_H_kneeAmpStd180             0.010578    71.40 MeV      6.57
    Run_H_kneeAmpMeanOn             0.013207    50.04 MeV      3.79   (early ckpt)
    Run_H_kneeStd                   0.011535   103.80 MeV      9.00

`kneeStd` injects LESS than the mean-map arm and delivers a 35 % WIDER peak. That
cannot be explained by the mean map, which the pair already rules out, so the
relation between injected sigma and delivered width must depend on something else
about the model.

This probe measures it directly instead of arguing: sweep each checkpoint's own
amplitude over a ladder, record the injected per-muon sigma and the delivered peak
at every rung, and ask whether the models' curves coincide. If they do, K is a
property of the response and the earlier reading was a fluke of one point. If they
do not, each model maps the same injected sigma to a different width, and the
injected sigma is not the quantity the peak follows.

Run::

    python scripts_joint/amplitude_curve_compare.py --device cuda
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
LADDER = (0.6, 0.8, 1.0, 1.3, 1.7, 2.2)

ARMS = {
    "kneeStd (K=9.30)": "Run_H_kneeStd/best_model.pt",
    "kneeAmpMeanOn (mean map ON)": "Run_H_kneeAmpMeanOn/best_model.pt",
    "kneeAmpStd180 (stripped)": "Run_H_kneeAmpStd180/best_model.pt",
    "kneeAmp (hand-calibrated)": "Run_H_kneeAmp/best_model.pt",
}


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


def set_amplitude(model, multiplier: float) -> list:
    """Scale the noise amplitude, whichever way the model carries it."""
    previous = []
    for step in model.decoder.steps:
        if hasattr(step, "amplitude_epsilon"):
            previous.append(("eps", float(step.amplitude_epsilon)))
            step.amplitude_epsilon = float(step.amplitude_epsilon) * multiplier
        else:
            previous.append(("none", 0.0))
        spec = getattr(step, "sigma_floor_spec", None)
        if spec is not None:
            if "scale" in spec:
                previous.append(("scale", float(spec["scale"])))
                spec["scale"] = float(spec["scale"]) * multiplier
            else:
                offsets = list(spec.get("linear_offset", []))
                slopes = list(spec.get("linear_slope", []))
                previous.append(("tables", (offsets, slopes)))
                spec["linear_offset"] = [v * multiplier for v in offsets]
                spec["linear_slope"] = [v * multiplier for v in slopes]
        else:
            previous.append(("nospec", 0.0))
    return previous


def restore_amplitude(model, previous: list) -> None:
    index = 0
    for step in model.decoder.steps:
        kind, value = previous[index]
        index += 1
        if kind == "eps":
            step.amplitude_epsilon = value
        kind, value = previous[index]
        index += 1
        spec = getattr(step, "sigma_floor_spec", None)
        if spec is None:
            continue
        if kind == "scale":
            spec["scale"] = value
        elif kind == "tables":
            offsets, slopes = value
            spec["linear_offset"] = list(offsets)
            spec["linear_slope"] = list(slopes)


def injected_sigma(model, sample: np.ndarray, device) -> float:
    flat = torch.as_tensor(
        np.ascontiguousarray(sample, dtype=np.float32).reshape(-1, 8),
        dtype=torch.float32, device=device,
    )
    captured: dict[int, np.ndarray] = {}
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
                        sigma = floor * (1.0 + float(module.amplitude_epsilon)
                                         * torch.tanh(raw))
                    else:
                        sigma = floor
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
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "amplitude_curve")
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
    print(f"amplitude ladder: {LADDER}\n")

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "cms_peak_gev": CMS_PEAK_GEV, "ladder": list(LADDER), "arms": {}}
    figure, axes = plt.subplots(figsize=(8.4, 5.8))
    colours = {"kneeStd (K=9.30)": "#762a83",
               "kneeAmpMeanOn (mean map ON)": "#2166ac",
               "kneeAmpStd180 (stripped)": "#b2182b",
               "kneeAmp (hand-calibrated)": "#1b7837"}
    for name, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"  {name}: missing")
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)
        print(f"== {name}")
        rows = []
        for multiplier in LADDER:
            previous = set_amplitude(model, multiplier)
            injected = injected_sigma(model, sample, device)
            decoded = decode_pairs(model, sample, device)
            counts, _ = np.histogram(np.asarray(mass_of(decoded)).reshape(-1), bins=edges)
            peak, chi2 = gaussian_plus_line(counts, edges)
            restore_amplitude(model, previous)
            rows.append({"multiplier": multiplier, "injected": injected,
                         "peak_gev": peak, "peak_over_cms": peak / CMS_PEAK_GEV,
                         "K": peak / injected if injected else float("nan"),
                         "chi2_per_dof": chi2})
            print(f"   x{multiplier:4.2f} -> injected {injected:.6f} | peak "
                  f"{peak*1000:7.2f} MeV ({peak/CMS_PEAK_GEV:.3f} x CMS) | "
                  f"K {peak/injected:6.3f}")
        injected = np.array([r["injected"] for r in rows])
        peaks = np.array([r["peak_gev"] for r in rows])
        K = float(np.sum(injected * peaks) / np.sum(injected * injected))
        residual = peaks - K * injected
        report["arms"][name] = {"rows": rows, "K_fitted": K,
                                "K_rms_residual_mev": float(np.sqrt(np.mean(residual ** 2)) * 1000),
                                "injected_required_for_cms": CMS_PEAK_GEV / K}
        axes.plot(injected, peaks * 1000, "o-", color=colours.get(name, "grey"),
                  markersize=5, linewidth=1.5, label=f"{name}  K={K:.2f}")
        print(f"   -> fitted K = {K:.3f}, rms residual "
              f"{np.sqrt(np.mean(residual**2))*1000:.2f} MeV; needs injected "
              f"{CMS_PEAK_GEV/K:.6f} for the CMS peak\n")
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    axes.axhline(CMS_PEAK_GEV * 1000, color="black", linewidth=1.0, linestyle="--",
                 alpha=0.7, label=f"CMS peak {CMS_PEAK_GEV*1000:.2f} MeV")
    axes.set_xlabel("injected per-muon $\\sigma_{\\log p_T}$")
    axes.set_ylabel("delivered 1S peak $\\sigma$ [MeV]")
    axes.set_title("Each model maps the same injected sigma to a different width\n"
                   "if the curves do not coincide, the peak does not follow the injected sigma")
    axes.legend(fontsize=8)
    axes.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "amplitude_curves.png", dpi=150)
    plt.close(figure)

    ks = [row["K_fitted"] for row in report["arms"].values()]
    if len(ks) > 1:
        report["K_spread"] = float(max(ks) / min(ks))
        print(f"K spread across models: {report['K_spread']:.3f} "
              f"(1.0 = the relation is universal)")
    (output_dir / "amplitude_curves.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
