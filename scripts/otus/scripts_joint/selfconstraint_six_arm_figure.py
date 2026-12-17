#!/usr/bin/env python
"""The six-arm comparison: what the self-constraint experiments established.

Every number is recomputed from the checkpoints, priors and histories rather than
copied from a session record, so the figure is reproducible from committed
artifacts.

The five panels, and the question each answers:

1. **Injected sigma against delivered peak, one point per arm.** The load-bearing
   relation of the whole exercise: sections 1.59-1.62 found the injected per-muon
   resolution and the delivered 1S peak correspond one-to-one across every arm
   tried, whatever the mechanism. The correlation is printed on the panel.
2. **The 1S peak of each arm**, fitted with the same Gaussian-plus-line form the
   CMS reference uses, so the widths are directly comparable.
3. **The two parameteric arms that reach the same amplitude by unrelated means**
   - an adversarial critic on the (z, x) pair and a cycle constraint on the
     encoder - which share no mechanism, gradient path or functional. Their
     agreeing to three digits in delivered width is what shows the amplitude the
     marginals prefer is a fixed point.
4. **The discriminator's accuracy trajectory** with the pre-declared gate band.
   The one instrument in the programme that demonstrably measured what it claimed.
5. **The width-anchor trajectory** at both weights, showing the anchor losing to
   the marginal objective at weight 1 and winning at weight 20 while the delivered
   peak still missed.

Run::

    python scripts_joint/selfconstraint_six_arm_figure.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import sys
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
CMS_PEAK_GEV = 0.084416          # our three-Gaussian fit, cms_upsilon_fit_results.csv
# The anchor's derived per-muon target at the Upsilon prior (width_anchor.py).
TARGET_SIGMA_L = 0.012796
# Matched to upsilon_component_response_test.py, the programme's authoritative
# peak measurement, so the numbers in this figure are the same numbers that
# script reports rather than a second convention.
FIT_WINDOW = (9.00, 9.90)
BIN_MEV = 20.0

# Order: reference first, then the mechanisms from weakest to strongest pull.
ARMS: list[tuple[str, str, str, str]] = [
    ("hand-calibrated kernel\n+10% (reference)", "Run_H_kneeAmp", "#1b7837", "-"),
    ("anchor w=1\n(mean functional)", "Run_H_kneeAmpAnchor", "#b2182b", "--"),
    ("free MLP\n(no constraint)", "Run_H_kneeAmpTrain", "#7f7f7f", ":"),
    ("anchor w=20\n(RMS functional)", "Run_H_kneeAmpAnchorRMS", "#ef8a62", "-."),
    ("conditional\ndiscriminator", "Run_H_kneeAmpGAN", "#2166ac", "-"),
    ("encoder cycle\n(non-competing)", "Run_H_kneeAmpCycle", "#762a83", "--"),
]


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    squared = total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


def gaussian_plus_line(counts: np.ndarray, edges: np.ndarray) -> tuple[float, float]:
    """Gaussian-plus-linear fit, the same estimator the CMS reference uses."""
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


def injected_sigma(model, flat: torch.Tensor) -> tuple[float, np.ndarray]:
    """Total per-muon injected sigma, both flow steps in quadrature."""
    captured: dict[int, np.ndarray] = {}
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
                captured[idx] = sigma[:, 0].detach().cpu().numpy()
            return hook
        handles.append(step.register_forward_hook(make(index, step)))
    with torch.no_grad():
        model.decode(flat)
    for handle in handles:
        handle.remove()
    per_step = [captured[i] for i in sorted(captured)]
    total = float(np.sqrt(sum(np.mean(v ** 2) for v in per_step)))
    return total, np.concatenate(per_step)


def decode_pairs(model, values: np.ndarray, device, batch: int = 4096) -> np.ndarray:
    """Decode (n, 2, 4) truth four-vectors into (n, 2, 4) reconstructed ones.

    Same contract as `upsilon_component_response_test.decode`: the flow map takes
    a flat (N, 8) tensor and is shape-preserving, so the pair axis is restored by
    reshaping AFTER the call - and `mass_of` must never see a flattened array,
    because its muon axis is -2.
    """
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 8)
    blocks = []
    for start in range(0, len(flat), batch):
        block = flat[start:start + batch]
        tensor = torch.as_tensor(block, dtype=torch.float32, device=device)
        with torch.no_grad():
            decoded = model.decode(tensor).detach().cpu().numpy()
        blocks.append(decoded.reshape(len(block), 2, 4))
    return np.concatenate(blocks, axis=0)


def measure_arm(name: str, run: str, device, sample: np.ndarray,
                edges: np.ndarray) -> dict | None:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / "best_model.pt"
    if not path.exists():
        print(f"  {run}: missing checkpoint")
        return None
    model, _checkpoint, _config = load_frozen_model(path, device)
    flat = torch.as_tensor(
        np.ascontiguousarray(sample, dtype=np.float32).reshape(-1, 8),
        dtype=torch.float32, device=device,
    )
    sigma, per_event = injected_sigma(model, flat)
    decoded = decode_pairs(model, sample, device)
    merged = np.asarray(mass_of(decoded)).reshape(-1)
    counts, _ = np.histogram(merged, bins=edges)
    peak, chi2 = gaussian_plus_line(counts, edges)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return {
        "label": name, "run": run, "injected": sigma,
        "injected_over_target": sigma / TARGET_SIGMA_L,
        "peak_gev": peak, "peak_over_cms": peak / CMS_PEAK_GEV,
        "chi2_per_dof": chi2, "hist": counts,
        "spread_p16_p84": float(np.percentile(per_event, 84) - np.percentile(per_event, 16)),
    }


def _history(run: str) -> list:
    path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / run / "history.json"
    if not path.exists():
        return []
    return json.loads(path.read_text(encoding="utf-8"))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=150000)
    parser.add_argument("--draws", type=int, default=1)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint"
                        / "selfconstraint_six_arm")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    with h5py.File(UPSILON, "r") as handle:
        data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
        component = handle["FDL/component_id"][: args.events]
    sample = data[component == 0]
    edges = np.arange(FIT_WINDOW[0], FIT_WINDOW[1] + 1e-9, BIN_MEV / 1000.0)
    print(f"Upsilon 1S: {len(sample)} pairs; CMS peak reference {CMS_PEAK_GEV*1000:.2f} MeV; "
          f"anchor target sigma_l {TARGET_SIGMA_L}")

    results: list[dict] = []
    for name, run, colour, style in ARMS:
        print(f"\n== {name.splitlines()[0]} ({run})")
        row = measure_arm(name, run, device, sample, edges)
        if row is None:
            continue
        row["colour"] = colour
        row["style"] = style
        results.append(row)
        print(f"   injected {row['injected']:.6f} ({row['injected_over_target']:.4f} x target)"
              f" | peak {row['peak_gev']*1000:7.2f} MeV "
              f"({row['peak_over_cms']:.3f} x CMS) | chi2/dof {row['chi2_per_dof']:.2f}")

    injected = np.array([r["injected_over_target"] for r in results])
    peaks = np.array([r["peak_over_cms"] for r in results])
    correlation = float(np.corrcoef(injected, peaks)[0, 1]) if len(results) > 2 else float("nan")

    # ---------------------------------------------------------------- panel 1
    figure, axes = plt.subplots(figsize=(7.2, 5.6))
    for row in results:
        axes.scatter(row["injected_over_target"], row["peak_over_cms"], s=90,
                     color=row["colour"], zorder=3, edgecolor="black", linewidth=0.6)
    # the identity guide: a response that injects exactly the target delivers the
    # peak the calibration was solved for
    axes.axhline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    axes.axvline(1.0, color="black", linewidth=0.8, linestyle="--", alpha=0.6)
    order = np.argsort(injected)
    axes.plot(injected[order], peaks[order], color="grey", linewidth=1.0,
              alpha=0.5, zorder=1)
    # Per-arm offsets, hand-placed: four arms land within 0.02 of each other in x
    # and their default label positions overlap.
    LABEL_OFFSETS = {
        "Run_H_kneeAmp": (10, 4),
        "Run_H_kneeAmpAnchor": (-12, 12),
        "Run_H_kneeAmpTrain": (-4, 12),
        "Run_H_kneeAmpAnchorRMS": (12, 2),
        "Run_H_kneeAmpGAN": (-16, -22),
        "Run_H_kneeAmpCycle": (14, -32),
    }
    for row in results:
        offset = LABEL_OFFSETS.get(row["run"], (8, -4))
        axes.annotate(row["label"], (row["injected_over_target"], row["peak_over_cms"]),
                      textcoords="offset points", xytext=offset, fontsize=7,
                      ha="right" if offset[0] < 0 else "left")
    # Mark the cluster of constrained arms, so the eye does not read them as
    # separate outcomes.
    axes.add_patch(plt.Circle((0.745, 0.760), 0.115, fill=False, color="black",
                              linewidth=0.8, linestyle=":", alpha=0.55, zorder=0))
    axes.annotate("three constrained arms,\none fixed point", xy=(0.80, 0.742),
                  xytext=(1.22, 0.71), ha="center", fontsize=7, style="italic",
                  arrowprops=dict(arrowstyle="-", color="black", linewidth=0.6,
                                  alpha=0.5))
    axes.set_xlabel("injected per-muon resolution / derived target")
    axes.set_ylabel("delivered 1S peak $\\sigma$ / CMS")
    axes.set_title(f"One relation across every mechanism\n"
                   f"correlation = {correlation:.4f} over {len(results)} arms")
    axes.set_xlim(0.6, 1.55)
    axes.set_ylim(0.6, 1.55)
    axes.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(output_dir / "fig1_injected_vs_peak.png", dpi=150)
    plt.close(figure)

    # ---------------------------------------------------------------- panel 2
    figure, axes = plt.subplots(figsize=(9.5, 5.6))
    centres = 0.5 * (edges[:-1] + edges[1:])
    for row in results:
        axes.step(centres, row["hist"], where="mid", color=row["colour"],
                  linestyle=row["style"], linewidth=1.4,
                  label=f"{row['label'].replace(chr(10), ' ')}  "
                        f"({row['peak_over_cms']:.3f} x CMS)")
    axes.axvline(9.4603, color="black", linewidth=0.8, alpha=0.5)
    axes.set_yscale("log")
    axes.set_xlabel("decoded pair mass [GeV]")
    axes.set_ylabel("pairs / 20 MeV")
    axes.set_title("The 1S peak, every arm fitted with the CMS estimator")
    axes.legend(fontsize=7, loc="upper right")
    axes.grid(alpha=0.2)
    figure.tight_layout()
    figure.savefig(output_dir / "fig2_peak_all_arms.png", dpi=150)
    plt.close(figure)

    # ---------------------------------------------------------------- panel 3
    pair = [r for r in results if r["run"] in ("Run_H_kneeAmpGAN", "Run_H_kneeAmpCycle")]
    if len(pair) == 2:
        figure, axes = plt.subplots(figsize=(7.2, 5.0))
        for row in pair:
            axes.step(centres, row["hist"], where="mid", color=row["colour"],
                      linestyle=row["style"], linewidth=1.6, label=row["label"].replace(chr(10), " "))
        axes.axvline(9.4603, color="black", linewidth=0.8, alpha=0.5)
        axes.set_yscale("log")
        axes.set_xlabel("decoded pair mass [GeV]")
        axes.set_ylabel("pairs / 20 MeV")
        axes.set_title(
            "The same fixed point from unrelated mechanisms\n"
            f"injected {pair[0]['injected']:.5f} vs {pair[1]['injected']:.5f} "
            f"({abs(pair[0]['injected']-pair[1]['injected'])/pair[0]['injected']*100:.2f} % apart); "
            f"peaks {pair[0]['peak_gev']*1000:.2f} vs {pair[1]['peak_gev']*1000:.2f} MeV"
        )
        axes.legend(fontsize=8)
        axes.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(output_dir / "fig3_fixed_point.png", dpi=150)
        plt.close(figure)

    # ---------------------------------------------------------------- panel 4
    gan = _history("Run_H_kneeAmpGAN")
    if gan:
        epochs, jpsi, zee = [], [], []
        for row in gan:
            train = row.get("train") or {}
            if "jpsi_discriminator_accuracy" not in train:
                continue
            epochs.append(row.get("global_epoch"))
            jpsi.append(train["jpsi_discriminator_accuracy"])
            zee.append(train.get("z_discriminator_accuracy", float("nan")))
        figure, axes = plt.subplots(figsize=(7.6, 5.0))
        axes.axhspan(0.5, 0.95, color="green", alpha=0.08,
                     label="pre-declared usable gate (0.5, 0.95)")
        axes.plot(epochs, jpsi, "o-", color="#2166ac", markersize=4, label="J/$\\psi$ region")
        axes.plot(epochs, zee, "s-", color="#b2182b", markersize=4, label="Z region")
        axes.axhline(1.0, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
        axes.axhline(0.5, color="black", linewidth=0.8, linestyle=":", alpha=0.6)
        axes.set_xlabel("epoch")
        axes.set_ylabel("discriminator accuracy")
        axes.set_ylim(0.45, 1.05)
        axes.set_title("The one instrument that measured what it claimed\n"
                       "outside the band means a shortcut or no learning")
        axes.legend(fontsize=8, loc="lower right")
        axes.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(output_dir / "fig4_discriminator_gate.png", dpi=150)
        plt.close(figure)

    # ---------------------------------------------------------------- panel 5
    weak, strong = _history("Run_H_kneeAmpAnchor"), _history("Run_H_kneeAmpAnchorStrong")
    if weak and strong:
        figure, axes = plt.subplots(figsize=(7.6, 5.0))
        for history, colour, name in ((weak, "#b2182b", "w = 1 (loses)"),
                                      (strong, "#1b7837", "w = 20 (wins)")):
            epochs = [r.get("global_epoch") for r in history
                      if "jpsi_width_anchor_ratio" in (r.get("train") or {})]
            jpsi = [r["train"]["jpsi_width_anchor_ratio"] for r in history
                    if "jpsi_width_anchor_ratio" in (r.get("train") or {})]
            zee = [r["train"].get("z_width_anchor_ratio", float("nan")) for r in history
                   if "jpsi_width_anchor_ratio" in (r.get("train") or {})]
            axes.plot(epochs, jpsi, "o-", color=colour, markersize=3.5,
                      label=f"J/$\\psi$  anchor {name}")
            axes.plot(epochs, zee, "s--", color=colour, markersize=3.5, alpha=0.65,
                      label=f"Z  anchor {name}")
        axes.axhline(1.0, color="black", linewidth=1.0, linestyle="--",
                     label="the derived target")
        axes.set_xlabel("epoch")
        axes.set_ylabel("injected / derived target")
        axes.set_ylim(0.70, 1.45)
        axes.set_title("The anchor binds only when it can out-pull the marginals\n"
                       "and binding still did not deliver the right peak")
        axes.legend(fontsize=7.5, loc="center right")
        axes.grid(alpha=0.2)
        figure.tight_layout()
        figure.savefig(output_dir / "fig5_anchor_two_weights.png", dpi=150)
        plt.close(figure)

    summary = {
        "cms_peak_gev": CMS_PEAK_GEV,
        "target_sigma_l": TARGET_SIGMA_L,
        "correlation_injected_vs_peak": correlation,
        "arms": [{k: v for k, v in row.items() if k != "hist"} for row in results],
    }
    (output_dir / "six_arm_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True, default=float) + "\n",
        encoding="utf-8"
    )
    print(f"\ncorrelation(injected/target, peak/CMS) = {correlation:.4f} over {len(results)} arms")
    print(f"wrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
