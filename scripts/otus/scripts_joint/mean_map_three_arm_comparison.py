#!/usr/bin/env python
"""Three-arm comparison: free MLP mean map vs no mean map vs structured mean map.

Everything the 2026-10-13 mean-map line needs in one place, on frozen
checkpoints, at zero decoder noise unless a row says otherwise:

1. **the paired conditional bench** (P1a Delphes pilot, disjoint train/test
   split): per-muon conditional bias, width ratio, within-event noise, coverage,
   and the mean-map error, scored against the pre-declared tolerances;
2. **the decoded J/psi mass width** and the other regions', against the Delphes
   reference, i.e. whether the mean map was carrying the mass width;
3. **the Upsilon decode test**: the three Y states decoded from the CMS
   continuum-reweighted Upsilon prior, their mass medians and widths against the
   project's own CMS fit, the per-event conditional response, and the fraction
   thrown out of the window. Upsilon was never a training input in any arm, so
   this is the honest transfer readout;
4. **the per-event shape of the map**: the conditional-mean distribution that
   separates a clamped bimodal map from a rigid one.

Read-only. Writes a JSON, a markdown report and figures. No checkpoint or data
file is modified.

Run::

    python scripts_joint/mean_map_three_arm_comparison.py --device cuda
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
from paired_pilot_audit import card_r, kinematics  # noqa: E402

DEFAULT_PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
DEFAULT_UPSILON = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
ARMS = {
    "free MLP (kneeStd)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
    "no map (MEANOFF)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdMEANOFF"
    / "best_model.pt",
    "structured (STRUCT2)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdSTRUCT2"
    / "best_model.pt",
    "learned-3 (LEARNED3)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStdLEARNED3"
    / "best_model.pt",
}
SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
WINDOWS = {"jpsi": (2.9, 3.3), "z": (80.0, 100.0), "upsilon1s": (9.2, 9.7)}
BIAS_TOLERANCE = 0.10
WIDTH_BAND = (0.90, 1.10)
# the project's own CMS fit, memory.md section 1.6 (reported-not-recomputed here)
CMS_FIT_MEV = {1: 9460.30, 2: 10023.26, 3: 10355.20}
CMS_FIT_WIDTH_MEV = 84.42  # our own fit, Upsilon(1S); NOT a CMS constant


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def pair_pt(stack: np.ndarray) -> np.ndarray:
    return np.hypot(stack[..., 0, 0] + stack[..., 1, 0], stack[..., 0, 1] + stack[..., 1, 1])


def robust_half_width(values: np.ndarray) -> float:
    q16, q84 = np.percentile(values, [16, 84])
    return float((q84 - q16) / 2.0)


def log_ratio(pair, truth):
    return np.log(np.hypot(pair[..., 0], pair[..., 1]) / np.hypot(truth[..., 0], truth[..., 1]))


def decode(model, values: np.ndarray, device, batch: int = 4096, draws: int = 1,
           seed: int = 0) -> np.ndarray:
    """(draws, N, 2, 4)

    ``values`` may be a flat (N, 8) block or an (N, 2, 4) view; the number of
    events is derived from the total size so both callers agree.
    """
    flat = np.ascontiguousarray(values, dtype=np.float32).reshape(-1, 8)
    n_events = len(flat)
    out = np.empty((draws, n_events, 2, 4), dtype=np.float64)
    with torch.no_grad():
        for draw in range(draws):
            torch.manual_seed(seed + draw)
            for start in range(0, n_events, batch):
                block = flat[start:start + batch]
                tensor = torch.as_tensor(np.ascontiguousarray(block), dtype=torch.float32,
                                         device=device)
                out[draw, start:start + len(block)] = (
                    model.decode(tensor).detach().cpu().numpy().reshape(len(block), 2, 4)
                )
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--upsilon", type=Path, default=DEFAULT_UPSILON)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--upsilon-events", type=int, default=20000)
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "mean_map_three_arm")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": str(device),
        "draws": int(args.draws),
        "tolerances": {"bias_over_sigma_ref": BIAS_TOLERANCE, "width_band": list(WIDTH_BAND)},
        "arms": {},
        "cms_reference": {"upsilon_fit_mev": CMS_FIT_MEV,
                          "upsilon1s_width_mev": CMS_FIT_WIDTH_MEV,
                          "provenance": "our own fit, memory.md section 1.6"},
    }

    models = {}
    for name, path in ARMS.items():
        if not path.exists():
            print(f"missing arm: {name} -> {path}")
            continue
        model, checkpoint, _config = load_frozen_model(path, device)
        models[name] = model
        report["arms"].setdefault(name, {})["checkpoint"] = {
            "path": str(path), "global_epoch": checkpoint.get("global_epoch"),
        }
        print(f"loaded {name}: {path.name} epoch {checkpoint.get('global_epoch')}")

    figures: dict = {"bench": {}, "map_shape": {}, "upsilon": {}}

    # ---------------------------------------------------------------- the bench
    with h5py.File(args.pairs.expanduser().resolve(), "r") as data:
        for sample in SAMPLES:
            if sample not in data:
                continue
            group = data[sample]
            keep = np.flatnonzero(group["match_status"][:] == 0)
            truth = group["truth"][:][keep].astype(np.float64)
            reco = group["reco"][:][keep].astype(np.float64)
            reference_log = log_ratio(reco, truth)
            sigma_ref = float(np.std(reference_log, ddof=1))
            block = {"n_pairs": int(len(truth)), "sigma_ref_per_muon": sigma_ref, "arms": {}}
            print(f"== bench {sample}: {len(truth)} pairs, sigma_ref {sigma_ref:.5f}")
            for name, model in models.items():
                # deterministic response = the summary every other number uses
                model.set_noise_multipliers(0.0, 0.0)
                draws = decode(model, truth, device, draws=args.draws, seed=args.seed)
                model_log = log_ratio(draws, truth[None, ...])
                per_event_mean = model_log.mean(axis=0)
                reference = reference_log[None, :, :]
                residual = (model_log - reference).mean(axis=0)
                rms = lambda value: float(np.sqrt(np.mean(value ** 2)))  # noqa: E731
                # restore the recorded multipliers for any later native-noise use
                model.set_noise_multipliers(1.0, 0.25)
                native = decode(model, truth, device, draws=args.draws, seed=args.seed + 101)
                native_log = log_ratio(native, truth[None, ...])
                block["arms"][name] = {
                    "bias_over_sigma_ref": float(np.mean(per_event_mean - reference) / sigma_ref),
                    "width_ratio": float(np.std(native_log, ddof=1) / sigma_ref),
                    "width_ratio_deterministic": float(np.std(model_log, ddof=1) / sigma_ref),
                    "mean_map_error_over_sigma_ref": rms(residual) / sigma_ref,
                    "conditional_mean_rms_sigma_ref": rms(per_event_mean) / sigma_ref,
                    "within_event_noise": float(np.mean(model_log.std(axis=0, ddof=1))),
                    "reference_sigma_per_muon": sigma_ref,
                    "declared_s": float(np.mean(
                        np.sqrt(np.log1p(card_r(kinematics(truth)[0], np.abs(kinematics(truth)[1])) ** 2))
                    )),
                    "native_width_ratio": float(np.std(native_log, ddof=1) / sigma_ref),
                    "two_muon_mean_corr": float(np.corrcoef(per_event_mean[:, 0],
                                                            per_event_mean[:, 1])[0, 1]),
                    "coverage_68": float(np.mean(
                        (reference[0] >= np.percentile(model_log, 16, axis=0))
                        & (reference[0] <= np.percentile(model_log, 84, axis=0))
                    )),
                    "pair_mass_total_ratio": float(
                        np.std(np.log(mass_of(draws) / mass_of(truth)[None, :]), ddof=1)
                        / np.std(np.log(mass_of(reco) / mass_of(truth)), ddof=1)
                    ),
                    "decoded_mass_robust_gev": robust_half_width(mass_of(draws).ravel()),
                    "reference_mass_robust_gev": robust_half_width(mass_of(reco)),
                    "decoded_mass_std_gev": float(np.std(mass_of(draws))),
                    "reference_mass_std_gev": float(np.std(mass_of(reco))),
                }
                entry = block["arms"][name]
                entry["bias_pass"] = abs(entry["bias_over_sigma_ref"]) <= BIAS_TOLERANCE
                entry["width_pass"] = WIDTH_BAND[0] <= entry["width_ratio"] <= WIDTH_BAND[1]
                numbers = model_log.ravel()
                figures["bench"].setdefault(sample, {})[name] = numbers
                print(f"   {name:22s} bias/sig {entry['bias_over_sigma_ref']:+.4f} "
                      f"{'PASS' if entry['bias_pass'] else 'FAIL'} | width {entry['width_ratio']:.4f} "
                      f"{'PASS' if entry['width_pass'] else 'FAIL'} | map err "
                      f"{entry['mean_map_error_over_sigma_ref']:8.4f} | mass robust "
                      f"{entry['decoded_mass_robust_gev']:.4f} (ref "
                      f"{entry['reference_mass_robust_gev']:.4f})")
                figures["map_shape"].setdefault(sample, {})[name] = per_event_mean.ravel()
            report["arms"][name].setdefault("bench", {})[sample] = block
            report.setdefault("bench", {})[sample] = block

    # ------------------------------------------------------- the Upsilon decode
    up_path = args.upsilon.expanduser().resolve()
    if up_path.exists():
        with h5py.File(up_path, "r") as up:
            raw = up["FDL/zData"][: args.upsilon_events].astype(np.float64)
        # Explicit (N, 2, 4): the prior stores a flat (N, 8) block and every
        # downstream function wants the (..., 2, 4) view.
        data = np.ascontiguousarray(raw).reshape(-1, 2, 4)
        print(f"== Upsilon decode: {data.shape[0]} events from {up_path.name}")
        truth_mass = mass_of(data)
        up_block: dict = {"n_events": int(len(data)), "prior": str(up_path),
                          "truth_mass_median_gev": float(np.median(truth_mass)),
                          "arms": {}, "reference": {}}
        # State selection is by TRUTH MASS, not by FDL/component_id: measured on
        # this file, component 0 has truth median 8.73 GeV and component 1 has
        # 28.98 GeV, so the component labels are not the 1S/2S/3S markers. The
        # windows below are +/- 1.5 sigma around our own CMS fit.
        state_windows = {
            "1S": (9.25, 9.68), "2S": (9.88, 10.17), "3S": (10.20, 10.52),
        }
        for state, (low, high) in state_windows.items():
            mask = (truth_mass >= low) & (truth_mass <= high)
            if mask.sum() < 50:
                continue
            up_block.setdefault("reference", {})[state] = {
                "n": int(mask.sum()),
                "truth_median_gev": float(np.median(truth_mass[mask])),
                "truth_robust_gev": robust_half_width(truth_mass[mask]),
                "window": [low, high],
            }
        for name, model in models.items():
            model.set_noise_multipliers(1.0, 0.25)  # native multipliers
            draws = decode(model, data, device, draws=args.draws, seed=args.seed)
            mass = mass_of(draws)                      # (draws, N) in GeV
            states: dict = {}
            for state, (low, high) in state_windows.items():
                mask = (truth_mass >= low) & (truth_mass <= high)
                if mask.sum() < 50:
                    continue
                values = mass[:, mask]
                fit = CMS_FIT_MEV[int(state[0])] / 1000.0   # GeV
                states[state] = {
                    "n_events": int(mask.sum()),
                    "decoded_median_gev": float(np.median(values)),
                    "median_minus_cms_fit_mev": float((np.median(values) - fit) * 1000.0),
                    "decoded_std_gev": float(np.std(values)),
                    "decoded_robust_gev": robust_half_width(values.ravel()),
                    "reference_robust_gev": robust_half_width(mass_of(data[mask])),
                    "window_retention": float(np.mean((values >= low) & (values <= high))),
                }
            # (draws, N, 2): per-muon log(pT_reco/pT_truth) on the prior sample
            pt_decoded = np.hypot(draws[..., 0], draws[..., 1])
            pt_truth = np.hypot(data[:, :, 0], data[:, :, 1])
            point = np.log(pt_decoded / pt_truth[None, :, :])
            ones = point.mean(axis=-1)
            up_block["arms"][name] = {
                "states": states,
                "conditional_mean_rms_logpt": float(np.sqrt(np.mean(ones.mean(axis=0) ** 2))),
                "within_event_noise": float(np.mean(ones.std(axis=0, ddof=1))),
                "pair_pt_mean": float(np.mean(np.log(pair_pt(draws) / pair_pt(data)[None, ...]))),
                "pair_pt_sigma": float(np.std(np.log(pair_pt(draws) / pair_pt(data)[None, ...]), ddof=1)),
            }
            figures["upsilon"][name] = mass.ravel()
            print(f"   {name:22s} " + " | ".join(
                f"{key} med-CMSfit {value['median_minus_cms_fit_mev']:+.1f} MeV "
                f"std {value['decoded_std_gev']*1000:.1f} ret {value['window_retention']:.3f}"
                for key, value in states.items()
            ))
            report["arms"][name]["upsilon"] = up_block["arms"][name]
        report["upsilon"] = up_block
    else:
        print(f"Upsilon prior not found: {up_path}")

    (output_dir / "three_arm_comparison.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    try:
        make_figures(figures, report, output_dir)
    except Exception as error:  # pragma: no cover
        print(f"[warn] figure generation failed: {error}")
    write_report(output_dir / "REPORT.md", report)
    print(f"\nwrote {output_dir}")
    return 0


def make_figures(figures: dict, report: dict, output_dir: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    arms = [name for name in ARMS if name in report["arms"]]
    colors = {"free MLP (kneeStd)": "tab:red", "no map (MEANOFF)": "tab:green",
              "structured (STRUCT2)": "tab:blue", "learned-3 (LEARNED3)": "tab:purple"}

    # ---- figure: bias and width against tolerances
    figure, axes = plt.subplots(1, 3, figsize=(16.5, 4.8))
    samples = [s for s in SAMPLES if s in figures["bench"]]
    width = 0.26
    positions = np.arange(len(samples))
    for index, name in enumerate(arms):
        bias, wratio = [], []
        for sample in samples:
            entry = report["bench"][sample]["arms"][name]
            bias.append(abs(entry["bias_over_sigma_ref"]))
            wratio.append(entry["width_ratio"])
        axes[0].bar(positions + (index - 1) * width, bias, width, label=name,
                    color=colors.get(name), alpha=0.9)
        axes[1].bar(positions + (index - 1) * width, wratio, width, label=name,
                    color=colors.get(name), alpha=0.9)
    axes[0].axhline(BIAS_TOLERANCE, color="black", ls="--", lw=1.2,
                    label=r"$0.10\,\sigma_{\rm ref}$ tolerance")
    axes[0].set_yscale("log")
    axes[0].set_ylabel(r"|conditional bias| $/\ \sigma_{\rm ref}$")
    axes[0].set_title("conditional bias (paired Delphes bench)")
    axes[1].axhspan(WIDTH_BAND[0], WIDTH_BAND[1], color="tab:green", alpha=0.15,
                    label="target band")
    axes[1].axhline(1.0, color="grey", ls=":", lw=1)
    axes[1].set_ylabel(r"conditional width ratio")
    axes[1].set_title("conditional width (paired Delphes bench)")
    for axis in axes[:2]:
        axis.set_xticks(positions)
        axis.set_xticklabels([LABELS.get(s, s) for s in samples])
        axis.grid(alpha=0.25, axis="y")
        axis.legend(frameon=False, fontsize=8)
    # decoded mass width vs reference
    for index, name in enumerate(arms):
        values = [report["bench"][s]["arms"][name]["decoded_mass_robust_gev"]
                  for s in samples]
        axes[2].bar(positions + (index - 1) * width, values, width, label=name,
                    color=colors.get(name), alpha=0.9)
    reference = [report["bench"][s]["arms"][arms[0]]["reference_mass_robust_gev"] for s in samples]
    axes[2].plot(positions, reference, "k_", markersize=26, label="Delphes reference")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("decoded mass robust half-width [GeV]")
    axes[2].set_title("mass width: is the mean map carrying it?")
    axes[2].set_xticks(positions)
    axes[2].set_xticklabels([LABELS.get(s, s) for s in samples])
    axes[2].grid(alpha=0.25, axis="y")
    axes[2].legend(frameon=False, fontsize=8)
    figure.tight_layout()
    figure.savefig(output_dir / "fig1_bench_axes.png", dpi=150)
    plt.close(figure)

    # ---- figure: the shape of the map per arm
    figure, axes = plt.subplots(1, len(samples), figsize=(5.0 * len(samples), 4.4), squeeze=False)
    for axis, sample in zip(axes[0], samples):
        for name in arms:
            values = figures["map_shape"][sample][name]
            limit = 60 if name != "no map (MEANOFF)" else 60
            axis.hist(np.clip(values, -limit, limit), bins=np.linspace(-limit, limit, 121),
                      histtype="step", lw=1.5, label=name, color=colors.get(name))
        axis.set_yscale("log")
        axis.set_xlabel(r"per-event conditional mean $\log p_T$ ratio")
        axis.set_ylabel("muons")
        axis.set_title(LABELS.get(sample, sample), fontsize=10)
        axis.grid(alpha=0.25)
        axis.legend(frameon=False, fontsize=7)
    figure.suptitle("the shape of the map: clamped bimodal vs rigid vs absent", fontsize=11)
    figure.tight_layout(rect=(0, 0, 1, 0.94))
    figure.savefig(output_dir / "fig2_map_shape.png", dpi=150)
    plt.close(figure)

    # ---- figure: Upsilon decode
    if figures.get("upsilon"):
        figure, axes = plt.subplots(1, 2, figsize=(13.0, 4.8))
        bins = np.linspace(9.0, 10.7, 160)
        for name, values in figures["upsilon"].items():
            axes[0].hist(values, bins=bins, histtype="step", lw=1.4, density=True,
                         label=name, color=colors.get(name))
        for fit, label in CMS_FIT_MEV.items():
            axes[0].axvline(fit / 1000.0, color="black", ls=":", lw=1)
        axes[0].set_yscale("log")
        axes[0].set_ylim(1e-3, 1e2)
        axes[0].set_xlabel("decoded dimuon mass [GeV]")
        axes[0].set_ylabel("density")
        axes[0].set_title(r"$\Upsilon$ decode from the CMS-shape prior"
                          "\n(dotted: our CMS fit for 1S/2S/3S)")
        axes[0].legend(frameon=False, fontsize=8)
        axes[0].grid(alpha=0.25)
        labels = [r"$\Upsilon(1S)$", r"$\Upsilon(2S)$", r"$\Upsilon(3S)$"]
        positions = np.arange(3)
        for index, name in enumerate(arms):
            values = []
            for key in ("1S", "2S", "3S"):
                block = report.get("upsilon", {}).get("arms", {}).get(name, {}).get("states", {})
                values.append(block.get(key, {}).get("median_minus_cms_fit_mev", np.nan))
            axes[1].bar(positions + (index - 1) * width, values, width, label=name,
                        color=colors.get(name), alpha=0.9)
        axes[1].axhline(0, color="black", lw=0.8)
        axes[1].set_xticks(positions)
        axes[1].set_xticklabels(labels)
        axes[1].set_ylabel("decoded median - our CMS fit [MeV]")
        axes[1].set_title(r"$\Upsilon$ peak positions (never trained on)")
        axes[1].grid(alpha=0.25, axis="y")
        axes[1].legend(frameon=False, fontsize=8)
        figure.tight_layout()
        figure.savefig(output_dir / "fig3_upsilon_decode.png", dpi=150)
        plt.close(figure)
    print("figures: fig1_bench_axes.png, fig2_map_shape.png, fig3_upsilon_decode.png")


def write_report(path: Path, report: dict) -> None:
    lines = [
        "# Three arms: free MLP mean map, no mean map, structured mean map",
        "",
        f"*{report['created_utc']} - read-only, frozen checkpoints, device `{report['device']}`, "
        f"{report['draws']} decodes per event.*",
        "",
        "Tolerances (pre-declared for this bench): conditional bias "
        f"|bias| <= {BIAS_TOLERANCE} sigma_ref, conditional width ratio in "
        f"[{WIDTH_BAND[0]}, {WIDTH_BAND[1]}].",
        "",
    ]
    arms = [name for name in ARMS if name in report["arms"]]
    lines += ["## 1. Paired conditional bench", "",
              "| region | arm | bias/sigma_ref | pass | width ratio | pass | map error | "
              "2-muon corr | 68% coverage |",
              "|---|---|---|---|---|---|---|---|---|"]
    for sample in SAMPLES:
        if sample not in report.get("bench", {}):
            continue
        for name in arms:
            entry = report["bench"][sample]["arms"][name]
            lines.append(
                f"| {LABELS.get(sample, sample)} | {name} | {entry['bias_over_sigma_ref']:+.5f} | "
                f"{'PASS' if entry['bias_pass'] else 'FAIL'} | {entry['width_ratio']:.4f} | "
                f"{'PASS' if entry['width_pass'] else 'FAIL'} | "
                f"{entry['mean_map_error_over_sigma_ref']:.4f} | {entry['two_muon_mean_corr']:+.4f} | "
                f"{entry['coverage_68']:.4f} |"
            )
    lines += ["", "## 2. Decoded mass width against the Delphes reference", "",
              "| region | arm | decoded robust [GeV] | reference robust [GeV] | decoded std [GeV] |",
              "|---|---|---|---|---|"]
    for sample in SAMPLES:
        if sample not in report.get("bench", {}):
            continue
        for name in arms:
            entry = report["bench"][sample]["arms"][name]
            lines.append(
                f"| {LABELS.get(sample, sample)} | {name} | {entry['decoded_mass_robust_gev']:.4f} | "
                f"{entry['reference_mass_robust_gev']:.4f} | {entry['decoded_mass_std_gev']:.4f} |"
            )
    if report.get("upsilon"):
        lines += ["", "## 3. Upsilon decode (never a training input)", "",
                  "| arm | state | n | decoded median - our CMS fit [MeV] | decoded std [MeV] | "
                  "decoded robust [MeV] | window retention |",
                  "|---|---|---|---|---|---|---|"]
        for name in arms:
            block = report["upsilon"]["arms"].get(name, {}).get("states", {})
            for key in ("1S", "2S", "3S"):
                if key not in block:
                    continue
                entry = block[key]
                lines.append(
                    f"| {name} | {key} | {entry['n_events']} | "
                    f"{entry['median_minus_cms_fit_mev']:+.1f} | "
                    f"{entry['decoded_std_gev']*1000:.1f} | "
                    f"{entry['decoded_robust_gev']*1000:.1f} | {entry['window_retention']:.4f} |"
                )
        lines += ["", "| arm | conditional mean RMS | within-event noise | pair-pT mean | pair-pT sigma |",
                  "|---|---|---|---|---|"]
        for name in arms:
            entry = report["upsilon"]["arms"].get(name, {})
            lines.append(
                f"| {name} | {entry.get('conditional_mean_rms_logpt', float('nan')):.5f} | "
                f"{entry.get('within_event_noise', float('nan')):.5f} | "
                f"{entry.get('pair_pt_mean', float('nan')):+.5f} | "
                f"{entry.get('pair_pt_sigma', float('nan')):.5f} |"
            )
    lines += ["", "## Files", "",
              "* `three_arm_comparison.json` - every number",
              "* `fig1_bench_axes.png` - bias, width and decoded mass width per arm",
              "* `fig2_map_shape.png` - the per-event shape of each map",
              "* `fig3_upsilon_decode.png` - the Upsilon decode test", ""]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    raise SystemExit(main())
