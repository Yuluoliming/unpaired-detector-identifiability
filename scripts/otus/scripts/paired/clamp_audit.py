#!/usr/bin/env python
"""Clamp-binding audit: is the mean map's ``mean_residual_limits`` clamp binding?

Read-only. Reuses the paired-bench machinery (``scripts/paired/model_on_bench.py``)
and frozen checkpoints. For each region (J/psi, Z, Upsilon(1S)) on the P1a Delphes
pilot pairs (``pilot_delphes/paired/delphes_pilot_pairs.h5``) it measures

1. the per-muon ``log(pT_dec / pT_truth)`` residual distribution of the
   **zero-noise decode** (the deterministic mean map) against the checkpoint
   config's ``mean_residual_limits`` **per flow step** (each flow step clamps its
   own mean delta to ``tanh(raw) * limit`` per coordinate);
2. the fraction of events pinned within ~5% of the clamp edge, at three levels:
   the final residual against the two-step total clamp, the per-step mean delta
   against the per-step clamp, and the **pre-activation saturation**
   ``|tanh(mean_raw)| >= 0.95`` of each step - the last one is the mechanism
   probe: a saturated pre-activation means the map *wants* to move further than
   the parameterisation allows (binding), while edge residuals without
   saturation mean the edge is just where the distribution happens to be
   (symptomatic);
3. the same pin fractions conditional on truth pT / |eta| bins.

Verdict rule (stated here so the call is not made after the fact): the clamp is
**binding** for a region when a substantial fraction of muons saturates the
pre-activation in at least one flow step (>= 20% with |tanh| >= 0.95) or pins
the final residual at the two-step total clamp (>= 10% of muons), with the
two-muon sign structure reported (mass-conserving pT trading). Otherwise it is
**symptomatic**. All numbers are artifact-measured; nothing is trained and no
checkpoint or data file is modified.

Writes ``outputs/cms_Joint/clamp_audit/{clamp_audit.json, REPORT.md,
clamp_audit.png}`` (a NEW directory).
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

REPO_ROOT = Path(__file__).resolve().parents[2]
for directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from cylindrical_flow import cylindrical_to_p4, p4_to_cylindrical  # noqa: E402
from decode_prior import load_frozen_model  # noqa: E402
from paired_pilot_audit import EFFICIENCY_BINS, kinematics  # noqa: E402

SAMPLES = ("jpsi", "z", "upsilon1s")
LABELS = {"jpsi": r"$J/\psi$", "z": r"$Z$", "upsilon1s": r"$\Upsilon(1S)$"}
LOGPT_COORDS = (0, 3)
PT_GROUPS = [(2.0, 5.0), (5.0, 10.0), (10.0, 1e9)]
PIN_FRACTION = 0.95            # "within ~5% of the clamp edge"
SATURATION_LEVEL = 0.95        # pre-activation |tanh| treated as saturated
BINDING_SATURATED_MUONS = 0.20   # verdict thresholds (reporting criteria)
BINDING_FINAL_PINNED_MUONS = 0.10
MIN_CELL = 200


def _hash_file(path: Path) -> str:
    import hashlib

    digest = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def per_step_mean_activation(decoder, z: torch.Tensor) -> list[dict[str, np.ndarray]]:
    """Re-run the decoder's flow steps and record each step's mean channel.

    Returns one entry per flow step with per-muon arrays over the batch:
    ``mean_raw`` (pre-tanh logits, (N, 6)), ``saturation`` (tanh(mean_raw)),
    and ``delta_mean`` (saturation * per-step mean_residual_limits). The
    condition is recomputed from the running coordinates exactly like
    ``CylindricalResidualFlowMap.forward``, so the recorded deltas sum to the
    zero-noise decode residual. The caller must set the decoder noise
    multipliers to zero; the stochastic terms are then zero by construction and
    the recorded mean channel is the whole step delta.
    """
    steps_out: list[dict[str, np.ndarray]] = []
    current = z
    with torch.no_grad():
        for step in decoder.steps:
            condition = decoder.condition(current)
            response = step.head(step.backbone(condition))
            mean_raw = response[:, :6]
            saturation = torch.tanh(mean_raw)
            limits = step.mean_residual_limits
            delta_mean = saturation * limits
            steps_out.append(
                {
                    "mean_raw": mean_raw.detach().cpu().numpy().astype(np.float64),
                    "saturation": saturation.detach().cpu().numpy().astype(np.float64),
                    "delta_mean": delta_mean.detach().cpu().numpy().astype(np.float64),
                }
            )
            coordinates = p4_to_cylindrical(current)
            current = cylindrical_to_p4(step(coordinates, condition), decoder.muon_mass)
    return steps_out


def decode_audit_view(model, truth: np.ndarray):
    """Zero-noise decode plus per-step mean-channel recordings for one region.

    Returns ``(residual, steps)`` where ``residual`` is the per-muon
    log(pT_dec/pT_truth) of the final decode (N, 2) and ``steps`` is the
    ``per_step_mean_activation`` list.
    """
    flat = truth.reshape(len(truth), 8).astype(np.float32)
    device = next(model.parameters()).device
    batch = torch.as_tensor(np.ascontiguousarray(flat), dtype=torch.float32,
                            device=device)
    decoded = model.decode(batch).detach().cpu().numpy().reshape(len(truth), 2, 4)
    return logpt_residual(decoded, truth), per_step_mean_activation(model.decoder, batch)


def logpt_residual(values: np.ndarray, truth: np.ndarray) -> np.ndarray:
    """Per-muon log(pT/pT_truth) for (..., 2, 4) arrays, shape (..., 2)."""
    pt, _eta = kinematics(values)
    pt_truth, _eta_truth = kinematics(truth)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(pt / pt_truth)


def clamp_edges_per_step(steps: list) -> dict[str, np.ndarray | float]:
    """Per-step mean_residual_limits read from the model buffers."""
    edges = [
        step.mean_residual_limits.detach().cpu().numpy().astype(np.float64)
        for step in steps
    ]
    total = float(sum(edge[LOGPT_COORDS[0]] for edge in edges))
    return {"per_step": edges, "logpt_total": total}


def pinned_fraction(values: np.ndarray, edge: float) -> tuple[float, int, int]:
    """Fraction (and counts) of entries within ~5% of the clamp edge.

    ``edge`` is the magnitude of the clamp; an entry is pinned when
    ``|value| >= PIN_FRACTION * edge``. ``edge <= 0`` returns (0, 0, n).
    """
    values = np.asarray(values, dtype=np.float64).ravel()
    finite = values[np.isfinite(values)]
    if edge <= 0.0 or finite.size == 0:
        return 0.0, 0, int(finite.size)
    count = int(np.sum(np.abs(finite) >= PIN_FRACTION * edge))
    return count / finite.size, count, int(finite.size)


def saturation_pinned(saturation: np.ndarray) -> float:
    """Fraction of pre-activations pinned against tanh's own unit clamp.

    ``|tanh(raw)| >= PIN_FRACTION * 1.0`` with ``PIN_FRACTION == SATURATION_LEVEL``,
    i.e. the pre-activation is treated as saturated when it demands >= 95% of
    the coordinate's clamp range.
    """
    return pinned_fraction(saturation, 1.0)[0]


def cell_pin_fractions(
    abs_eta: np.ndarray, pt: np.ndarray, pinned: np.ndarray
) -> dict[str, dict]:
    """Pin fraction of per-muon flags conditional on truth (|eta|, pT) cells."""
    cells: dict[str, dict] = {}
    for eta_bin in EFFICIENCY_BINS:
        for pt_bin in PT_GROUPS:
            mask = (
                (abs_eta >= eta_bin[0])
                & (abs_eta < eta_bin[1])
                & (pt >= pt_bin[0])
                & (pt < pt_bin[1])
            ).ravel()
            if mask.sum() < MIN_CELL:
                continue
            name = f"eta{eta_bin[0]:g}-{eta_bin[1]:g}_pt{pt_bin[0]:g}-{pt_bin[1]:g}"
            cells[name] = {
                "n_muons": int(mask.sum()),
                "pinned_fraction": float(pinned.ravel()[mask].mean()),
            }
    return cells


def audit_region(model, truth: np.ndarray, config_limits: dict):
    """Run the three-level clamp audit on one region's accepted pairs.

    Returns ``(block, residual, saturation_steps)`` - the JSON block plus the
    raw arrays the figure needs (kept out of the JSON).
    """
    residual, steps = decode_audit_view(model, truth)

    pt_truth, eta_truth = kinematics(truth)
    abs_eta = np.abs(eta_truth)

    total_edge = float(config_limits["logpt_total"])
    final_pin = pinned_fraction(residual, total_edge)

    per_step: list[dict] = []
    any_saturated_muon = np.zeros(residual.shape, dtype=bool)
    sign_steps = []
    for step_index, entry in enumerate(steps):
        edge = float(config_limits["per_step"][step_index][LOGPT_COORDS[0]])
        delta = entry["delta_mean"][:, LOGPT_COORDS]       # (N, 2)
        saturation = entry["saturation"][:, LOGPT_COORDS]  # (N, 2)
        saturated = np.abs(saturation) >= SATURATION_LEVEL
        any_saturated_muon |= saturated
        sign_steps.append(np.sign(delta))
        per_step.append(
            {
                "step": step_index + 1,
                "logpt_limit": edge,
                "delta_pinned": pinned_fraction(delta, edge)[0],
                "saturation_fraction": float(saturated.ravel().mean()),
                "saturation_pinned": saturation_pinned(saturation),
            }
        )
    same_sign_stack = np.zeros(residual.shape[0], dtype=bool)
    if len(sign_steps) >= 2:
        stack = np.stack(sign_steps, axis=0)                  # (S, N, 2)
        per_muon_stacks = np.all(stack == stack[:1], axis=0)  # (N, 2) same sign across steps
        nonzero = np.all(stack != 0, axis=0)                  # (N, 2) both steps active
        same_sign_stack = per_muon_stacks.all(axis=1) & nonzero.all(axis=1)

    final_pin_mask = np.abs(residual) >= PIN_FRACTION * total_edge
    event_both_pinned = float(final_pin_mask.all(axis=1).mean())

    cells = cell_pin_fractions(abs_eta, pt_truth, final_pin_mask)

    mean_corr = None
    if residual[:, 0].std() > 0 and residual[:, 1].std() > 0:
        mean_corr = float(np.corrcoef(residual[:, 0], residual[:, 1])[0, 1])

    saturated_share = float(any_saturated_muon.ravel().mean())
    binding = bool(
        saturated_share >= BINDING_SATURATED_MUONS
        or final_pin[0] >= BINDING_FINAL_PINNED_MUONS
    )
    if binding:
        mechanism = (
            "both"
            if saturated_share >= BINDING_SATURATED_MUONS
            and final_pin[0] >= BINDING_FINAL_PINNED_MUONS
            else ("pre-activation_saturation_only"
                  if saturated_share >= BINDING_SATURATED_MUONS
                  else "final_residual_pinning_only")
        )
    else:
        mechanism = "neither"

    block = {
        "n_pairs": int(len(truth)),
        "n_muons": int(2 * len(truth)),
        "final_residual": {
            "mean": float(np.mean(residual)),
            "std": float(np.std(residual, ddof=1)),
            "mad": float(1.4826 * np.median(np.abs(residual - np.median(residual)))),
            "total_clamp": total_edge,
            "pinned_fraction": final_pin[0],
            "pinned_count": final_pin[1],
            "total_count": final_pin[2],
            "event_both_muons_pinned_fraction": event_both_pinned,
        },
        "per_step": per_step,
        "saturated_muon_fraction": saturated_share,
        "same_sign_two_step_stacking_fraction": float(same_sign_stack.mean()),
        "conditional_mean_correlation_two_muons": mean_corr,
        "cells": cells,
        "verdict": "binding" if binding else "symptomatic",
        "mechanism": mechanism,
    }
    saturation_steps = [s["saturation"][:, LOGPT_COORDS] for s in steps]
    return block, residual, saturation_steps


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint", type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
        / "best_RunHkneeStd_stage1_deterministic_warmup.pt",
        help="frozen checkpoint to audit (read-only)")
    parser.add_argument(
        "--checkpoint-secondary", type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_D3b" / "best_model.pt",
        help="second frozen checkpoint for the same audit (read-only)")
    parser.add_argument(
        "--package", type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5")
    parser.add_argument("--events", type=int, default=0,
                        help="cap the number of truth events per region (0 = all)")
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "clamp_audit")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )

    payload: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package": str(args.package.expanduser().resolve()),
        "pin_fraction_edge": PIN_FRACTION,
        "saturation_level": SATURATION_LEVEL,
        "verdict_thresholds": {
            "binding_saturated_muons": BINDING_SATURATED_MUONS,
            "binding_final_pinned_muons": BINDING_FINAL_PINNED_MUONS,
        },
        "checkpoints": {},
    }

    checkpoints = [args.checkpoint, args.checkpoint_secondary]
    figure_data: dict = {}

    with h5py.File(args.package.expanduser().resolve(), "r") as data:
        for checkpoint_path in checkpoints:
            checkpoint_path = checkpoint_path.expanduser().resolve()
            model, checkpoint, config = load_frozen_model(checkpoint_path, device)
            model.decoder.set_noise_multipliers(0.0, 0.0)
            limits = clamp_edges_per_step(model.decoder.steps)
            key = checkpoint_path.name
            print(f"== checkpoint {key} epoch {checkpoint.get('global_epoch')} "
                  f"flow_steps {len(model.decoder.steps)} log-pT clamp/step "
                  f"{limits['per_step'][0][LOGPT_COORDS[0]]:g} total "
                  f"{limits['logpt_total']:g}")
            block: dict = {
                "path": str(checkpoint_path),
                "sha256": _hash_file(checkpoint_path),
                "global_epoch": checkpoint.get("global_epoch"),
                "stage": checkpoint.get("stage", {}).get("name"),
                "noise_multipliers": {
                    k: float(v) for k, v in (checkpoint.get("noise_multipliers") or {}).items()
                },
                "mean_residual_limits": [
                    [float(v) for v in edge] for edge in limits["per_step"]
                ],
                "logpt_total_clamp": limits["logpt_total"],
                "regions": {},
            }
            for sample in SAMPLES:
                if sample not in data:
                    continue
                status = data[sample]["match_status"][:]
                keep = status == 0
                if args.events:
                    keep = keep & (np.arange(len(keep)) < args.events)
                truth = data[sample]["truth"][:][keep].astype(np.float64)
                print(f"   {sample}: {len(truth)} accepted pairs")
                region_block, residual, saturation = audit_region(model, truth, limits)
                block["regions"][sample] = region_block
                print(f"      verdict: {region_block['verdict']} "
                      f"(saturated muons {region_block['saturated_muon_fraction']:.3f}, "
                      f"final pinned {region_block['final_residual']['pinned_fraction']:.3f}, "
                      f"corr {region_block['conditional_mean_correlation_two_muons']})")
                figure_data.setdefault(sample, {})[key] = {
                    "residual": residual,
                    "saturation_steps": saturation,
                }
            payload["checkpoints"][key] = block
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "clamp_audit.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    write_report(args.output_dir / "REPORT.md", payload)
    if figure_data:
        plot_figure(figure_data, payload, args.output_dir / "clamp_audit.png")
    print(f"wrote {args.output_dir}")
    return 0


def write_report(path: Path, payload: dict) -> None:
    lines = [
        "# Clamp-binding audit: is the mean-map clamp binding or symptomatic?",
        "",
        f"*{payload['created_utc']}. Read-only: frozen checkpoints decoded at zero "
        "noise on the P1a Delphes pilot pairs; no training, no checkpoint or data "
        "modified. All numbers artifact-measured.*",
        "",
        "## 0. What is being tested",
        "",
        "The decoder is a two-step cylindrical residual flow. Each flow step emits a "
        "mean delta `tanh(raw) * mean_residual_limits` per coordinate, so each step's "
        "log-pT correction is hard-clamped to +/- `limit` per muon. The audit asks "
        "whether the observed hard edges in the per-muon residual (memory.md Session "
        "88/91) are the clamp *binding* (the map wants more range than the "
        "parameterisation allows) or *symptomatic* (the distribution just happens to "
        "pile up near the edge). The mechanism probe is the **pre-activation "
        f"saturation** `|tanh(mean_raw)| >= {payload['saturation_level']}` per step: "
        "a saturated pre-activation means the network is asking for more than the "
        "clamp can deliver.",
        "",
        "Verdict rule (pre-declared): binding when >= "
        f"{payload['verdict_thresholds']['binding_saturated_muons']:.0%} of muons "
        "saturate the pre-activation in at least one step or >= "
        f"{payload['verdict_thresholds']['binding_final_pinned_muons']:.0%} pin the "
        "final residual at the two-step total clamp; otherwise symptomatic.",
        "",
        "## 1. Summary",
        "",
        "| region | checkpoint | saturated muons | final pinned | per-step pinned (1/2) | corr(mu-, mu+) | verdict |",
        "|---|---|---|---|---|---|---|",
    ]
    for key, block in payload["checkpoints"].items():
        for sample, region in block["regions"].items():
            steps = [f"{s['delta_pinned']:.3f}" for s in region["per_step"]]
            lines.append(
                f"| {LABELS.get(sample, sample)} | {key} | "
                f"{region['saturated_muon_fraction']:.3f} | "
                f"{region['final_residual']['pinned_fraction']:.3f} | "
                f"{'/'.join(steps)} | "
                f"{region['conditional_mean_correlation_two_muons']} | "
                f"**{region['verdict']}** |"
            )
    lines += [
        "",
        "## 2. Per-region detail",
        "",
    ]
    for key, block in payload["checkpoints"].items():
        lines.append(f"### {key}")
        lines.append("")
        for sample, region in block["regions"].items():
            final = region["final_residual"]
            lines += [
                f"**{LABELS.get(sample, sample)}** - {region['n_pairs']} pairs / "
                f"{region['n_muons']} muons, two-step total clamp +/-{final['total_clamp']:g} "
                f"in log pT. Final residual mean {final['mean']:+.4f}, "
                f"std {final['std']:.4f}, MAD {final['mad']:.4f}; "
                f"{final['pinned_fraction']:.1%} of muons within "
                f"{payload['pin_fraction_edge']:.0%} of the clamp edge "
                f"({final['pinned_count']}/{final['total_count']}), "
                f"{final['event_both_muons_pinned_fraction']:.1%} of events with "
                f"both muons pinned. Same-sign two-step stacking "
                f"{region['same_sign_two_step_stacking_fraction']:.1%} of events; "
                f"conditional-mean correlation of the two muons "
                f"{region['conditional_mean_correlation_two_muons']}.",
                "",
                f"**Verdict: {region['verdict']}** (mechanism: {region['mechanism']}).",
                "",
            ]
    lines += [
        "## 3. Conditional pin fractions (truth |eta| x pT cells, final residual)",
        "",
        "| region | cell | muons | pinned fraction |",
        "|---|---|---|---|",
    ]
    for key, block in payload["checkpoints"].items():
        for sample, region in block["regions"].items():
            for name, cell in sorted(region["cells"].items()):
                lines.append(
                    f"| {LABELS.get(sample, sample)} | {name} | {cell['n_muons']} | "
                    f"{cell['pinned_fraction']:.3f} |"
                )
    lines += [
        "",
        "## 4. What the verdict means",
        "",
        "- **binding**: the residual edge is a parameterisation bound the network "
        "is actively pushing against. Fixing it requires a wider residual range or "
        "a different mean parameterisation, not more training (memory.md Session 88 "
        "actionable note).",
        "- **symptomatic**: the edge is where the fitted distribution happens to sit; "
        "the clamp is not the constraint. Fixing it requires a better objective / "
        "identification structure (I1/I3), not a wider clamp.",
        "",
        "Boundary: the reference is the Delphes card, not CMS; the Upsilon(1S) row "
        "is the honest out-of-domain number. The two checkpoints are the grid's "
        "`stage1best` (Run_H_kneeStd) and the D3b best (epoch 180).",
        "",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def plot_figure(figure_data: dict, payload: dict, path: Path) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    samples = [s for s in SAMPLES if s in figure_data]
    keys = list(payload["checkpoints"])
    fig, axes = plt.subplots(2, len(samples), figsize=(5.2 * len(samples), 8.4))
    if len(samples) == 1:
        axes = axes.reshape(2, 1)
    for column, sample in enumerate(samples):
        ax = axes[0, column]
        for key in keys:
            block = payload["checkpoints"][key]["regions"][sample]
            total = block["final_residual"]["total_clamp"]
            values = figure_data[sample][key]["residual"].ravel()
            ax.hist(values, bins=np.linspace(-0.85, 0.85, 171), density=True,
                    histtype="step", lw=1.5, label=f"{key}\n(n={len(values)})")
            ax.axvline(total, color="tab:red", ls="-.", lw=1.0)
            ax.axvline(-total, color="tab:red", ls="-.", lw=1.0)
            ax.axvline(0.35, color="tab:orange", ls="--", lw=0.9)
            ax.axvline(-0.35, color="tab:orange", ls="--", lw=0.9)
        ax.set_title(f"{LABELS[sample]}: zero-noise mean-map residual")
        ax.set_xlabel(r"$\log(p_T^{dec}/p_T^{truth})$ per muon")
        ax.set_ylabel("density")
        ax.legend(frameon=False, fontsize=7)
        ax.grid(alpha=0.2)
        ax = axes[1, column]
        for key in keys:
            for step_index, saturation in enumerate(
                figure_data[sample][key]["saturation_steps"]
            ):
                ax.hist(saturation.ravel(), bins=np.linspace(-1, 1, 101), density=True,
                        histtype="step", lw=1.2,
                        label=f"{key} step {step_index + 1}",
                        alpha=0.9)
        ax.axvline(SATURATION_LEVEL, color="tab:red", ls=":", lw=1.0)
        ax.axvline(-SATURATION_LEVEL, color="tab:red", ls=":", lw=1.0)
        ax.set_title(f"{LABELS[sample]}: pre-activation tanh(raw) per step")
        ax.set_xlabel(r"$\tanh(\mathrm{mean\_raw})$")
        ax.set_ylabel("density")
        ax.legend(frameon=False, fontsize=6.5)
        ax.grid(alpha=0.2)
    fig.suptitle("Clamp audit: dashed = single-step clamp, dash-dot = two-step total, "
                 "dotted = saturation level", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"figure: {path}")


if __name__ == "__main__":
    raise SystemExit(main())
