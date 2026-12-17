#!/usr/bin/env python
"""Mean-map attribution probe: what is the decoder's mean map doing?

The question
------------
The joint decoder is a two-step cylindrical residual flow.  Each step emits

    delta = tanh(mean_raw) * mean_residual_limits       (deterministic mean map)
          + core_noise_multiplier * core_sigma * eps     (stochastic channel)
          + tail_noise_multiplier * tail_sigma * heavy   (stochastic channel)

and it is trained with ``beta*x_reco_loss + lamb*z_prior_loss + tau*x_sim_loss``
where ``train_joint_epoch`` (``joint_trainer.py:311-324``) draws the x batch and
the z batch **independently**, so ``x_sim_loss`` (``loss.py:1345``) is a
distributional distance between ``x_true`` and ``decoder(z)`` for unrelated
events and constrains only the *marginal* of the decoder output.  A source audit
of every assembled term found no term that prices a wrong per-event conditional
mean once the pooled statistics are fixed.

That raises a question the earlier diagnostics did not separate:

    is the mean map **idle gauge** (the objective does not care, so it drifts),
    or is the objective **using** it (it is the cheapest way to match the
    marginal, so its per-event error is the price of the marginal fit)?

The probe answers it by switching the mean map off and re-measuring the trained
objective on the real data:

* ``none``    - the trained decoder;
* ``zero``    - the mean map replaced by zero at every flow step, the physics
  kernel noise untouched;
* ``reflect`` - the mean map reflected about its own batch mean (a second
  mean-map-only perturbation, reported for completeness; it is *not*
  marginal-preserving here because the decoded spread is carried by the mean map,
  not by the noise).

Metrics: the three trained terms per region with their realisation spread, and
the per-event mean-map error against the P1a paired Delphes bench
(``pilot_delphes/paired/delphes_pilot_pairs.h5``), whose reference conditional
mean is measured at -0.0003 +/- 0.0181 per muon at J/psi, i.e. consistent with
zero, so the model's conditional-mean RMS *is* its mean-map error.

Read-only: no training, no checkpoint or data modified.

Run::

    python scripts_joint/mean_map_flatness_probe.py --device cuda
"""

from __future__ import annotations

import argparse
import json
import math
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

from cms_data import load_config  # noqa: E402
from cms_training import make_stage_loss_config  # noqa: E402
from decode_prior import load_frozen_model  # noqa: E402
from joint_data import load_joint_regions, resolve_joint_config  # noqa: E402
from run_joint import build_loss_factories  # noqa: E402

DEFAULT_CHECKPOINT = (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeStd"
    / "best_RunHkneeStd_stage1_deterministic_warmup.pt"
)
DEFAULT_CONFIG = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\configs\otus\configs_joint") / "cms_Joint_runH_kneeStd.yaml"
DEFAULT_PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
SAMPLES = ("jpsi", "z", "upsilon1s")
TERM_KEYS = ("x_reco_loss", "z_prior_loss", "x_sim_loss")


# --------------------------------------------------------------------------- #
# The perturbation
# --------------------------------------------------------------------------- #
class MeanMapPerturbation:
    """Replace each flow step's mean pre-activation, leaving the noise untouched.

    Modes:

    * ``none``      - the trained decoder;
    * ``reflect``   - ``mean -> -(mean - mean_batch)``, the reflection of the
      mean map about its own batch mean.  Exact for the *noise* channel (its
      realisation is shared, and ``randn_like``/the Gamma sampler are symmetric)
      but **not** marginal-preserving in general, because the decoded spread is
      carried by the mean map, not by the noise (measured: the noise channel is
      0.0127 per muon against a mean-map spread of 0.379 at J/psi);
    * ``zero``      - ``mean -> 0``.  This is the clean attribution arm: it asks
      how much of the data-matching work is done by the mean map.  If the
      ``x_sim_loss`` barely moves when the mean map is switched off, the map is
      idle gauge; if it rises by ~O(1), the map is being *used* to match the
      data and its per-event error is the price the marginal objective pays.
    """

    def __init__(self, model):
        self.model = model
        self.mode = "none"
        self.shrink = 0.0
        self.batch_mean: list[torch.Tensor | None] = [None] * len(model.decoder.steps)
        self._captured: list[torch.Tensor | None] = [None] * len(model.decoder.steps)
        self._handles = []
        for index, step in enumerate(model.decoder.steps):

            def hook(_module, _inputs, output, idx=index):
                value = output
                self._captured[idx] = value.detach()
                if self.mode == "none":
                    return value
                # Only the first six outputs are the mean pre-activation.  The
                # remaining twelve are core/tail log-sigma and must be left
                # untouched for this to be a mean-map-only perturbation.
                mean = value[:, :6]
                self.batch_mean[idx] = mean.mean(dim=0).detach()
                if self.mode == "zero":
                    mean_new = torch.zeros_like(mean)
                elif self.mode == "reflect":
                    mean_new = -(mean - mean.mean(dim=0, keepdim=True))
                elif self.mode == "shrink":
                    # mean -> (1 - shrink) * mean, keeping the batch mean.
                    mean_new = mean * (1.0 - self.shrink)
                else:
                    raise ValueError(f"unknown perturbation mode {self.mode!r}")
                return torch.cat([mean_new, value[:, 6:]], dim=1)

            self._handles.append(step.head.register_forward_hook(hook))

    def set_mode(self, mode: str) -> None:
        if mode not in {"none", "zero", "reflect", "shrink"}:
            raise ValueError(f"unknown perturbation mode {mode!r}")
        self.mode = mode

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles = []


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #
def log_ratio(pair: np.ndarray, truth: np.ndarray) -> np.ndarray:
    pt_pair = np.hypot(pair[..., 0], pair[..., 1])
    pt_truth = np.hypot(truth[..., 0], truth[..., 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.log(pt_pair / pt_truth)


def decode_mean(model, truth: np.ndarray, *, draws: int, device, seed: int,
                batch_size: int = 4096) -> np.ndarray:
    """(draws, N, 2) per-muon log(pT_reco/pT_truth), batched."""
    flat = truth.reshape(len(truth), 8).astype(np.float32)
    out = np.empty((draws, len(truth), 2), dtype=np.float64)
    with torch.no_grad():
        for draw in range(draws):
            torch.manual_seed(seed + draw)
            for start in range(0, len(flat), batch_size):
                block_np = flat[start:start + batch_size]
                block = torch.as_tensor(np.ascontiguousarray(block_np), dtype=torch.float32, device=device)
                decoded = model.decode(block).detach().cpu().numpy().reshape(len(block_np), 2, 4)
                out[draw, start:start + len(block_np)] = log_ratio(decoded, truth[start:start + len(block_np)])
    return out


def evaluate_terms(model, factories, arrays, region_order, coefficients, *, batch: int,
                   seed: int, device, reps: int) -> dict:
    results: dict[str, dict] = {}
    for region in region_order:
        factory = factories[region]
        data = arrays[region]
        rng = np.random.default_rng(seed + (abs(hash(region)) % 997))
        x_index = rng.choice(len(data["x_train"]), size=batch, replace=False)
        z_index = rng.choice(len(data["z_train"]), size=batch, replace=False)
        x = torch.as_tensor(np.ascontiguousarray(data["x_train"][x_index]), dtype=torch.float32, device=device)
        z = torch.as_tensor(np.ascontiguousarray(data["z_train"][z_index]), dtype=torch.float32, device=device)
        rows = []
        for rep in range(reps):
            torch.manual_seed(seed + 1000 * rep)
            with torch.no_grad():
                z_encoded = model.encode(x)
                x_reco = model.decode(z_encoded)
                x_from_z = model.decode(z)
                factory.reset_components()
                x_loss = float(factory.x_reco_loss(x, x_reco))
                z_loss = float(factory.z_prior_loss(z, z_encoded))
                direct = float(factory.x_sim_loss(x, x_from_z))
                components = {
                    f"x_{key}": float(value)
                    for key, value in factory.latest_components.items()
                    if key.startswith("x_") and not key.endswith(("_weighted", "_raw"))
                }
                rows.append({
                    "x_reco_loss": x_loss,
                    "z_prior_loss": z_loss,
                    "x_sim_loss": direct,
                    "components": components,
                })
        summary: dict = {}
        for key in TERM_KEYS:
            values = np.array([row[key] for row in rows], dtype=np.float64)
            summary[key] = {
                "mean": float(values.mean()),
                "sem": float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0,
                "std": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                "values": [float(v) for v in values],
            }
        component_names = sorted(rows[0]["components"])
        summary["components"] = {}
        for name in component_names:
            values = np.array([row["components"][name] for row in rows], dtype=np.float64)
            summary["components"][name] = {
                "mean": float(values.mean()),
                "sem": float(values.std(ddof=1) / math.sqrt(len(values))) if len(values) > 1 else 0.0,
            }
        summary["weighted_total"] = float(
            coefficients["beta"] * summary["x_reco_loss"]["mean"]
            + coefficients["lamb"] * summary["z_prior_loss"]["mean"]
            + coefficients["tau"] * summary["x_sim_loss"]["mean"]
        )
        summary["weighted_total_sem"] = float(
            math.sqrt(
                (coefficients["beta"] * summary["x_reco_loss"]["sem"]) ** 2
                + (coefficients["lamb"] * summary["z_prior_loss"]["sem"]) ** 2
                + (coefficients["tau"] * summary["x_sim_loss"]["sem"]) ** 2
            )
        )
        summary["n_events"] = int(batch)
        results[region] = summary
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--pairs", type=Path, default=DEFAULT_PAIRS)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch", type=int, default=4096)
    parser.add_argument("--reps", type=int, default=8)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--bench-events", type=int, default=3000)
    parser.add_argument("--shrink", type=float, nargs="*", default=[0.25, 0.5, 0.75, 0.9],
                        help="mean-map shrinkage fractions for the sweep")
    parser.add_argument("--seed", type=int, default=20261013)
    parser.add_argument("--num-samples", type=int, default=0)
    parser.add_argument("--output", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "mean_map_flatness"
                        / "mean_map_flatness.json")
    args = parser.parse_args()

    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    checkpoint_path = args.checkpoint.expanduser().resolve()
    model, checkpoint, config = load_frozen_model(checkpoint_path, device)
    stage = config["stages"][0]
    resolved = make_stage_loss_config(stage, 1, int(stage.get("epochs", 1)))
    coefficients = {
        "stage": stage.get("name"),
        "beta": resolved["beta"],
        "lamb": resolved["lamb"],
        "tau": resolved["tau"],
    }
    print(f"checkpoint {checkpoint_path.name} epoch {checkpoint.get('global_epoch')} on {device}")
    print(f"stage {coefficients['stage']}: beta/lamb/tau = "
          f"{coefficients['beta']}/{coefficients['lamb']}/{coefficients['tau']}")

    joint_config = resolve_joint_config(load_config(args.config.expanduser().resolve()))
    region_arrays, *_ = load_joint_regions(
        joint_config, num_samples=(args.num_samples or None), use_cache=True
    )
    region_order = list(joint_config["region_order"])
    factories = build_loss_factories(joint_config, region_arrays)
    num_slices = int(joint_config["stages"][0].get("num_slices", 256))
    for factory in factories.values():
        factory.set_num_slices(num_slices)
    print(f"regions {region_order}, num_slices {num_slices}")

    with h5py.File(args.pairs.expanduser().resolve(), "r") as data:
        truth_by_sample = {}
        reference_by_sample = {}
        for sample in SAMPLES:
            if sample not in data:
                continue
            keep = np.flatnonzero(data[sample]["match_status"][:] == 0)[: args.bench_events]
            truth_by_sample[sample] = data[sample]["truth"][:][keep].astype(np.float64)
            reference_by_sample[sample] = data[sample]["reco"][:][keep].astype(np.float64)

    perturbation = MeanMapPerturbation(model)
    configurations = [("trained", "none", 0.0), ("mean_off", "zero", 1.0)]
    for shrink in args.shrink:
        configurations.append((f"shrink_{shrink:g}", "shrink", float(shrink)))
    configurations.append(("reflect", "reflect", 0.0))

    report: dict = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "checkpoint": str(checkpoint_path),
        "checkpoint_epoch": checkpoint.get("global_epoch"),
        "config": str(args.config.expanduser().resolve()),
        "coefficients": coefficients,
        "num_slices": num_slices,
        "batch": int(args.batch),
        "reps": int(args.reps),
        "draws": int(args.draws),
        "bench_events": int(args.bench_events),
        "configurations": {},
        "finite_sample_floor": {},
    }

    # Reference floor: x_sim_loss between two independent draws of the SAME
    # target, at the same cardinalities.  Only the learnable excess over this
    # floor is available to the objective.
    for region in region_order:
        factory = factories[region]
        rng = np.random.default_rng(args.seed + 77 + (abs(hash(region)) % 991))
        values = []
        for rep in range(args.reps):
            torch.manual_seed(args.seed + 5000 + rep)
            first_index = rng.choice(len(region_arrays[region]["x_train"]), size=args.batch, replace=True)
            second_index = rng.choice(len(region_arrays[region]["x_train"]), size=args.batch, replace=True)
            first = torch.as_tensor(
                np.ascontiguousarray(region_arrays[region]["x_train"][first_index]),
                dtype=torch.float32, device=device,
            )
            second = torch.as_tensor(
                np.ascontiguousarray(region_arrays[region]["x_train"][second_index]),
                dtype=torch.float32, device=device,
            )
            with torch.no_grad():
                values.append(float(factory.x_sim_loss(first, second)))
        array = np.array(values, dtype=np.float64)
        report["finite_sample_floor"][region] = {
            "mean": float(array.mean()),
            "sem": float(array.std(ddof=1) / math.sqrt(len(array))) if len(array) > 1 else 0.0,
            "values": [float(v) for v in array],
        }

    for label, mode, shrink in configurations:
        perturbation.shrink = shrink
        perturbation.set_mode(mode)
        terms = evaluate_terms(
            model, factories, region_arrays, region_order, coefficients,
            batch=args.batch, seed=args.seed, device=device, reps=args.reps,
        )
        draws = {
            sample: decode_mean(model, truth, draws=args.draws, device=device, seed=args.seed)
            for sample, truth in truth_by_sample.items()
        }
        block: dict = {"mode": mode, "shrink": shrink, "terms": terms, "bench": {}}
        for sample, truth in truth_by_sample.items():
            reference = log_ratio(reference_by_sample[sample], truth)[None, :, :]
            mean_map = draws[sample].mean(axis=0)
            residual = (draws[sample] - reference).mean(axis=0)
            rms = lambda value: float(np.sqrt(np.mean(value ** 2)))  # noqa: E731
            sigma_ref = float(np.std(reference, ddof=1))
            block["bench"][sample] = {
                "n_events": int(len(truth)),
                "reference_sigma_per_muon": sigma_ref,
                "reference_mean_per_muon": float(np.mean(reference)),
                "conditional_mean_rms": rms(mean_map),
                "mean_map_error_rms": rms(residual),
                "mean_map_error_over_reference_sigma": rms(residual) / sigma_ref,
                "two_muon_conditional_mean_corr": float(np.corrcoef(mean_map[:, 0], mean_map[:, 1])[0, 1]),
                "decoded_total_sigma_per_muon": float(np.std(draws[sample], ddof=1)),
            }
        report["configurations"][label] = block
    perturbation.set_mode("none")
    perturbation.shrink = 0.0
    perturbation.close()

    base_terms = report["configurations"]["trained"]["terms"]
    for label, block in report["configurations"].items():
        block["delta_vs_trained"] = {}
        for region in region_order:
            entry: dict = {}
            for key in TERM_KEYS:
                delta = block["terms"][region][key]["mean"] - base_terms[region][key]["mean"]
                sem = math.sqrt(
                    block["terms"][region][key]["sem"] ** 2 + base_terms[region][key]["sem"] ** 2
                )
                entry[key] = {
                    "delta": delta,
                    "combined_sem": sem,
                    "sigma": (abs(delta) / sem) if sem > 0 else None,
                }
            total_delta = (
                block["terms"][region]["weighted_total"] - base_terms[region]["weighted_total"]
            )
            total_sem = math.sqrt(
                block["terms"][region]["weighted_total_sem"] ** 2
                + base_terms[region]["weighted_total_sem"] ** 2
            )
            entry["weighted_total"] = {
                "delta": total_delta, "combined_sem": total_sem,
                "sigma": (abs(total_delta) / total_sem) if total_sem > 0 else None,
            }
            entry["x_sim_excess_over_floor_trained"] = (
                base_terms[region]["x_sim_loss"]["mean"]
                - report["finite_sample_floor"][region]["mean"]
            )
            entry["x_sim_excess_over_floor_here"] = (
                block["terms"][region]["x_sim_loss"]["mean"]
                - report["finite_sample_floor"][region]["mean"]
            )
            block["delta_vs_trained"][region] = entry

    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    print("\n=== mean map on the paired bench: error / reference sigma per muon ===")
    header = "  {:11s} " + " ".join(f"{label:>11s}" for label, _m, _s in configurations)
    print(header.format("sample"))
    for sample in truth_by_sample:
        row = " ".join(
            f"{report['configurations'][label]['bench'][sample]['mean_map_error_over_reference_sigma']:11.2f}"
            for label, _m, _s in configurations
        )
        print(f"  {sample:11s} {row}")

    print("\n=== objective on the real training data ===")
    for region in region_order:
        floor = report["finite_sample_floor"][region]
        print(f"[{region}] x_sim finite-sample floor {floor['mean']:.4f} +/- {floor['sem']:.4f}")
        for label, _m, _s in configurations:
            terms = report["configurations"][label]["terms"][region]
            delta = report["configurations"][label]["delta_vs_trained"][region]
            print(f"  {label:11s} x_sim {terms['x_sim_loss']['mean']:8.4f} "
                  f"(excess {terms['x_sim_loss']['mean'] - floor['mean']:+7.4f}) "
                  f"x_reco {terms['x_reco_loss']['mean']:7.4f} "
                  f"weighted {terms['weighted_total']:8.4f} "
                  f"| d_total {delta['weighted_total']['delta']:+.4f} "
                  f"({delta['weighted_total']['sigma']:.1f}s)")
    print("\n=== which x-space component pays for the mean map (mean over realisations) ===")
    for region in region_order:
        names = sorted(base_terms[region]["components"])
        print(f"[{region}]")
        for name in names:
            base = base_terms[region]["components"][name]
            pieces = []
            for label, _m, _s in configurations:
                if label == "trained":
                    continue
                entry = report["configurations"][label]["terms"][region]["components"][name]
                sem = math.sqrt(base["sem"] ** 2 + entry["sem"] ** 2)
                pieces.append(f"{label} {entry['mean'] - base['mean']:+.4f}"
                              + (f"({abs(entry['mean'] - base['mean']) / sem:.0f}s)" if sem > 0 else ""))
            print(f"  {name:28s} base {base['mean']:.5f} | " + " ".join(pieces))

    print(f"\nwrote {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
