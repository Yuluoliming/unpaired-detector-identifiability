#!/usr/bin/env python
"""CMS-side distribution-level unfolding prototype (plan item C1).

The known-K programme (``docs/known_k_information_2026-10-17.md`` §2, §7, Q6) established
that a per-event inverse is at its identity ceiling while a distribution-level deconvolution
with a measured kernel recovers the mass spectrum (bench: W1 14.0 -> 7.2 MeV J/psi,
83.0 -> 27.4 MeV Upsilon). This script ports that estimator to the real CMS open-data
marginal, using the declared-calibrated model as the response kernel.

What is measured, per region (jpsi, z):

* ``m_x``  CMS detector-level dimuon mass (the observable, from the run's cached x_test);
* ``m_z``  truth-level dimuon mass of the prior the model was trained on (z_test);
* ``m_d``  model-decoded mass, D(z), from the frozen checkpoint;
* kernel   histogram of ``m_d - m_z`` (the model's mass-transfer kernel, 1-D approximation);
* unfolded Richardson-Lucy deconvolution of the CMS ``m_x`` histogram with that kernel;
* reference numbers: identity (raw ``m_x`` vs ``m_z``) and the split-half finite-sample floor
  of ``m_z``; W1 by CDF integration on a fixed grid.

Boundaries, stated because they decide what may be claimed:

* the kernel is the MODEL's own response (declared calibration, hand-calibrated 1.10 kernel),
  and ``m_z`` is the same prior the model trained on. This is a **model-assisted closure
  test** of the unfolding machinery on the CMS marginal, not independent evidence about the
  true detector response;
* the kernel is 1-D in mass; the real response depends on kinematics, so the deconvolution is
  an approximation (the known-K bench quantified the same approximation);
* CMS open data has no truth partner; ``m_z`` is the MG5 prior, not collision truth.

Run::

    conda run --no-capture-output -n cms python scripts_joint/cms_unfolding_prototype.py --device cpu
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
for _directory in (
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_sota"),
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts_joint") / "upsilon",
    Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus\scripts") / "paired",
):
    if str(_directory) not in sys.path:
        sys.path.insert(0, str(_directory))

from physics import invariant_mass_np  # noqa: E402
from decode_prior import load_frozen_model  # noqa: E402
from joint_data import load_joint_regions  # noqa: E402

MUON_MASSES = (0.1056583745, 0.1056583745)
GRIDS = {
    "jpsi": {"low": 2.60, "high": 3.60, "bins": 200},
    "z": {"low": 65.0, "high": 115.0, "bins": 300},
}
KERNEL_HALF_RANGE = {"jpsi": 0.35, "z": 5.0}
KERNEL_BINS = {"jpsi": 141, "z": 201}
ITERATIONS = 100
SENSITIVITY_ITERATIONS = (10, 1000)


def mass_of(events: np.ndarray) -> np.ndarray:
    values = np.asarray(events, dtype=np.float64)
    if len(values) == 0:
        return np.empty(0)
    return np.asarray(invariant_mass_np(values, daughter_masses=MUON_MASSES), dtype=np.float64)


def cdf_w1_density(density: np.ndarray, reference: np.ndarray, edges: np.ndarray) -> float:
    density = np.clip(np.asarray(density, dtype=np.float64), 0.0, None)
    total = density.sum()
    if total <= 0:
        return float("nan")
    cdf_density = np.cumsum(density) / total
    counts, _ = np.histogram(reference, bins=edges)
    if counts.sum() == 0:
        return float("nan")
    cdf_reference = np.cumsum(counts) / counts.sum()
    return float(np.sum(np.abs(cdf_density - cdf_reference) * np.diff(edges)))


def kernel_from_decoded(
    sample: str, m_decoded: np.ndarray, m_truth: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1-D mass-transfer kernel from the model decode, and its grid."""
    delta = np.asarray(m_decoded, dtype=np.float64) - np.asarray(m_truth, dtype=np.float64)
    delta = delta[np.isfinite(delta)]
    delta_edges = np.linspace(
        -KERNEL_HALF_RANGE[sample], KERNEL_HALF_RANGE[sample], KERNEL_BINS[sample]
    )
    counts, _ = np.histogram(delta, bins=delta_edges)
    kernel_density = counts / max(counts.sum(), 1.0)
    delta_centres = 0.5 * (delta_edges[:-1] + delta_edges[1:])
    grid = GRIDS[sample]
    edges = np.linspace(grid["low"], grid["high"], grid["bins"] + 1)
    centres = 0.5 * (edges[:-1] + edges[1:])
    shift = centres[:, None] - centres[None, :]  # delta = m_reco(j) - m_truth(i)
    operator = np.interp(
        shift.ravel(), delta_centres, kernel_density, left=0.0, right=0.0
    ).reshape(shift.shape)
    operator = np.clip(operator, 0.0, None)
    operator = operator / np.maximum(operator.sum(axis=0, keepdims=True), 1e-12)
    return operator, edges, delta


def richardson_lucy(data: np.ndarray, operator: np.ndarray, iterations: int) -> np.ndarray:
    estimate = np.full_like(data, data.sum() / len(data), dtype=np.float64)
    data = np.clip(np.asarray(data, dtype=np.float64), 0.0, None)
    for _ in range(iterations):
        forward = operator @ estimate
        ratio = data / np.maximum(forward, 1e-12)
        estimate = np.clip(estimate * (operator.T @ ratio), 0.0, None)
        total = estimate.sum()
        if total <= 0:
            break
        estimate = estimate * (data.sum() / total)
    return estimate


def robust_half_width(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=np.float64)
    values = values[np.isfinite(values)]
    if len(values) < 4:
        return float("nan")
    q16, q84 = np.quantile(values, [0.16, 0.84])
    return float((q84 - q16) / 2.0)


def half_width_from_density(density: np.ndarray, edges: np.ndarray) -> float:
    density = np.clip(np.asarray(density, dtype=np.float64), 0.0, None)
    if density.sum() <= 0:
        return float("nan")
    cumulative = np.cumsum(density) / density.sum()
    centres = 0.5 * (edges[:-1] + edges[1:])
    return float(0.5 * (np.interp(0.84, cumulative, centres) - np.interp(0.16, cumulative, centres)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "Run_H_kneeAmp" / "best_model.pt",
        help="frozen model whose decoder supplies the response kernel",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--num-samples", type=int, default=None, help="cap on loaded events (None = all cached)")
    parser.add_argument("--max-events", type=int, default=200000, help="cap per-array used in the histograms")
    parser.add_argument(
        "--output-dir", type=Path, default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "unfolding_cms"
    )
    parser.add_argument("--seed", type=int, default=20261018)
    args = parser.parse_args()

    import torch

    device = torch.device(args.device)
    model, checkpoint, config = load_frozen_model(args.checkpoint, device)
    model.eval()
    arrays, cache_info, _region_configs, _pairs = load_joint_regions(
        config, num_samples=args.num_samples, use_cache=True, log=lambda message: None
    )

    rng = np.random.default_rng(args.seed)
    payload: dict = {
        "question": "can distribution-level unfolding recover the CMS dimuon mass spectrum "
                    "where no per-event inverse can improve?",
        "method": "Richardson-Lucy with the frozen model's decoded mass-transfer kernel; "
                  "CMS x_test data vs the MG5 truth prior z_test",
        "checkpoint": str(args.checkpoint),
        "iterations": ITERATIONS,
        "sensitivity_iterations": list(SENSITIVITY_ITERATIONS),
        "labels": "model-assisted closure on the CMS marginal; kernel and truth prior are model/training "
                  "objects, not independent detector or collision truth",
        "caveats": [
            "the kernel is the model's own declared-calibrated response (Delphes-derived hand "
            "calibration), not an independent CMS response measurement",
            "m_z is the MG5 prior the model trained on, not collision truth",
            "the kernel is one-dimensional in mass; the true response depends on kinematics",
        ],
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "regions": {},
    }
    print(
        f"{'region':<8}{'n_x':>8}{'n_z':>8}{'identityW1':>12}{'unfoldedW1':>12}"
        f"{'ratio':>7}{'floorW1':>10}{'HW_x':>9}{'HW_unf':>9}{'HW_z':>9}"
    )
    for sample in ("jpsi", "z"):
        block = arrays[sample]
        z_all = np.asarray(block["z_test"])
        if len(z_all) > args.max_events:
            z_index = rng.choice(len(z_all), args.max_events, replace=False)
        else:
            z_index = np.arange(len(z_all))
        z_selected = z_all[z_index]
        m_z = mass_of(z_selected)
        m_x = mass_of(block["x_test"])
        if len(m_x) > args.max_events:
            m_x = rng.choice(m_x, args.max_events, replace=False)
        z_tensor = torch.as_tensor(np.ascontiguousarray(z_selected), dtype=torch.float32, device=device)
        with torch.no_grad():
            decoded = model.decode(z_tensor)
            decoded = decoded[0] if isinstance(decoded, tuple) else decoded
        m_d = mass_of(decoded.detach().cpu().numpy())
        operator, edges, delta = kernel_from_decoded(sample, m_d, m_z)
        data, _ = np.histogram(m_x, bins=edges)
        unfolded = richardson_lucy(data, operator, ITERATIONS)
        identity_w1 = cdf_w1_density(np.asarray(data, dtype=np.float64), m_z, edges)
        unfolded_w1 = cdf_w1_density(unfolded, m_z, edges)
        order = rng.permutation(len(m_z))
        half = len(m_z) // 2
        floor_w1 = cdf_w1_density(
            np.histogram(m_z[order[:half]], bins=edges)[0].astype(np.float64),
            m_z[order[half: 2 * half]],
            edges,
        )
        # model's own kernel-consistency: decode mass histogram against truth
        decoded_w1 = cdf_w1_density(
            np.histogram(m_d, bins=edges)[0].astype(np.float64), m_z, edges
        )
        sensitivity = {}
        for iterations in SENSITIVITY_ITERATIONS:
            estimate = richardson_lucy(data, operator, iterations)
            sensitivity[str(iterations)] = {
                "w1": cdf_w1_density(estimate, m_z, edges),
                "robust_half_width": half_width_from_density(estimate, edges),
            }
        hw_x = robust_half_width(m_x)
        hw_unf = half_width_from_density(unfolded, edges)
        hw_z = robust_half_width(m_z)
        print(
            f"{sample:<8}{len(m_x):>8}{len(m_z):>8}{identity_w1:>12.5f}{unfolded_w1:>12.5f}"
            f"{unfolded_w1 / identity_w1:>7.3f}{floor_w1:>10.5f}{hw_x:>9.5f}{hw_unf:>9.5f}{hw_z:>9.5f}"
        )
        payload["regions"][sample] = {
            "n_events_x": int(len(m_x)),
            "n_events_z": int(len(m_z)),
            "n_decoded": int(len(m_d)),
            "grid": GRIDS[sample],
            "kernel_half_range": KERNEL_HALF_RANGE[sample],
            "identity_w1": identity_w1,
            "unfolded_w1": unfolded_w1,
            "unfolded_over_identity": float(unfolded_w1 / identity_w1),
            "truth_half_split_floor_w1": floor_w1,
            "model_decoded_vs_truth_w1": decoded_w1,
            "mass_robust_half_width": {
                "cms_x": hw_x, "unfolded": hw_unf, "truth_prior": hw_z,
            },
            "mass_mean_gev": {
                "cms_x": float(np.mean(m_x)), "truth_prior": float(np.mean(m_z)),
                "model_decoded": float(np.mean(m_d)),
            },
            "sensitivity_iterations": sensitivity,
            "kernel_delta_mean_gev": float(np.mean(delta)),
            "kernel_delta_robust_half_width_gev": robust_half_width(delta),
            "figures": {
                "edges": edges.tolist(),
                "data_histogram": data.astype(int).tolist(),
                "truth_histogram": np.histogram(m_z, bins=edges)[0].astype(int).tolist(),
                "model_decoded_histogram": np.histogram(m_d, bins=edges)[0].astype(int).tolist(),
                "unfolded_density": unfolded.tolist(),
            },
        }
    ratios = {sample: payload["regions"][sample]["unfolded_over_identity"] for sample in payload["regions"]}
    payload["read"] = {
        "unfolded_over_identity_w1": ratios,
        "statement": (
            "distribution-level unfolding of the CMS marginal with the model's declared-calibrated "
            "kernel reduces the mass W1 to "
            + ", ".join(f"{name} {100.0 * ratio:.1f}% of identity" for name, ratio in ratios.items())
            + "; this is a model-assisted closure (kernel and truth prior are not independent)."
        ),
    }
    print("\nread:", payload["read"]["statement"])

    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "results.json").write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    markdown = [
        "# CMS-side distribution-level unfolding prototype (C1)",
        "",
        f"*created {payload['created_utc']}. Checkpoint `{args.checkpoint}`; iterations {ITERATIONS}.*",
        "",
        "**Boundary:** model-assisted closure on the CMS marginal. The response kernel comes from the "
        "frozen model's own decoder (declared-calibrated, Delphes-derived) and the truth histogram is the "
        "MG5 prior the model trained on; neither is independent collision truth. The kernels are 1-D in "
        "mass, an approximation to a kinematic-dependent response.",
        "",
        "| region | n CMS | n truth | identity W1 | unfolded W1 | ratio | floor | HW CMS | HW unfolded | HW truth |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for sample, block in payload["regions"].items():
        hw = block["mass_robust_half_width"]
        markdown.append(
            f"| {sample} | {block['n_events_x']} | {block['n_events_z']} | "
            f"{block['identity_w1']:.4f} | {block['unfolded_w1']:.4f} | "
            f"{block['unfolded_over_identity']:.3f} | {block['truth_half_split_floor_w1']:.4f} | "
            f"{hw['cms_x']:.4f} | {hw['unfolded']:.4f} | {hw['truth_prior']:.4f} |"
        )
    markdown += ["", f"**Read (artifact-measured):** {payload['read']['statement']}", ""]
    (output_dir / "RESULTS.md").write_text("\n".join(markdown), encoding="utf-8")
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
