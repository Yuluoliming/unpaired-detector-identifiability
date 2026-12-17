#!/usr/bin/env python
"""Is the response's stochastic part diagonal? Measure it before changing the architecture.

Why this probe exists. The architecture adds INDEPENDENT per-coordinate Student-t
noise to a 6-vector of cylindrical coordinates:

    theta' = theta + mean_delta(theta) + sigma_core(theta)*eps_core + sigma_tail(theta)*eps_tail

with `eps` drawn independently for each of the six coordinates. That is a DIAGONAL
stochastic model: every correlation between coordinates has to be carried by the
deterministic `mean_delta`. Two measurements in this line make that suspicious:

  * the mean map absorbs 25-34 % of the within-z variance at the Upsilon 1S on
    `Run_H_kneeAmpStruct180` and 48-58 % on older arms, and its share grows with
    the number of populations in the prior;
  * every trainable-amplitude arm injects 0.77-0.88 of the resolution it needs, a
    systematic ~20 % shortfall that no scalar calibration fixes.

This script settles whether the diagonal assumption is the cause, WITHOUT training:
it decodes one fixed truth event many times, forms the covariance of the resulting
coordinates, and asks how far that covariance is from diagonal.

Two covariances are reported for each fixed z, and the distinction matters:

  * WITHIN: the covariance across the draws for a single z. Because the noise is
    independent per draw, this is (up to the deterministic map's response) the
    model's own noise covariance. A diagonal model gives a diagonal matrix here.
  * TOTAL: the covariance across the whole fixed-z sample at one draw, which is
    what the delivered peak sees - it mixes the noise with the mean map's spread.

The ratio of off-diagonal to diagonal structure is the verdict. If WITHIN is
strongly diagonal, the diagonal assumption is not the missing 20 % and the
architecture does not need a flow for that reason. If WITHIN has large
off-diagonal terms, they are coming from the mean map's theta-dependence, which is
the mechanism that would be replaced by a flow.

Run::

    python scripts_joint/noise_covariance_probe.py --device cuda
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

UPSILON = Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5"
JPSI = Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5"
COORD_NAMES = ["log_pt_minus", "eta_minus", "phi_minus",
               "log_pt_plus", "eta_plus", "phi_plus"]
ARMS = {
    "kneeAmp (hand-calibrated, correct width)":
        "Run_H_kneeAmp/best_model.pt",
    "Struct180 (structured mean, trainable amplitude)":
        "Run_H_kneeAmpStruct180/best_RunHkneeAmpStruct180_stage1_deterministic_warmup.pt",
    "kneeStd (free mean map, frozen amplitude)":
        "Run_H_kneeStd/best_RunHkneeStd_stage1_deterministic_warmup.pt",
}


def p4_to_cylindrical(values: np.ndarray) -> np.ndarray:
    """(n, 8) p4 -> (n, 6) [log pT-, eta-, phi-, log pT+, eta+, phi+].

    Same convention as `scripts_sota/cylindrical_flow.p4_to_cylindrical`:
    p1 = columns 0:4, p2 = columns 4:8, each (px, py, pz, E).
    """
    p1, p2 = values[:, 0:4], values[:, 4:8]
    out = np.empty((len(values), 6), dtype=np.float64)
    for offset, p in ((0, p1), (3, p2)):
        pt = np.sqrt(np.maximum(p[:, 0] ** 2 + p[:, 1] ** 2, 1e-12))
        out[:, offset + 0] = np.log(pt)
        out[:, offset + 1] = np.arcsinh(p[:, 2] / pt)
        out[:, offset + 2] = np.arctan2(p[:, 1], p[:, 0])
    return out


def decode_cylindrical(model, z_pair: np.ndarray, draws: int, device) -> np.ndarray:
    """(draws, n, 6) cylindrical coordinates of `draws` decodes of each z."""
    flat = np.ascontiguousarray(z_pair, dtype=np.float32).reshape(len(z_pair), 8)
    tensor = torch.as_tensor(flat, dtype=torch.float32, device=device)
    out = []
    with torch.no_grad():
        for _ in range(draws):
            decoded = model.decode(tensor).detach().cpu().numpy()
            out.append(p4_to_cylindrical(decoded))
    return np.stack(out, axis=0)


def covariance_analysis(sample: np.ndarray) -> dict:
    """Covariance and correlation of (draws, n, 6) over the DRAW axis.

    `sample` is (draws, n, 6) for ONE fixed z, so axis 0 is the stochastic axis.
    """
    draws, n, dim = sample.shape
    flat = sample.reshape(draws * n, dim)
    # pool the per-event covariances: E_z[ Cov(m | z) ], the law-of-total-variance
    # within term, which is the model's own noise covariance
    within = np.zeros((dim, dim))
    for index in range(n):
        block = sample[:, index, :]
        if draws < 2:
            continue
        centred = block - block.mean(axis=0, keepdims=True)
        within += centred.T @ centred / max(draws - 1, 1)
    within /= max(n, 1)
    # the across term: covariance of the per-event means
    means = sample.mean(axis=0)
    across = np.cov(means, rowvar=False, bias=True) if n > 1 else np.zeros((dim, dim))
    total = np.cov(flat, rowvar=False, bias=True)

    def corr(matrix: np.ndarray) -> np.ndarray:
        scale = np.sqrt(np.clip(np.diag(matrix), 1e-300, None))
        return matrix / np.outer(scale, scale)

    with np.errstate(invalid="ignore", divide="ignore"):
        within_corr = corr(within)
        total_corr = corr(total)
    off = within_corr - np.diag(np.diag(within_corr))
    total_off = total_corr - np.diag(np.diag(total_corr))
    eigenvalues = np.linalg.eigvalsh(within)
    return {
        "within_covariance": within.tolist(),
        "within_correlation": np.nan_to_num(within_corr).tolist(),
        "across_covariance": across.tolist(),
        "total_covariance": total.tolist(),
        "total_correlation": np.nan_to_num(total_corr).tolist(),
        "within_max_abs_offdiagonal": float(np.nanmax(np.abs(off))),
        "within_mean_abs_offdiagonal": float(np.nanmean(np.abs(np.triu(off, 1)))),
        "total_max_abs_offdiagonal": float(np.nanmax(np.abs(total_off))),
        "total_mean_abs_offdiagonal": float(np.nanmean(np.abs(np.triu(total_off, 1)))),
        "within_condition_number": float(eigenvalues[-1] / max(eigenvalues[0], 1e-300)),
        "within_trace": float(np.trace(within)),
        # the two log-pT coordinates of the two muons: the pair the mass cares about
        "corr_logpt_minus_plus": float(np.nan_to_num(within_corr)[0, 3]),
        "diagonal_fraction_of_variance": float(
            np.trace(within) / max(np.trace(total), 1e-300)
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=256, help="fixed z events")
    parser.add_argument("--draws", type=int, default=64)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "noise_covariance")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    priors = {"upsilon1s": (UPSILON, 0), "jpsi": (JPSI, 0)}
    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "draws": args.draws, "events": args.events,
                    "coordinate_names": COORD_NAMES, "arms": {}}
    print(f"{args.events} fixed z events x {args.draws} decodes per arm\n")

    for arm, relative in ARMS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            print(f"  {arm}: missing checkpoint")
            continue
        model, _ck, _cfg = load_frozen_model(path, device)
        print(f"== {arm}")
        report["arms"][arm] = {}
        for region, (prior, component) in priors.items():
            if not prior.exists():
                continue
            with h5py.File(prior, "r") as handle:
                data = handle["FDL/zData"][:].astype(np.float64).reshape(-1, 2, 4)
                comp = handle["FDL/component_id"][:]
            pool = data[comp == component]
            if len(pool) < args.events:
                continue
            rng = np.random.default_rng(20261014)
            chosen = pool[rng.choice(len(pool), size=args.events, replace=False)]
            sample = decode_cylindrical(model, chosen, args.draws, device)
            analysis = covariance_analysis(sample)
            report["arms"][arm][region] = analysis
            within = np.array(analysis["within_correlation"])
            print(f"   {region}: within max|offdiag| {analysis['within_max_abs_offdiagonal']:.4f}"
                  f" | mean|offdiag| {analysis['within_mean_abs_offdiagonal']:.4f}"
                  f" | corr(logpt-,logpt+) {analysis['corr_logpt_minus_plus']:+.4f}")
            print(f"      noise trace / total trace = "
                  f"{analysis['diagonal_fraction_of_variance']:.4f}")
            np.set_printoptions(precision=3, suppress=True, linewidth=140)
            print("      within correlation matrix:")
            for row_index, name in enumerate(COORD_NAMES):
                print(f"        {name:<13}" + " ".join(
                    f"{within[row_index, col]:+6.3f}" for col in range(6)))
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print()

    # ---------------------------------------------------------------- verdict
    def collect(key: str) -> list[float]:
        return [arm[region][key] for arm in report["arms"].values()
                for region in arm if key in arm[region]]

    off_diag = collect("within_mean_abs_offdiagonal")
    max_off = collect("within_max_abs_offdiagonal")
    logpt_corr = collect("corr_logpt_minus_plus")
    verdict: dict = {}
    if off_diag:
        worst = max(max_off)
        verdict["worst_within_offdiagonal"] = worst
        verdict["mean_within_offdiagonal"] = float(np.mean(off_diag))
        verdict["mean_corr_logpt_minus_plus"] = float(np.mean(logpt_corr))
        if worst < 0.10:
            verdict["diagnosis"] = (
                "the response's stochastic part is DIAGONAL to within "
                f"{worst:.3f} in correlation: the independent per-coordinate noise "
                "is not what is losing the ~20 % of width, and a flow is NOT "
                "required for that reason"
            )
        elif worst < 0.30:
            verdict["diagnosis"] = (
                f"the stochastic part carries off-diagonal structure up to {worst:.3f}; "
                "a diagonal model misses part of it, but only part - a correlated-noise "
                "model would be the targeted fix rather than a full flow"
            )
        else:
            verdict["diagnosis"] = (
                f"the stochastic part is STRONGLY non-diagonal (up to {worst:.3f}); the "
                "independent per-coordinate noise cannot represent the response and a "
                "conditional flow is the architecturally correct fix"
            )
        print(f"VERDICT: {verdict['diagnosis']}")
    report["verdict"] = verdict

    (output_dir / "noise_covariance.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
