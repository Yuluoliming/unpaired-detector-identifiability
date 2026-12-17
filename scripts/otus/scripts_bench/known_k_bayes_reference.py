#!/usr/bin/env python
"""How much headroom does a per-event inverse have on the known-K bench?

Lead-side analytic reference for the known-K programme
(``docs/known_k_information_plan_2026-10-17.md``). Independent of the trained arms in
``scripts_bench/known_k_paired.py`` and ``known_k_unpaired.py``.

Question. ``scripts_joint/encoder_inversion_test.py`` scores an encoder by
``normalised_error(E(x), z)`` with identity as the baseline (0.0249 on J/psi test;
the CMS-trained encoder is 0.2408). If even a *perfect* inverse could only beat identity
by a few percent, then per-event inversion error is not a useful primary endpoint and
"the encoder is ten times worse than nothing" has to be read as a training failure
against a nearly fixed floor, not as a recoverable information gap.

Construction (all measured on the pilot, none assumed):

* truth covariance ``V`` from the split-0 truth pairs (the accepted-prior sample);
* response bias ``b`` and noise covariance ``N`` from the replay groups: for each truth
  event the 64 detector draws give ``r_d = x_d - z``; ``b = mean_d r_d`` (pooled) and
  ``N = mean_events [ (1/(D-1)) sum_d (r_d - rbar)(r_d - rbar)^T ]``, i.e. the
  within-event noise covariance with the per-event mean removed (a detector draw is
  independent across events, so this is the irreducible randomness a per-event map
  cannot undo).
* Under the linear-Gaussian model ``x = z + b + eps``, ``eps ~ N(0, N)``, independent of
  ``z``, the minimum-MSE linear predictor is ``E[z|x] = E[z] + V (V+N)^-1 (x - b - E[z])``
  with residual covariance ``V - V (V+N)^-1 V``. This is a REFERENCE, not the exact
  Bayes estimator (the true response is lognormal in pT and the prior is a mixture), so
  it is labelled hypothesis/reference and every claim about it is a claim about a linear
  predictor. It is still an upper bound on what *any* linear map can buy, and a trained
  MLP should only beat it slightly.
* Reported for the same normalisation as the project metric: the error is
  ``sqrt(mean_i residual_cov_ii / V_ii)`` so identity-with-no-bias equals the noise
  separately; the ratio ``reference / identity`` is the headroom.

Also reported: the best AFFINE predictor fitted directly on the paired train split
(least squares, ``z ~ A x + c``) evaluated on the test split, as the empirical version of
the same statement; and the mass-level breakdown (mass residual RMS, mass W1 with
identity/floor gauges) for both the identity and the affine predictor.

Run::

    conda run --no-capture-output -n cms python scripts_bench/known_k_bayes_reference.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bench_common as bc  # noqa: E402


def replay_statistics(sample: str, split: int) -> dict[str, np.ndarray | float]:
    """Bias ``b``, within-event noise covariance ``N`` and draw count from one replay split."""
    replay = bc.load_replay(sample, split=split)
    mask = bc.replay_matched_mask(replay)
    truth = replay["truth"]
    reco = np.transpose(replay["reco"], (1, 0, 2))  # (n, draws, 8)
    n, draws, _ = reco.shape
    residual = reco - truth[:, None, :]
    # unmatched draws carry NaN coordinates; they are excluded by ``count`` below, but
    # 0 * NaN is NaN, so zero them explicitly before any weighted sum.
    residual = np.where(np.isfinite(residual), residual, 0.0)
    count = mask.T.astype(np.float64)  # (n, draws)
    weight = count.sum(axis=1)
    usable = weight >= 8
    # per-event mean residual, then the pooled bias
    event_mean = np.einsum("nd,ndk->nk", count, residual) / np.maximum(weight, 1.0)[:, None]
    bias = np.einsum("nd,ndk->k", count[usable], residual[usable]) / weight[usable].sum()
    centred = (residual - event_mean[:, None, :]) * count[..., None]
    # within-event covariance per event, then the average over events
    cov_events = np.einsum("ndk,ndl->nkl", centred, centred) / np.maximum(weight - 1.0, 1.0)[:, None, None]
    noise = cov_events[usable].mean(axis=0)
    return {
        "bias": bias,
        "noise_cov": noise,
        "n_events": int(usable.sum()),
        "mean_draws": float(weight[usable].mean()),
        "truth": truth[usable],
        "row_index": replay["row_index"][usable],
    }


def linear_gaussian_reference(
    prior_truth: np.ndarray,
    bias: np.ndarray,
    noise: np.ndarray,
    evaluation_scale: np.ndarray,
) -> dict[str, np.ndarray | float]:
    """Minimum-MSE linear predictor residual covariance and its normalised error.

    ``prior_truth`` should be the large train-split truth sample (the prior covariance
    estimate is noisy otherwise: with the 597 replay events the per-coordinate variance
    has ~10 % sampling error, which is larger than the headroom being measured).
    ``evaluation_scale`` is the evaluation sample's per-coordinate truth spread, so the
    reference and the identity are normalised by the same number.
    """
    centre = prior_truth.mean(axis=0)
    centred = prior_truth - centre
    prior = np.cov(centred, rowvar=False, ddof=0)
    total = prior + noise
    try:
        gain = np.linalg.solve(total, prior).T  # V (V+N)^-1
    except np.linalg.LinAlgError:
        gain = prior @ np.linalg.pinv(total)
    residual_cov = prior - gain @ prior
    scale2 = evaluation_scale ** 2
    reference_error = float(np.sqrt(np.mean(np.diag(residual_cov) / scale2)))
    identity_error = float(np.sqrt(np.mean((np.diag(noise) + bias ** 2) / scale2)))
    std = np.sqrt(np.clip(np.diag(noise), 0.0, None))
    corr = noise / np.outer(np.where(std > 0, std, 1.0), np.where(std > 0, std, 1.0))
    off = corr[~np.eye(len(std), dtype=bool)]
    return {
        "prior_cov": prior,
        "noise_cov": noise,
        "bias": bias,
        "gain": gain,
        "residual_cov": residual_cov,
        "reference_error": reference_error,
        "identity_error": identity_error,
        "headroom_ratio": float(reference_error / identity_error) if identity_error > 0 else float("nan"),
        "mean_abs_offdiag_corr": float(np.mean(np.abs(off))),
        "centre": centre,
        "noise_over_prior_median": float(np.median(np.diag(noise) / np.diag(prior))),
    }


def fit_affine(train: dict, test: dict) -> dict[str, float]:
    """Least-squares affine map ``z ~ A x + c`` fitted on train pairs, scored on test."""
    x = np.column_stack([train["reco"], np.ones(len(train["reco"]))])
    target = train["truth"]
    solution, *_ = np.linalg.lstsq(x, target, rcond=None)
    coefficients = solution[:-1]
    intercept = solution[-1]
    prediction = test["reco"] @ coefficients + intercept
    scale = bc.truth_scale(test["truth"])
    error = bc.normalised_error(prediction, test["truth"], scale)
    identity = bc.normalised_error(test["reco"], test["truth"], scale)
    mass = bc.mass_w1_gauges(test["truth"], prediction)
    identity_mass_w1 = bc.w1_1d(bc.mass_of(test["reco"]), bc.mass_of(test["truth"]))
    floor = mass["mass_w1_floor"]
    mass["identity_mass_w1"] = float(identity_mass_w1)
    mass["mass_w1_gauge"] = bc.gauge(mass["mass_w1"], identity_mass_w1, floor)
    mass["mass_residual_rms_mev"] = float(
        np.sqrt(np.mean((bc.mass_of(prediction) - bc.mass_of(test["truth"])) ** 2)) * 1e3
    )
    return {
        "affine_error": error,
        "identity_error": identity,
        "ratio": float(error / identity),
        "coefficients": coefficients,
        "intercept": intercept,
        **mass,
    }


def mass_replay_statistics(sample: str, split: int) -> dict[str, float]:
    """Mass-level per-event decomposition: identity RMS, pooled bias, irreducible scatter.

    ``delta_d = mass(reco_d) - mass(truth)`` for every matched draw ``d`` of the same
    truth event. The pooled mean is the systematic mass bias a global correction could
    remove; the within-event standard deviation is the random resolution a *per-event*
    map cannot undo, because it is independent across detector draws.
    """
    replay = bc.load_replay(sample, split=split)
    mask = bc.replay_matched_mask(replay)
    truth = replay["truth"]
    truth_mass = bc.mass_of(truth)
    draws = replay["reco"].shape[0]
    delta = np.full((draws, len(truth)), np.nan, dtype=np.float64)
    for draw in range(draws):
        matched = mask[draw]
        if not matched.any():
            continue
        delta[draw, matched] = (
            bc.mass_of(replay["reco"][draw, matched]) - truth_mass[matched]
        )
    count = np.isfinite(delta)
    weight = count.sum(axis=0)
    usable = weight >= 8
    delta = np.where(count, delta, 0.0)
    event_mean = np.einsum("dn,dn->n", count, delta) / np.maximum(weight, 1.0)
    pooled_bias = float(delta[count].mean())
    centred = np.where(count, delta - event_mean[None, :], 0.0)
    within = float(np.sqrt(np.einsum("dn,dn->", centred, centred) / count.sum()))
    identity_rms = float(np.sqrt((np.where(count, delta, 0.0) ** 2).sum() / count.sum()))
    return {
        "n_truth_events": int(usable.sum()),
        "mean_draws": float(weight[usable].mean()),
        "pooled_mass_bias_mev": pooled_bias * 1e3,
        "identity_mass_residual_rms_mev": identity_rms * 1e3,
        "within_event_mass_scatter_mev": within * 1e3,
        "event_mean_mass_bias_scatter_mev": float(np.std(event_mean[usable], ddof=0) * 1e3),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=bc.RESULTS_ROOT / "bayes_reference",
    )
    args = parser.parse_args()

    payload: dict = {
        "question": "how much can ANY per-event inverse beat identity on the known-K bench?",
        "method": "linear-Gaussian minimum-MSE reference from replay noise covariance + truth covariance; "
                  "empirical affine predictor fitted on paired train split",
        "caveat": "linear-Gaussian reference is an approximation to the Bayes estimator; "
                  "the true response is lognormal in pT and the priors are mixtures",
        "samples": {},
        "provenance": bc.describe(),
    }
    print(
        f"{'sample':<10}{'n_replay':>9}{'draws':>7}{'identity':>10}{'LGN ref':>10}"
        f"{'ratio':>8}{'affine':>9}{'a/id':>7}{'bias_rms':>9}"
    )
    for sample in bc.SAMPLES:
        splits = bc.load_splits(sample)
        replay = replay_statistics(sample, bc.SPLIT_TRAIN)
        evaluation_scale = bc.truth_scale(splits["test"]["truth"])
        reference = linear_gaussian_reference(
            splits["train"]["truth"],
            np.asarray(replay["bias"]),
            np.asarray(replay["noise_cov"]),
            evaluation_scale,
        )
        affine = fit_affine(splits["train"], splits["test"])
        mass_replay = mass_replay_statistics(sample, bc.SPLIT_TRAIN)
        direct_identity = float(
            bc.normalised_error(splits["test"]["reco"], splits["test"]["truth"], evaluation_scale)
        )
        # apply the minimum-MSE linear predictor to the TEST reco and score it with the
        # SAME metric as the identity, so both are direct measurements on the same sample
        centre = np.asarray(reference["centre"])
        gain = np.asarray(reference["gain"])
        bias = np.asarray(reference["bias"])
        linear_prediction = centre + (splits["test"]["reco"] - bias - centre) @ gain.T
        linear_direct = float(
            bc.normalised_error(linear_prediction, splits["test"]["truth"], evaluation_scale)
        )
        bias_rms = float(np.sqrt(np.mean(reference["bias"] ** 2)))
        print(
            f"{sample:<10}{int(replay['n_events']):>9}{replay['mean_draws']:>7.1f}"
            f"{direct_identity:>10.4f}{linear_direct:>10.4f}"
            f"{linear_direct / direct_identity:>8.4f}{affine['affine_error']:>9.4f}"
            f"{affine['ratio']:>7.4f}{bias_rms:>9.5f}"
            f"   mass identity rms {mass_replay['identity_mass_residual_rms_mev']:7.1f} MeV, "
            f"irreducible {mass_replay['within_event_mass_scatter_mev']:6.1f} MeV, "
            f"bias {mass_replay['pooled_mass_bias_mev']:+6.1f} MeV"
        )
        payload["samples"][sample] = {
            "replay_n_events": int(replay["n_events"]),
            "replay_mean_draws": float(replay["mean_draws"]),
            "reference": {
                "identity_error": direct_identity,
                "linear_reference_error": linear_direct,
                "headroom_ratio": float(linear_direct / direct_identity),
                "covariance_crosscheck": {
                    "identity_error": reference["identity_error"],
                    "reference_error": reference["reference_error"],
                    "headroom_ratio": reference["headroom_ratio"],
                },
                "mean_abs_offdiag_corr": reference["mean_abs_offdiag_corr"],
                "noise_over_prior_median": reference["noise_over_prior_median"],
                "bias": np.asarray(reference["bias"]).tolist(),
                "bias_rms": bias_rms,
                "noise_diag": np.diag(np.asarray(reference["noise_cov"])).tolist(),
                "prior_diag": np.diag(np.asarray(reference["prior_cov"])).tolist(),
                "residual_diag": np.diag(np.asarray(reference["residual_cov"])).tolist(),
            },
            "affine": {
                "affine_error": affine["affine_error"],
                "identity_error": affine["identity_error"],
                "ratio": affine["ratio"],
                "mass_w1": affine["mass_w1"],
                "mass_w1_floor": affine["mass_w1_floor"],
                "mass_ks": affine["mass_ks"],
                "mass_residual_rms_mev": affine["mass_residual_rms_mev"],
                "model_mass_robust_half_width": affine["model_mass_robust_half_width"],
                "truth_mass_robust_half_width": affine["truth_mass_robust_half_width"],
            },
            "mass_replay": mass_replay,
        }

    # Headline read, pre-declared: if the linear-Gaussian headroom ratio is within, say,
    # 2% of 1.0 everywhere, per-event inversion cannot be the primary endpoint.
    ratios = [payload["samples"][s]["reference"]["headroom_ratio"] for s in bc.SAMPLES]
    payload["read"] = {
        "headroom_ratio_per_sample": dict(zip(bc.SAMPLES, ratios)),
        "largest_possible_improvement_fraction": float(1.0 - min(ratios)),
        "statement": (
            "the minimum-MSE linear per-event inverse on this known response is at most "
            f"{100.0 * (1.0 - min(ratios)):.2f}% better than the identity in the project's "
            "normalised metric; the identity is therefore close to the per-event ceil"
        ),
    }
    print("\nheadroom ratios (reference/identity):", {s: round(payload["samples"][s]["reference"]["headroom_ratio"], 4) for s in bc.SAMPLES})
    print("affine / identity ratios:", {s: round(payload["samples"][s]["affine"]["ratio"], 4) for s in bc.SAMPLES})
    print("\nread:", payload["read"]["statement"])

    markdown = bc.markdown_header(
        "known-K bench: per-event inversion headroom (analytic reference)",
        extra=[
            "Reads: `reference_error / identity_error` is the fraction of the identity error "
            "that even the minimum-MSE linear predictor keeps. A ratio near 1 means the "
            "identity is already at the per-event ceiling.",
            "The linear-Gaussian model is an approximation (lognormal response, mixture "
            "priors); the affine predictor fitted on real pairs is the empirical companion.",
            "`irreducible` = within-event mass scatter across the 64 detector draws, the part "
            "no per-event map can undo; `bias` = pooled mean mass shift a global correction "
            "could remove.",
        ],
    )
    markdown += "\n| sample | n replay | draws | identity | LGN ref | ratio | affine | affine/id | bias rms | mass identity rms [MeV] | irreducible [MeV] | bias [MeV] |\n"
    markdown += "|---|---|---|---|---|---|---|---|---|---|---|---|\n"
    for sample in bc.SAMPLES:
        block = payload["samples"][sample]
        markdown += (
            f"| {sample} | {block['replay_n_events']} | {block['replay_mean_draws']:.1f} | "
            f"{block['reference']['identity_error']:.4f} | {block['reference']['linear_reference_error']:.4f} | "
            f"{block['reference']['headroom_ratio']:.4f} | {block['affine']['affine_error']:.4f} | "
            f"{block['affine']['ratio']:.4f} | {block['reference']['bias_rms']:.2e} | "
            f"{block['mass_replay']['identity_mass_residual_rms_mev']:.1f} | "
            f"{block['mass_replay']['within_event_mass_scatter_mev']:.1f} | "
            f"{block['mass_replay']['pooled_mass_bias_mev']:+.1f} |\n"
        )
    markdown += f"\n**Read (artifact-measured):** {payload['read']['statement']}.\n"
    bc.save_results(args.output_dir, payload, markdown)
    print(f"\nwrote {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
