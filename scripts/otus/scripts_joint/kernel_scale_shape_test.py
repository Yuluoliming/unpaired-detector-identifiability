#!/usr/bin/env python
"""Is 1.10 a normalisation, or a patch on a wrong shape?

Two independent probes, both read-only, both answering a question that the
"three scales agree to 3.5 %" argument cannot:

1. **Is the card's pT law the real per-muon response?**  The paired Delphes bench
   has truth AND reco, so `log(pT_reco/pT_truth)` is a direct measurement of the
   per-muon resolution with no model in the loop. Binning it in (|eta|, pT) tests
   the card's `sqrt(a^2 + (b pT)^2)` shape against the data it was supposed to
   describe. If the ratio drifts with pT, then any single amplitude scale is a
   patch on a wrong shape and cannot be extrapolated to an unmeasured mass.

2. **How big is the functional mismatch?**  The calibration anchors on the
   Gaussian-equivalent width of a mass PEAK. The card describes a per-MUON sigma.
   These are different functionals of the same response, and their ratio is what
   makes the card look 1.43x too wide at the J/psi. Measured here per scale:
   `robust`(median per-event half-width), `std`(per-event std) and the
   Gaussian-equivalent width of the peak, computed with the SAME decoder and the
   SAME sample so only the functional differs.

Run::

    python scripts_joint/kernel_scale_shape_test.py --device cuda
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
from paired_pilot_audit import EFFICIENCY_BINS, card_r, kinematics  # noqa: E402

PAIRS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\pilot_delphes") / "paired" / "delphes_pilot_pairs.h5"
# MEANOFF is the shipped 1.00 kernel; kneeAmp is the hand-calibrated 1.10.
KERNELS = {
    "kernel 1.00 (MEANOFF)": "Run_H_kneeStdMEANOFF/best_model.pt",
    "kernel 1.10 (kneeAmp)": "Run_H_kneeAmp/best_model.pt",
}
PRIORS = {
    "jpsi": Path(r"D:\otus_program_data\otus\data") / "jpsi_unified_bare_tms10.hdf5",
    "upsilon1s": Path(r"D:\otus_program_data\otus\data") / "upsilon_prior_continuumReweighted.hdf5",
}
PT_EDGES = [2.0, 3.0, 4.0, 6.0, 9.0, 14.0, 40.0]


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    return np.sqrt(np.maximum(total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1), 0.0))


def gaussian_equivalent(counts: np.ndarray, edges: np.ndarray) -> tuple[float, float]:
    """Sigma of the Gaussian-plus-line best fit, in the sample's own units."""
    centres = 0.5 * (edges[:-1] + edges[1:])
    keep = counts > 0
    x, y = centres[keep], counts[keep].astype(np.float64)
    weight = 1.0 / np.sqrt(np.maximum(y, 1.0))
    centre_guess = float(x[np.argmax(y)])

    def solve(mu, sigma):
        basis = np.stack([np.exp(-0.5 * ((x - mu) / sigma) ** 2),
                          np.ones_like(x), x - centre_guess], axis=1)
        design = basis * weight[:, None]
        coefficients, *_ = np.linalg.lstsq(design, y * weight, rcond=None)
        return float(np.sum((design @ coefficients - y * weight) ** 2)), coefficients

    span = float(x[-1] - x[0])
    best = None
    for mu in np.linspace(centre_guess - 0.15 * span, centre_guess + 0.15 * span, 41):
        for sigma in np.linspace(0.01 * span, 0.30 * span, 45):
            chi2, coefficients = solve(mu, sigma)
            if best is None or chi2 < best[0]:
                best = (chi2, mu, sigma)
    _, mu, sigma = best
    for mu2 in np.linspace(mu - 0.01 * span, mu + 0.01 * span, 9):
        for s2 in np.linspace(max(sigma - 0.01 * span, 1e-4), sigma + 0.01 * span, 9):
            chi2, _ = solve(mu2, s2)
            if chi2 < best[0]:
                best = (chi2, mu2, s2)
    return float(best[2]), float(best[1])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=40000)
    parser.add_argument("--draws", type=int, default=8)
    parser.add_argument("--output-dir", type=Path,
                        default=Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / "kernel_scale_shape")
    args = parser.parse_args()
    device = torch.device(
        "cuda" if (args.device == "auto" and torch.cuda.is_available()) else
        ("cpu" if args.device == "auto" else args.device)
    )
    output_dir = args.output_dir.expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "question": "is 1.10 a normalisation or a patch on a wrong shape?",
                    "probe_1_card_shape": {}, "probe_2_functional_mismatch": {}}

    # ------------------------------------------------------------------ probe 1
    # The card declares sigma = sqrt(a^2 + (b pT)^2) per |eta| bin. Test that
    # shape against the paired bench, which has truth.
    print("== probe 1: is the card's pT law the real per-muon response?")
    with h5py.File(PAIRS, "r") as handle:
        for sample in ("jpsi", "z", "upsilon1s"):
            if sample not in handle:
                continue
            keep = np.flatnonzero(handle[sample]["match_status"][:] == 0)
            truth = handle[sample]["truth"][:][keep].astype(np.float64)
            reco = handle[sample]["reco"][:][keep].astype(np.float64)
            pt, eta = kinematics(truth)
            abs_eta = np.abs(eta)
            residual = np.log(np.hypot(reco[..., 0], reco[..., 1])
                              / np.hypot(truth[..., 0], truth[..., 1]))
            block: dict = {"by_eta_pt": {}, "measured_over_card_by_pt": {}}
            for low, high, _a, _b in EFFICIENCY_BINS:
                eta_mask = (abs_eta >= low) & (abs_eta < high)
                for pt_low, pt_high in zip(PT_EDGES[:-1], PT_EDGES[1:]):
                    mask = eta_mask & (pt >= pt_low) & (pt < pt_high)
                    if mask.sum() < 150:
                        continue
                    measured = float(np.std(residual[mask]))
                    card = float(np.sqrt(np.mean(card_r(pt[mask], abs_eta[mask]) ** 2)))
                    key = f"eta{low:.1f}-{high:.1f}_pt{pt_low:.0f}-{pt_high:.0f}"
                    block["by_eta_pt"][key] = {
                        "n_muons": int(mask.sum()),
                        "pt_median_gev": float(np.median(pt[mask])),
                        "measured": measured,
                        "card": card,
                        "measured_over_card": measured / card,
                    }
                    block["measured_over_card_by_pt"].setdefault(
                        f"{pt_low:.0f}-{pt_high:.0f}", []).append(measured / card)
            # collapse across eta bins: the pT trend of the mismatch
            trend = {k: float(np.mean(v)) for k, v in block["measured_over_card_by_pt"].items()}
            block["mismatch_vs_pt"] = trend
            spread = (max(trend.values()) / min(trend.values())) if len(trend) > 1 else 1.0
            block["mismatch_pt_spread"] = float(spread)
            report["probe_1_card_shape"][sample] = block
            summary = " ".join(f"{k}:{v:.3f}" for k, v in trend.items())
            print(f"  {sample:11s} measured/card by pT  {summary}")
            print(f"              spread across pT = {spread:.3f}")

    # ------------------------------------------------------------------ probe 2
    print("\n== probe 2: functional mismatch (per-muon scatter vs Gaussian peak)")
    reference_kernel = load_frozen_model(
        Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / KERNELS["kernel 1.00 (MEANOFF)"], device
    )
    del reference_kernel
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    for name, relative in KERNELS.items():
        path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus\outputs") / "cms_Joint" / relative
        if not path.exists():
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)
        model.set_noise_multipliers(1.0, 0.25)
        block: dict = {}
        for sample, prior in PRIORS.items():
            if not prior.exists():
                continue
            with h5py.File(prior, "r") as handle:
                data = handle["FDL/zData"][: args.events].astype(np.float64).reshape(-1, 2, 4)
                component = handle["FDL/component_id"][: args.events]
            # the 1S component: the peak whose width the calibration targets
            data = data[component == 0]
            flat = torch.as_tensor(np.ascontiguousarray(data.reshape(len(data), 8)),
                                   dtype=torch.float32, device=device)
            per_event = np.empty((args.draws, len(data)), dtype=np.float64)
            with torch.no_grad():
                for draw in range(args.draws):
                    torch.manual_seed(1000 + draw)
                    decoded = model.decode(flat).detach().cpu().numpy().reshape(len(data), 2, 4)
                    per_event[draw] = mass_of(decoded)
            per_event_width = per_event.std(axis=0, ddof=1)
            # merge draws to fit the peak: the mass distribution the calibration sees
            merged = np.asarray(per_event).reshape(-1)
            span = float(np.percentile(merged, 99.5) - np.percentile(merged, 0.5))
            edges = np.linspace(np.percentile(merged, 0.5), np.percentile(merged, 99.5), 101)
            counts, _ = np.histogram(merged, bins=edges)
            peak_sigma, peak_mu = gaussian_equivalent(counts, edges)
            robust = float(np.median(np.subtract(*np.percentile(per_event, [84, 16], axis=0)) / 2))
            std_median = float(np.median(per_event_width))
            block[sample] = {
                "n_pairs": int(len(data)),
                "robust_median": robust,
                "std_median": std_median,
                "gaussian_peak_sigma": peak_sigma,
                "peak_mu": peak_mu,
                "robust_over_peak": robust / peak_sigma,
                "std_over_peak": std_median / peak_sigma,
                "span": span,
            }
            print(f"  {name:24s} {sample:10s} robust {robust*1000:7.2f} | std "
                  f"{std_median*1000:7.2f} | peak {peak_sigma*1000:7.2f} MeV | "
                  f"robust/peak {robust/peak_sigma:.3f}")
        report["probe_2_functional_mismatch"][name] = block
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    (output_dir / "scale_shape_test.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
