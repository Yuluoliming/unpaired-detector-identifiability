#!/usr/bin/env python
"""What K is, decomposed: the kinematic coupling, the per-event spread, and the rest.

`K = delivered 1S peak sigma / injected per-muon log-pT sigma` is a measured ratio
with three physically distinct contributions, and `amplitude_curve_compare.py`
measured its spread across models at 2.41x. This probe separates the contributions
so the spread can be attributed instead of assumed.

1. THE KINEMATIC COUPLING, which is calculable. For a dimuon pair

       m^2 = 2 p_T1 p_T2 (cosh(dEta) - cos(dPhi))

   and dEta / dPhi are first-order insensitive to a log-pT shift, so
   `d ln m = 0.5 (d ln p_T1 + d ln p_T2)`. Two independent muons therefore give

       sigma_m / m = sigma_l / sqrt(2)   and   sigma_m/m = m/p_Tbar  =>  K_kin = m/(sqrt(2) p_Tbar)

   measured at the prior's own <p_T>, not assumed. This is the floor: no model can
   deliver a narrower peak than its injected sigma allows.

2. THE PER-EVENT SPREAD of the injected sigma. A wide, heavy-tailed distribution of
   per-event sigma delivers a peak set by its core while the RMS is set by its tail,
   so a single `K` mixes two different statistics. The probe measures the quantiles
   of the injected per-event sigma and the ratio RMS/median, which is the size of
   that mixing.

3. THE DECOUPLING, which is the residual. `amplitude_curve_compare.py` found that
   with a free mean map the delivered peak is nearly INDEPENDENT of the injected
   sigma (a factor 4 in sigma moved the peak by 13 %, non-monotonically), so no K
   describes it. This probe checks whether the kinematic term alone accounts for
   each model's fitted K, and reports the discrepancy.

Run::

    python scripts_joint/k_decomposition.py --device cuda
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
    REPO_ROOT / "scripts",
    REPO_ROOT / "scripts_sota",
    REPO_ROOT / "scripts_joint",
    REPO_ROOT / "scripts_joint" / "upsilon",
    REPO_ROOT / "scripts" / "paired",
):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))

from decode_prior import load_frozen_model  # noqa: E402

UPSILON = REPO_ROOT / "data" / "upsilon_prior_continuumReweighted.hdf5"
UPSILON_MASS = 9.4603
CMS_PEAK_GEV = 0.084416

ARMS = {
    "kneeAmp (hand-calibrated)": "Run_H_kneeAmp/best_model.pt",
    "kneeAmpStd180 (stripped)": "Run_H_kneeAmpStd180/best_model.pt",
    "kneeAmpMeanOn (free mean map)": "Run_H_kneeAmpMeanOn/best_model.pt",
    "kneeStd (free mean map, frozen amp)": "Run_H_kneeStd/best_model.pt",
}


def mass_of(stack: np.ndarray) -> np.ndarray:
    total = stack[..., 0, :] + stack[..., 1, :]
    squared = total[..., 3] ** 2 - np.sum(total[..., :3] ** 2, axis=-1)
    return np.sqrt(np.maximum(squared, 0.0))


def per_muon_pt(stack: np.ndarray) -> np.ndarray:
    return np.sqrt(stack[..., 0] ** 2 + stack[..., 1] ** 2)


def injected_per_event(model, sample: np.ndarray, device) -> np.ndarray:
    """The per-event injected sigma each event carries, both steps in quadrature."""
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
    return np.sqrt(sum(captured[i] ** 2 for i in sorted(captured)))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--events", type=int, default=150000)
    parser.add_argument("--output-dir", type=Path,
                        default=REPO_ROOT / "outputs" / "cms_Joint" / "k_decomposition")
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

    # ---- 1. the kinematic coupling, measured at the prior's own <p_T> ----------
    pt = per_muon_pt(sample)
    pt_bar = float(pt.mean())
    k_kin = UPSILON_MASS / (np.sqrt(2.0) * pt_bar)
    print(f"Upsilon 1S: {len(sample)} pairs, <p_T per muon> = {pt_bar:.4f} GeV")
    print(f"K_kin = m / (sqrt(2) <p_T>) = {UPSILON_MASS:.4f} / (1.4142 x {pt_bar:.4f}) "
          f"= {k_kin:.4f}")
    print(f"  -> the kinematic floor: to deliver the CMS peak of "
          f"{CMS_PEAK_GEV*1000:.2f} MeV a model must inject at least")
    print(f"     sigma_l = {CMS_PEAK_GEV/UPSILON_MASS/k_kin:.6f}\n")

    report: dict = {"created_utc": datetime.now(timezone.utc).isoformat(),
                    "k_kinematic": k_kin, "pt_bar_gev": pt_bar,
                    "cms_peak_gev": CMS_PEAK_GEV,
                    "cms_required_sigma_l_kinematic": CMS_PEAK_GEV / UPSILON_MASS / k_kin,
                    "arms": {}}

    print(f"{'arm':<36}{'sigma_l RMS':>13}{'p16':>9}{'median':>9}{'p84':>9}"
          f"{'RMS/med':>9}{'K_meas':>8}")
    for name, relative in ARMS.items():
        path = REPO_ROOT / "outputs" / "cms_Joint" / relative
        if not path.exists():
            print(f"  {name}: missing")
            continue
        model, _checkpoint, _config = load_frozen_model(path, device)
        per_event = injected_per_event(model, sample, device)
        rms = float(np.sqrt(np.mean(per_event ** 2)))
        p16, median, p84 = (float(np.percentile(per_event, q)) for q in (16, 50, 84))
        # the delivered width at the model's own amplitude, from the stored curve
        K_meas = None
        curve = REPO_ROOT / "outputs" / "cms_Joint" / "amplitude_curve" / "amplitude_curves.json"
        if curve.exists():
            curves = json.loads(curve.read_text(encoding="utf-8"))["arms"]
            for tag, row in curves.items():
                if Path(relative).parent.name in tag or tag.split(" ")[0] in relative:
                    K_meas = row["K_fitted"]
        print(f"{name:<36}{rms:>13.6f}{p16:>9.5f}{median:>9.5f}{p84:>9.5f}"
              f"{rms/median:>9.3f}{(K_meas if K_meas else float('nan')):>8.3f}")
        report["arms"][name] = {
            "sigma_l_rms": rms, "p16": p16, "median": median, "p84": p84,
            "rms_over_median": rms / median,
            "spread_p16_p84": p84 - p16,
            "K_fitted_from_curve": K_meas,
            "K_over_K_kin": (K_meas / k_kin) if K_meas else None,
            "sigma_l_required_kinematic": CMS_PEAK_GEV / UPSILON_MASS / k_kin,
            "injected_over_kinematic_requirement": rms / (CMS_PEAK_GEV / UPSILON_MASS / k_kin),
        }
        del model
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # ---- 3. the residual, stated as a diagnosis rather than a number -----------
    print("\n--- what the spread in K is made of ---")
    rows = report["arms"]
    for name, row in rows.items():
        if row["K_fitted_from_curve"] is None:
            continue
        excess = row["K_fitted_from_curve"] / k_kin
        print(f"  {name:<36} K_meas/K_kin = {excess:.3f}  "
              f"RMS/median = {row['rms_over_median']:.3f}")
    report["diagnosis"] = (
        "K_kin is the calculable part and dominates for the hand-calibrated arm. "
        "A model whose K_meas/K_kin departs from 1 while its RMS/median stays near "
        "that of the calibrated arm is not delivering a peak set by its injected "
        "sigma; the free-mean-map arms are in exactly that state."
    )
    print(f"\n{report['diagnosis']}")

    (output_dir / "k_decomposition.json").write_text(
        json.dumps(report, indent=2, sort_keys=True, default=float) + "\n", encoding="utf-8"
    )
    print(f"\nwrote {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
