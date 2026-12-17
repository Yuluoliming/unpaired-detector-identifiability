"""One read-only table for the std-denominator grid (memory.md Session 80/81).

    python scripts_joint/grid_readout_table.py [--arms H_kneeStd ...]

Per arm and checkpoint: the kernel's calibration target and tail_ratio (read from the
run's own resolved config), the within-z std as a MEDIAN (scorecard Axis R) and as an
RMS over events (d3b probe ``kernel_only_std_gev``), the zero-noise mean-map spread,
the native decoded J/psi mass std, and the conditional median slice ratio (Axis C).
Nothing is trained and nothing under data/ or outputs/ is modified.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
ARMS = ["H_kneeStd", "H_kneeStdA", "H_kneeStdTail10", "H_kneeStdTail00"]
SHORT = {
    "stage1best": "stage1",
    "stage2best": "stage2",
    "stage3best": "stage3",
    "last": "last",
}


def load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arms", nargs="*", default=ARMS)
    args = parser.parse_args()

    for arm in args.arms:
        run = REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint" / f"Run_{arm}"
        probe = load(REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/d3b_readout_probe" / arm / "d3b_readout.json")
        score = load(REPO_ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus/outputs/cms_Joint/scorecard" / f"Run_{arm}" / "scorecard.json")
        resolved = load(run / "config.resolved.json")
        if probe is None or score is None:
            print(f"{arm}: incomplete (probe={probe is not None}, scorecard={score is not None})")
            continue
        spec = (
            resolved.get("model", {}).get("decoder_noise_overrides", {}).get("core_sigma_floor_spec", {})
            if resolved
            else {}
        )
        targets = (spec.get("provenance") or {}).get("targets_gev") or {}
        cms_std = probe["reference"]["cms_mass_std_gev"]
        print(
            f"== {arm}: target_std_jpsi={targets.get('jpsi')} tail_ratio={spec.get('tail_ratio')} "
            f"cms_std={cms_std:.5f} selection={(score.get('selection') or {}).get('status')}"
        )
        print(
            "   ckpt    within_std_med  within_robust  kernel_rms  map_spread  native_std  x_data  C_med"
        )
        for label, entry in probe["checkpoints"].items():
            short = SHORT.get(label, label)
            want = "last_model" if short == "last" else f"stage{short[-1]}"
            key = next(
                (
                    k
                    for k in score["checkpoints"]
                    if (k == "last_model" if want == "last_model" else k.startswith("best_") and want in k)
                ),
                None,
            )
            block = score["checkpoints"].get(key) or {}
            R = (block.get("R") or {}).get("jpsi") or {}
            stats = R.get("full_stats") or {}
            C = ((block.get("C") or {}).get("jpsi") or {}).get("native") or {}
            print(
                f"   {short:<7} {stats.get('within_std_median_gev', float('nan'))*1000:13.2f}"
                f" {stats.get('within_robust_median_gev', float('nan'))*1000:14.2f}"
                f" {entry['kernel_only_std_gev']*1000:11.2f}"
                f" {entry['zero_noise']['ensemble_std_gev']*1000:11.2f}"
                f" {entry['native_noise']['ensemble_std_gev']*1000:11.2f}"
                f" {entry['native_noise']['ensemble_std_gev']/cms_std:7.3f}"
                f" {C.get('decode_ratio_median', float('nan')):6.2f}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
