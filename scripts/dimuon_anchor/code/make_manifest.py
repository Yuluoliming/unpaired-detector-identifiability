"""Build a manifest of every artifact the paper cites, with checksums.

The point is that a reader can verify that the file they open is the file the
paper used. MANIFEST.json records the path, size, SHA256 and consumer;
MANIFEST.sha256 is a standard sha256sum-compatible checksum file.

Run:  python code/make_manifest.py
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\project\MANIFEST.sha256")
JSON_OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\dimuon_anchor\project\MANIFEST.json")

# artifact -> what consumes it
CONSUMERS = {
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary.json": "anchor table, all closure numbers",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_train.json": "event-level split, train half",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/summary_test.json": "event-level split, test half",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json": "closure table, Fig 3",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v12_prior_rw/hist_validation.json": "two truth routes",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v11_split_test/hist_validation.json": "held-out events",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json": "per-bin error bars",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json": "pass-count ambiguity",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/split_difference.json": "reference fluctuation",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json": "two truth routes",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/eta_slope.json": "eta-slope reversal",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank.json": "identifiability",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json": "identifiability verdict",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_jacobian.npz": "anchor scaling",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_normalized.json": "unit-consistent Fisher normalization",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_smearing_scan.json": "Z template smearing scan",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json": "full-chain injection table",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain_multiseed.json": "full-chain injection, three seeds",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angular_mass_scale.json": "direct angular mass decomposition",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/projection_angular_bias.json": "truth-construction angular bias",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_sigma_phi.json": "per-event azimuthal feasibility",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_injection_multiseed.json": "per-event injection, known vs rebuilt truth",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_closure.json": "common-mode injection closure scan",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_units.json": "common-mode amplitude/variance conversion",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_background_order.json": "anchor widths vs background order",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/background_order_closure.json": "full closure on linear/cubic anchor tables",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v32_bglin/hist_validation.json": "closure, linear-background anchors",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v32_bgcub/hist_validation.json": "closure, cubic-background anchors",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q8_primary_endpoint.json": "benchmark primary endpoint",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_error_budget.json": "total error budget",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/q14_covariance.json": "seed-covariance bootstrap of the 2-sigma count",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/coarse_cell_closure.json": "2x3 coarse-cell closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/coarse_cell_closure_4x2.json": "4x2 coarse-cell closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v31_split_test/hist_validation.json": "held-out event split",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_seed1/hist_validation.json": "seed 1 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_seed2/hist_validation.json": "seed 2 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_seed3/hist_validation.json": "seed 3 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_seed4/hist_validation.json": "seed 4 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_seed5/hist_validation.json": "seed 5 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30z_fsr/hist_validation.json": "Z position arm with FSR-preserving truth",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30z_fsr_s1/hist_validation.json": "Z FSR arm, seed 1",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30z_fsr_s2/hist_validation.json": "Z FSR arm, seed 2",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v30_noz_ctl/hist_validation.json": "no-Z control for the FSR arm",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v26_meanlim/hist_validation.json": "delivered closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v29_withz/hist_validation.json": "Z truth rebuilt at PDG (FSR erased)",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v30z_fsr.json": "Z FSR arm fit report",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json": "scaling law",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json": "instrument calibration",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/observable_gain.json": "extra observable",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json": "extra observable, negative result",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json": "benchmark table",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json": "baseline fit",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_matched.json": "matched comparison",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_background.json": "Z decomposition",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/samesign_verdict.json": "Z decomposition verdict",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_criterion.json": "Gamma/sigma criterion",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/kinematic_coverage.json": "pT coverage",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fsr_isolation.json": "FSR isolation",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_measurability.json": "tail measurability",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_limitation_verdict.json": "tail verdict",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json": "systematic budget table",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/prior_kinematic_mismatch.json": "prior kinematic mismatch",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json": "training-seed scatter",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_by_two.json": "2x2 truth-route x event-split design",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/half_anchor_offset.json": "anchor offset between event halves",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json": "event-level common-mode bound",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/pass_convention.json": "acceptance-band convention",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/reproducibility_check.json": "reproducibility claim",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/progress.json": "objective completion and strength",
    # cited but previously untracked: found by the definition/computation audit
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json": "the 22/36 and 13/24 split quoted in the abstract",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_closure.json": "closure after the inverse-boost fix",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v10_fixedboost.json": "which bins were fitted (in/out split)",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/line_shape_gaussianity.json": "line-shape Gaussianity inside the fitted core",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_consistency.json": "the 38/41 re-fit agreement",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_ablation.json": "the with-Z vs no-Z ablation",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_deficit.json": "per-arm width deficit field",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gate_a_verdict.json": "gate A: the deficit is not a systematic",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/parameter_posterior.json": "the calibrated parameter posterior",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/per_event_posterior.json": "the per-event importance-sampling posterior",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_vs_identity.json": "floor/identity/gauge on the mass distribution",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_three_metrics.json": "SUPERSEDED: raw-data gauges",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_background_subtracted.json": "SUPERSEDED: subtraction inflated W1",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json": "the window-dependent gauges (definitive)",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_verdict.json": "what the three gauge attempts taught",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_tail_sweep.json": "f_tail swept against the gauges",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/w1_decomposition.json": "W1 split by mass region",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/otus_comparison.json": "full comparison against the OTUS project",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/benchmark_seed_robustness.json": "benchmark across three seeds",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json": "the no-Z closure (28/36)",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_recobinning/hist_validation.json": "closure with reconstructed binning",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/width_information_loss.json": "superseded by line_shape_gaussianity.json",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sweep.json": "the 13/27/22/20 tail-budget sweep",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/component_sensitivity.json": "why the component panels have no power",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/binning_sensitivity.json": "grid-granularity effect on the width",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/spectra_panels.json": "medians behind the delivered spectra figures",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/shape_loss_outcome.json": "the failed shape-loss retrain",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed1/hist_validation.json": "seed 1 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v13_seed2/hist_validation.json": "seed 2 closure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail002/hist_validation.json": "tail sweep, f=0.02",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail004/hist_validation.json": "tail sweep, f=0.04",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v15_ftail008/hist_validation.json": "tail sweep, f=0.08",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v14_prior_test/hist_validation.json": "prior-truth arm on the held-out half",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v11_split_train.json": "train-half fit report",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/half_anchor_offset.json": "anchor offset between event halves",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_statistics.json": "per-anchor statistical power",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/spectra_closure.json": "spectral closure and its limit",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode.json": "the earlier common-mode scan",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/continuum_decomposition.json": "Z background decomposition",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/anchoring/z_anchor_corrected.json": "the Z width under the corrected construction",
    "PROTOCOL.md": "frozen protocol",
    "FASTSIM.md": "the delivered simulator contract",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py": "selftest the user can run",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/make_closure_summaries.py": "the generator the three summaries lacked",
    "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_demo.py": "runnable demonstration of the API",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/core_shape_compare.json": "mode and FWHM per checkpoint",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v22_tradeoff.json": "the shape-vs-closure trade-off",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/background_model_sensitivity.json": "is the shape deviation measured?",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_final.json": "the peak-shape verdict",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_preservation.json": "the uncalibrated tail, measured",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_shape_final.json": "the peak-shape verdict and its four wrong turns",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/shape_with_background.json": "sim + background vs raw data",
    "D:/otus_program_data/dimuon_anchor/zpriors/zprior_build_report.json": "prior construction",
    "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf": "the paper",
    "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex": "the paper source",
    "reproduce.sh": "one-command pipeline",
    "requirements.txt": "Python environment for the pipeline",
    "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/benchmark.tex": "the benchmark table",
    "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/budget.tex": "the systematic budget table",
    "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/closure.tex": "the closure table",
    "D:/otus_program_data/dimuon_anchor/data/README.md": "data provenance and access statement",
    "D:/otus_program_data/dimuon_anchor/data/catalog/recon.json": "ROOT-file reconnaissance and tree catalogs",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/mass_independence_corrected.png": "mass-independence figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/anchoring/z_anchor_gamma_fix.png": "Z line-shape figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/extrapolation_closure.png": "closure figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/mass_response_three_regions.png": "mass-response figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/fisher_information.png": "Fisher information figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/anchor_scaling.png": "anchor-scaling figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/info_budget_curve.png": "information-budget figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/spectra/spectrum_xspace_m.png": "spectrum figure",
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/figures/paper/resolution_ups1s.png": "resolution figure",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    rows, missing = [], []
    for rel, use in sorted(CONSUMERS.items()):
        p = ROOT / rel
        if not p.exists():
            missing.append(rel)
            continue
        rows.append({"path": rel, "sha256": sha256(p), "bytes": p.stat().st_size,
                     "consumed_by": use})

    # Everything else under results/ is archived: not cited by the paper, but it is
    # on disk and a reader may find it. Hashing it makes the manifest complete, and
    # the `cited` flag makes clear which entries the paper actually depends on.
    cited = {r["path"] for r in rows}
    archived = []
    for f in sorted((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results")).rglob("*")):
        if not f.is_file() or f.suffix not in (".json", ".npz", ".txt", ".csv"):
            continue
        rel = str(f.relative_to(ROOT)).replace("\\", "/")
        if rel in cited:
            continue
        archived.append({"path": rel, "sha256": sha256(f), "bytes": f.stat().st_size,
                         "consumed_by": "(archived, not cited)"})

    lines = ["# sha256  path"]
    for r in rows + archived:
        lines.append(f"{r['sha256']}  {r['path']}")
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    JSON_OUT.write_text(json.dumps({"cited": rows, "archived": archived,
                                    "missing": missing,
                                    "n_cited": len(rows),
                                    "n_archived": len(archived)}, indent=1),
                        encoding="utf-8")
    print(f"hashed {len(rows)} cited + {len(archived)} archived artifacts -> {OUT.name}")
    if missing:
        print(f"  MISSING ({len(missing)}):")
        for m in missing:
            print("   ", m)
    else:
        print("  no missing artifacts")
    return 0 if not missing else 1


if __name__ == "__main__":
    raise SystemExit(main())
