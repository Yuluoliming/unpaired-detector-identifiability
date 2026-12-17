"""Aggregate all training runs + diagnostics into results/response/summary.json and
results/response/model_comparison.md (single source of truth for the report).

    python code/response/summarize.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
RES = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response"
RUN_ORDER = ["mdn_gauss_n120k_s0", "mdn_studentt_n120k_s0", "flow_maf_n120k_s0"]
ANCHOR_VALUES = {"jpsi": 31.2, "psi2s": 35.6, "ups1s": 84.4, "z": 807.0}


def main() -> int:
    out = {
        "synthetic_pairs": True,
        "honesty": ("paired training/evaluation data are SYNTHETIC "
                    "(otus_core/detector.py). This project has no generator-level truth "
                    "and no MC; no real paired data exists. Real-data resonance anchors "
                    "are used only as external targets for the detector override."),
        "runs": {},
        "artifacts": {},
    }
    for run in RUN_ORDER:
        run_dir = RES / "runs" / run
        met = json.loads((run_dir / "metrics.json").read_text())
        diag = json.loads((RES / "diagnostics" / run / "diagnostics.json").read_text())
        tw = diag["two_sample_vs_synthetic_truth"]["overall"]
        out["runs"][run] = {
            "family": met["family"], "n_pairs": met["n_pairs"], "epochs": met["epochs"],
            "n_parameters": met["n_parameters"], "train_wall_s": round(met["train_wall_s"], 2),
            "val_nll_final": met["val_nll_final"], "pass_frac": met["pass_frac"],
            "flip_frac": met["flip_frac"],
            "pit_chi2_ndf": {k: diag["pit"]["global"][k]["chi2_ndf"] for k in "abc"},
            "pit_ks": {k: diag["pit"]["global"][k]["ks_uniform"] for k in "abc"},
            "coverage": diag["coverage"]["overall"],
            "coverage_worst_abs_dev": diag["coverage"]["worst_abs_dev"],
            "tail_ratio": {k: tw[k]["tail_ratio"] for k in "abc"},
            "ks_model_vs_truth": {k: tw[k]["ks"] for k in "abc"},
            "w1_over_width": {k: tw[k]["w1_over_width"] for k in "abc"},
            "corr_truth": diag["corr_truth"], "corr_model": diag["corr_model"],
            "corr_diff": diag["corr_diff"],
            "charge_bias": diag["charge_bias"], "common_mode": diag["common_mode"],
            "sigma_m_mev": {k: diag["sigma_m_vs_anchor"][k]["sigma_inclusive_mev"]
                            for k in diag["sigma_m_vs_anchor"]},
            "sigma_m_vs_anchor_ratio": {k: diag["sigma_m_vs_anchor"][k]["ratio_vs_anchor"]
                                        for k in diag["sigma_m_vs_anchor"]},
            "end_to_end": diag["end_to_end_dimuon"],
            "n_failures": len(diag["failures"]),
            "failures": [f["check"] for f in diag["failures"]],
        }
    anchor = json.loads((RES / "anchor_calibration.json").read_text())
    audit = json.loads((RES / "synthetic_audit.json").read_text())
    stress = json.loads((RES / "stress" / "stress.json").read_text())
    out["anchor_calibration"] = {
        "override": anchor["override"],
        "fit": anchor["fit"],
        "measured_default_mev": {k: anchor["measured_default"][k]["sigma_inclusive_mev"]
                                 for k in ANCHOR_VALUES},
        "measured_anchored_mev": {k: anchor["measured_anchored"][k]["sigma_inclusive_mev"]
                                  for k in ANCHOR_VALUES},
        "jpsi_per_eta_ratio": anchor["summary"]["jpsi_ratio_per_eta"],
        "z_ratio": anchor["summary"]["z_ratio"],
        "caveats": anchor["provenance"]["caveats"],
    }
    out["synthetic_audit"] = audit
    out["stress_capability"] = {
        "honesty": stress["honesty"],
        "injected_mix_matrix": stress["injected_mix_matrix"],
        "corr_data": stress["corr_data"], "corr_model": stress["corr_model"],
        "max_abs_corr_diff": stress["max_abs_corr_diff"],
        "flip": stress["flip"], "pit_ks_vs_uniform": stress["pit_ks_vs_uniform"],
        "train_s": stress["train_s"], "n_pairs": stress["n_pairs"],
    }
    out["best_model_by_val_nll"] = min(out["runs"], key=lambda r: out["runs"][r]["val_nll_final"])
    out["artifacts"] = {
        "anchor_calibration": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/anchor_calibration.json",
        "synthetic_audit": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/synthetic_audit.json",
        "stress": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/stress/stress.json",
        "diagnostics_dir": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/diagnostics/<run_id>/",
        "figures": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/diagnostics/<run_id>/figs/*.png",
        "runs": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/response/runs/<run_id>/",
    }
    (RES / "summary.json").write_text(json.dumps(out, indent=1), encoding="utf-8")

    g = out["runs"]["mdn_gauss_n120k_s0"]
    lines = ["# Response-model comparison (source: results/response/summary.json)", "",
             "SYNTHETIC pairs only (`otus_core.detector`); no real paired data exists.",
             "Detector parameters = anchored override in `anchor_calibration.json` "
             "(derived from the lead's real-data resonance anchors).", "",
             "| run | family | n_pairs | params | train [s] | val NLL | PIT $\\chi^2$/ndf a,b,c | "
             "cov68 a,b,c | tail_ratio a,b,c | corr(a,b) truth/model | failures |",
             "|---|---|---|---|---|---|---|---|---|---|---|"]
    for run, v in out["runs"].items():
        cov = v["coverage"]
        lines.append(
            f"| {run} | {v['family']} | {v['n_pairs']:,} | {v['n_parameters']:,} | "
            f"{v['train_wall_s']:.1f} | {v['val_nll_final']:.4f} | "
            f"{v['pit_chi2_ndf']['a']:.1f}, {v['pit_chi2_ndf']['b']:.1f}, {v['pit_chi2_ndf']['c']:.1f} | "
            f"{cov['a']['68']:.4f}, {cov['b']['68']:.4f}, {cov['c']['68']:.4f} | "
            f"{v['tail_ratio']['a']:.3f}, {v['tail_ratio']['b']:.3f}, {v['tail_ratio']['c']:.3f} | "
            f"{v['corr_truth'][0][1]:+.4f} / {v['corr_model'][0][1]:+.4f} | {v['n_failures']} |")
    lines += ["", "## Failures per run", ""]
    for run, v in out["runs"].items():
        lines.append(f"- **{run}** ({v['family']}): "
                     + (", ".join(v["failures"]) if v["failures"] else "none against declared tolerances"))
    lines += ["", "## Dimuon mass resolution: model vs real-data anchors", "",
              "| resonance | real-data anchor [MeV] | default DetectorConfig [MeV] | "
              "anchored override [MeV] | model (mdn_gauss) [MeV] | model/anchor |",
              "|---|---|---|---|---|---|"]
    ac = out["anchor_calibration"]
    for k, av in ANCHOR_VALUES.items():
        lines.append(f"| {k} | {av} | {ac['measured_default_mev'][k]:.1f} | "
                     f"{ac['measured_anchored_mev'][k]:.1f} | {g['sigma_m_mev'][k]:.1f} | "
                     f"{g['sigma_m_vs_anchor_ratio'][k]:.3f} |")
    lines += ["", "J/psi per-|eta| bin ratio (anchored synthetic / anchor, |eta| bins 0-0.6, "
                  "0.6-1.2, 1.2-1.8, 1.8-2.4): "
                  + ", ".join(f"{x:.3f}" for x in ac["jpsi_per_eta_ratio"]), "",
              "The synthetic detector family reproduces the low-|eta| J/psi anchor but "
              "overshoots the high-pT anchors (Upsilon/Z); the fit residual pattern shows the "
              "family cannot match all anchors simultaneously -- a genuine negative result.", "",
              "## Capability stress test (FABRICATED response; proves expressivity only)", "",
              f"- injected mix matrix -> max |corr(model) - corr(data)| = "
              f"{out['stress_capability']['max_abs_corr_diff']:.4f}",
              f"- charge-flip probability: model "
              f"{out['stress_capability']['flip']['mean_p_flip_model']:.4f} vs injected "
              f"{out['stress_capability']['flip']['mean_p_flip_injected']:.4f}",
              f"- PIT KS vs uniform: {json.dumps(out['stress_capability']['pit_ks_vs_uniform'])}", ""]
    (RES / "model_comparison.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {RES/'summary.json'} and {RES/'model_comparison.md'}")
    print("\n".join(lines[:14]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
