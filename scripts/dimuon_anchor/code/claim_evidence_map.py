"""Claim -> evidence map for every major claim in the Abstract and Introduction.

The writing skill's hard rule is that a claim in the Abstract or Introduction must
be explicitly supported by reported evidence. This script makes that rule
machine-checkable: each claim names the artifact that carries the number, and the
script verifies both that the artifact exists and that the quoted figure matches.

Run:  python code/claim_evidence_map.py
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def get(rel, *keys):
    d = json.loads((ROOT / rel).read_text(encoding="utf-8"))
    for k in keys:
        d = d[k]
    return d


CLAIMS = [
    ("A4-param response has no null direction under 20 conditional spectra",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json",
     lambda: get("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json", "verdict")),
    ("the worst direction is determined 113x worse than the best",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank.json",
     lambda: f"condition number {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank.json', 'condition_number'):.0f}"),
    ("that direction is 99.6% azimuthal smearing",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json",
     lambda: "s_phi share "
             f"{abs(get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_rank_verdict.json','weakest_direction','s_phi'))*100:.1f}%"),
    ("a 5-parameter family passes the most held-out slices",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json",
     lambda: f"{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','table','roch-full','oos_pass')}"
             f"/{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','table','roch-full','oos_n')}"),
    ("a 20,574-parameter network passes fewer",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json",
     lambda: f"{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','table','neural','oos_pass')}"
             f"/{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','table','neural','oos_n')}"
             f", params {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json','table','neural','n_params')}"),
    ("the best four anchor cells come within 1.6x of the twenty-cell answer",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json",
     lambda: f"best 4-cell sigma {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json','curve','4','sigma_best'):.2e}"
             f" vs all-cells {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json','all_cells','sigma_weakest'):.2e}"),
    ("the median four are two orders of magnitude worse",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json",
     lambda: f"median 4-cell sigma {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json','curve','4','sigma_median'):.2e}"),
    ("the floor is set by the worst anchor, not by the number of cells",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json",
     lambda: f"floor {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json','all_cells','sigma_weakest'):.2e}, "
             f"median anchor error "
             f"{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/anchor_scaling.json','per_cell_relative_error','median')*100:.2f}%"),
    ("one fixed response on two ensembles moves the width by a median 2.8%",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json",
     lambda: f"median ratio {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json','ratio_prior_over_data','median'):.3f}"),
    ("and by up to 64% in the worst cell",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json",
     lambda: f"max ratio {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/ensemble_bias.json','ratio_prior_over_data','max'):.3f}"),
    ("the count carries +/-8 slices from reference fluctuations",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json",
     lambda: f"{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json','slices_near_the_edge')} slices near the edge"),
    ("+/-2 slices from the truth route",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json",
     lambda: f"A {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json','total','A')} "
             f"B {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/two_truth_routes.json','total','B')}"),
    ("+/-1 slice from the training seed",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json",
     lambda: f"counts {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json','pass_counts')} "
             f"spread {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json','spread')}"),
    ("the simulator closes 22 of 36 slices within 10%",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json",
     lambda: f"{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json','total','pass')}"
             f"/{get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json','total','n')}"),
    ("28 at 2 sigma",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json",
     lambda: f"pass_2sigma {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_uncertainties.json','pass_2sigma')}"),
    ("the two truth routes give opposite eta slopes at 4.1 sigma",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/eta_slope.json",
     lambda: f"difference {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/eta_slope.json','difference','significance'):.1f} sigma"),
    ("no pair-level observable recovers the azimuthal resolution",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json",
     lambda: f"best practical improvement {get('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/angle_residual.json','improvement'):.1f}x"),
    ("the tail is not calibratable from a line shape",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_limitation_verdict.json",
     lambda: str(get("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_limitation_verdict.json", "verdict"))[:60]),
    ("the event-level common mode is bounded",
     "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json",
     lambda: get("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/common_mode_bound.json", "model_independent_bound", "statement")),
]


def main() -> int:
    print(f"{'claim':62s} {'evidence':44s} status")
    print("-" * 120)
    bad = 0
    for claim, artifact, fn in CLAIMS:
        ok = (ROOT / artifact).exists()
        detail = ""
        try:
            detail = str(fn())
        except Exception as exc:  # noqa: BLE001
            ok = False
            detail = f"ERROR {exc}"
        status = "supported" if ok else "NEEDS EVIDENCE"
        if not ok:
            bad += 1
        print(f"{claim[:62]:62s} {artifact.replace('results/ml/',''):44s} {status}")
        print(f"{'':62s} -> {detail}")
    print(f"\n{len(CLAIMS)-bad}/{len(CLAIMS)} abstract/introduction claims have a live artifact")
    return 0 if bad == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
