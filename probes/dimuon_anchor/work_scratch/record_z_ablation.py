"""Record the Z-position ablation: the delivered checkpoint used the Z, and it hurt.

The delivered checkpoint v10 was trained on 12 J/psi shape bins plus 3 Z position
bins. The paper's own argument says the Z peak position is final-state-radiation
biased and should not be used as a scale reference. Retraining without the Z
(`v17_jpsi_only`, otherwise identical) gives

    with the Z position term     22/36
    without it                   28/36     (+6 slices)

and 16 cells flip, spread across all pT bins -- not only the high-pT cell where the
Z lives, because the network trunk is shared and the constraint propagates.

This is the paper's argument confirmed by experiment, and it means the delivered
checkpoint is not the best one available.
"""
import json
import pathlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
BAND = 0.10


def rows(path):
    d = json.loads((ROOT / path).read_text(encoding="utf-8"))
    out = {}
    for reg in ("jpsi", "psi2s", "ups1s"):
        for r in d["regions"].get(reg, {}).get("rows", []):
            out[(reg, r["ieta"], r["ipt"])] = r["ratio"]
    return out


a = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v10_fixedboost/hist_validation.json")
b = rows("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/v17_jpsi_only/hist_validation.json")
keys = sorted(set(a) & set(b))
pa = sum(1 for k in keys if abs(a[k] - 1) <= BAND)
pb = sum(1 for k in keys if abs(b[k] - 1) <= BAND)
flip = {f"{k[0]}{k[1]}{k[2]}": [round(a[k], 3), round(b[k], 3)]
        for k in keys if (abs(a[k] - 1) <= BAND) != (abs(b[k] - 1) <= BAND)}

rep = {
    "with_z_position": {"pass": pa, "n": len(keys),
                        "checkpoint": "neural_response_v10_fixedboost.pt",
                        "fit_report": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v10_fixedboost.json"},
    "without_z_position": {"pass": pb, "n": len(keys),
                           "checkpoint": "neural_response_v17_jpsi_only.pt",
                           "fit_report": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fit_report_v17_jpsi_only.json"},
    "n_cells_flipping": len(flip),
    "flips": flip,
    "why_it_matters": (
        "the Z contributes no width bin, but its three position bins were in the "
        "delivered loss. The paper argues that the Z peak position is FSR biased and "
        "must not be used as a scale reference; the ablation confirms it, and the "
        "effect is global rather than confined to high pT because the network trunk "
        "is shared."),
    "consequence": (
        "the delivered checkpoint is not the best available one. Switching to the "
        "no-Z checkpoint would change every closure-derived number in the paper "
        "(seed scatter, tail sweep, truth routes, benchmark) and is the next step."),
}
(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/z_ablation.json").write_text(json.dumps(rep, indent=1),
                                                 encoding="utf-8")
print(f"with Z {pa}/{len(keys)}   without Z {pb}/{len(keys)}   flips {len(flip)}")
print("wrote results/ml/z_ablation.json")
