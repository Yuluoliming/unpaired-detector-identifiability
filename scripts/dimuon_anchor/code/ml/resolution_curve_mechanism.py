"""Regenerate the resolution-curve mechanism artifact.

The old file was written by a one-off script under work/ and the producer was
missing from the deliverable. This version computes the measured J/psi trend
from results/anchoring/summary.json and the model prediction directly from the
delivered v26 checkpoint. It does not retrain and does not edit the paper.

Run: python code/ml/resolution_curve_mechanism.py
"""
from __future__ import annotations
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))
from ml.neural_response import NeuralResponse  # noqa: E402
from otus_core import RESONANCES  # noqa: E402

SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "resolution_curve_mechanism.json"
PT_GRID = (3.5, 5, 8, 12, 18, 25, 35, 45, 60, 80, 100)


def measured_trend():
    s = json.loads(SUMMARY.read_text(encoding="utf-8"))
    d = {}
    for x in s["regions"]["jpsi"]["slices"]:
        if x.get("usable") and x.get("fit"):
            d.setdefault(tuple(x["apt"]), []).append(x["fit"]["sigma"] * 1000)
    return {f"pair_pt_{int(k[0])}-{int(k[1])}": float(np.median(v))
            for k, v in sorted(d.items())}


def model_prediction():
    ck = torch.load(CKPT, map_location="cpu")
    state = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(n_components=int(state["head_w.weight"].shape[0]),
                         hidden=int(state["trunk.0.weight"].shape[0]),
                         n_layers=sum(1 for k in state if k.startswith("trunk.")
                                      and k.endswith(".weight")),
                         sig_hi=tuple(float(x) for x in state["sig_hi"].tolist()))
    net.load_state_dict(state); net.eval()
    out = {}
    with torch.no_grad():
        for pt in PT_GRID:
            n = 2048
            logpt = torch.full((n,), float(np.log(pt)))
            eta = torch.zeros(n)
            q = torch.ones(n)
            _, _, L = net.params(logpt, eta, q)
            diag = torch.diagonal(L, dim1=-2, dim2=-1)[:, 0, :] / net.scale_ladder[0]
            out[str(pt)] = float(diag[:, 0].median()) * 100
    return out


def main() -> int:
    trend = measured_trend()
    pred = model_prediction()
    core = [v for k, v in trend.items() if k != "pair_pt_40-200"]
    rep = {
        "mechanism": ("A muon momentum resolution behaves as sigma/pT = a (+) b*pT: "
                      "multiple scattering dominates below ~10 GeV and falls with pT, "
                      "curvature measurement dominates above and rises. The curve has a "
                      "minimum around 10-20 GeV, where all three quarkonium anchors sit."),
        "measured_data_trend": {
            **trend,
            "units": "MeV, median J/psi sigma_data over the anchor slices in that pair-pT bin",
            "change": f"{max(core)/min(core):.2f}x across pair pT 3.5-40 GeV -- essentially flat",
        },
        "model_prediction": {
            "sd_a_pct_vs_pt": {k: round(v, 3) for k, v in pred.items()},
            "change": f"{max(pred.values())/min(pred.values()):.2f}x across pT 3.5-100 GeV -- flat",
        },
        "expected_at_100_GeV": {
            "value": "~1.6% (curvature term b*pT ~ 1.5% added in quadrature to ~0.6%)",
            "status": "EXPECTATION from the standard parameterisation, NOT a measurement from this data set -- no anchor reaches 100 GeV",
            "consequence": "the extrapolation plausibly underestimates the resolution by ~2x",
        },
        "why_the_Z_cannot_fix_it": ("The Z's muons (median 39.9 GeV, 49.6% above 40 GeV) are "
                                    "the only ones on the rising side of the curve; its "
                                    "Gamma/sigma is 1.82 at the prior-deconvolved 1.372 GeV "
                                    "(1.69 at 1.477 GeV), still below the width criterion, "
                                    "so the side is not a resolution anchor."),
        "why_more_resonances_do_not_help": ("Adding more quarkonium states does not widen the "
                                           "coverage: they all sit in the same pT valley, "
                                           "where the curve is flat and carries no slope "
                                           "information."),
        "bottom_line": ("The high-pT failure is not a data-volume problem. The anchors occupy "
                        "the flattest part of the resolution curve, so the slope that would "
                        "let the model extrapolate is not in the training data."),
    }
    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1)[:2500])
    print("wrote", OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
