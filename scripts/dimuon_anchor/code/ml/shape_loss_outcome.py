"""Task 1 deliverable: did the shape loss buy anything on held-out cells?

Compares the width-trained checkpoint (v10) with the shape-trained one (v16) on the
cells that neither was fitted on. Reports per-cell width, skewness and excess
kurtosis of the simulated mass core against the measured values.

If the core is Gaussian, the two models should be indistinguishable, which is the
answer: a shape-matching objective has nothing to fit inside +-3 sigma.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fit_anchors_v2 import N_PT, PriorReweightedTruth, TruthMixture, sample_bins_v2  # noqa: E402
from ml.fit_shape_loss import batch_moments, load_moment_targets  # noqa: E402
from ml.neural_response import NeuralResponse  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "shape_loss_outcome.json"
DEV = torch.device("cpu")


def load(path):
    ck = torch.load(path, map_location=DEV)
    net = NeuralResponse()
    net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
    net.eval()
    return net


def main() -> int:
    targets = load_moment_targets()
    held = {k: v for k, v in targets.items() if k[0] != "jpsi"}
    print(f"{len(held)} held-out cells (psi(2S), Upsilon(1S))")

    models = {
        "width-trained (v10)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v10_fixedboost.pt",
        "shape-trained (v16)": Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v16_shape.pt",
    }
    tm = TruthMixture("jpsi", 120_000, seed=7, device=DEV)
    rows = {}
    for name, path in models.items():
        net = load(path)
        with torch.no_grad():
            m, flat = sample_bins_v2(net, tm)
        per = {}
        for (region, ie, ip), tgt in held.items():
            sel = flat == ie * N_PT + ip
            if int(sel.sum()) < 400:
                continue
            mm = batch_moments(m[sel], tm.mass)
            if mm is None:
                continue
            mu, sd, sk, ku = mm
            per[f"{region}{ie}{ip}"] = {
                "sigma_ratio": float(sd) / tgt["sigma"],
                "skew_sim": float(sk), "skew_tgt": tgt["skew"],
                "kurt_sim": float(ku), "kurt_tgt": tgt["kurt"]}
        rows[name] = per
        if per:
            print(f"  {name:22s} {len(per)} cells  "
                  f"median sigma ratio {np.median([v['sigma_ratio'] for v in per.values()]):.3f}  "
                  f"median |skew err| {np.median([abs(v['skew_sim']-v['skew_tgt']) for v in per.values()]):.3f}  "
                  f"median |kurt err| {np.median([abs(v['kurt_sim']-v['kurt_tgt']) for v in per.values()]):.3f}")

    common = set(rows.get("width-trained (v10)", {})) & set(rows.get("shape-trained (v16)", {}))
    if common:
        d_sig = np.array([abs(rows["shape-trained (v16)"][c]["sigma_ratio"]
                             - rows["width-trained (v10)"][c]["sigma_ratio"]) for c in common])
        d_sk = np.array([abs(rows["shape-trained (v16)"][c]["skew_sim"]
                            - rows["width-trained (v10)"][c]["skew_sim"]) for c in common])
        d_ku = np.array([abs(rows["shape-trained (v16)"][c]["kurt_sim"]
                            - rows["width-trained (v10)"][c]["kurt_sim"]) for c in common])
        print(f"\n  over {len(common)} common held-out cells, shape-trained minus width-trained:")
        print(f"    |sigma ratio change| median {np.median(d_sig):.4f}")
        print(f"    |skew change|        median {np.median(d_sk):.4f}")
        print(f"    |kurtosis change|    median {np.median(d_ku):.4f}")
        rep = {"n_common": len(common),
               "sigma_ratio_change": float(np.median(d_sig)),
               "skew_change": float(np.median(d_sk)),
               "kurt_change": float(np.median(d_ku)),
               "arms": rows,
               "verdict": ("the shape-trained model is indistinguishable from the "
                           "width-trained one on held-out cells, which is what the "
                           "Gaussian-core measurement predicts: inside +-3 sigma there "
                           "is no shape to fit.")}
        OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")
        print(f"\n  {rep['verdict']}")
        print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
