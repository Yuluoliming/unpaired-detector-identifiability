"""Which estimator is wrong: the sampler or my moment code?

Takes the delivered checkpoint, samples masses for one anchor cell with the SAME
call the trainer uses (sample_bins_v2), and reports the core width three ways:
soft_core_sigma (the closure's estimator), a robust interquantile window, and a
plain standard deviation. If soft_core_sigma agrees with the target and my moment
code does not, the estimator is at fault and the training numbers can be trusted
only after it is fixed.
"""
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fit_anchors_v2 import N_PT, TruthMixture, sample_bins_v2  # noqa: E402
from ml.neural_response import NeuralResponse, soft_core_sigma  # noqa: E402

CKPT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v10_fixedboost.pt"

dev = torch.device("cpu")
tm = TruthMixture("jpsi", 200_000, seed=1000, device=dev)
ck = torch.load(CKPT, map_location=dev)
net = NeuralResponse()
net.load_state_dict(ck["state_dict"] if "state_dict" in ck else ck)
net.eval()

with torch.no_grad():
    m, flat = sample_bins_v2(net, tm)

for (ie, ip) in [(0, 1), (2, 3), (3, 1)]:
    sel = flat == ie * N_PT + ip
    mm = m[sel]
    n = mm.numel()
    if n < 500:
        continue
    d = mm - tm.mass
    sc, mu0 = soft_core_sigma(mm, tm.mass)
    q = torch.quantile(d, torch.tensor([0.16, 0.50, 0.84]))
    iqr_sd = float((q[2] - q[0]) / 2)
    plain = float(d.std())
    print(f"cell ({ie},{ip}) n={n}")
    print(f"   soft_core_sigma = {float(sc)*1000:7.1f} MeV")
    print(f"   16-84 half range= {iqr_sd*1000:7.1f} MeV")
    print(f"   plain std       = {plain*1000:7.1f} MeV")
    print(f"   fraction beyond 3x core = "
          f"{float((d.abs() > 3*float(sc)).float().mean())*100:.2f}%")

# --- now the estimator used by the shape-loss trainer, on the same cells
from ml.fit_shape_loss import batch_moments  # noqa: E402

print("\n--- batch_moments (trainer estimator) ---")
for (ie, ip) in [(0, 1), (0, 2), (2, 3)]:
    sel = flat == ie * N_PT + ip
    mm = m[sel]
    if mm.numel() < 500:
        continue
    mu, sd, sk, ku = batch_moments(mm, tm.mass)
    print(f"cell ({ie},{ip}) batch_moments sigma = {float(sd)*1000:7.1f} MeV "
          f"skew {float(sk):+.3f} kurt {float(ku):+.3f}")
