"""Did the mean-residual hinge actually bound the angular bias?

The delivered model carries -22 mrad in eta and -27 mrad in phi, invisible to the mass
because a common boost changes the pair rapidity and a common rotation its azimuth. The
hinge charges the square of any excess beyond 2 mrad. This measures the bias directly on
three checkpoints: delivered, tight cap, tight cap plus hinge.
"""
import sys

import numpy as np
import torch

sys.path.insert(0, "code")
from ml.neural_response import NeuralResponse  # noqa: E402

ARMS = {
    "v17 delivered": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v17_jpsi_only.pt",
    "v22 tight cap": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v22_tight.pt",
    "v26 cap + mean limits": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt",
}
N = 20_000


def load(rel):
    ck = torch.load(rel, map_location="cpu")
    st = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(n_components=int(st["head_w.weight"].shape[0]),
                         hidden=int(st["trunk.0.weight"].shape[0]),
                         n_layers=sum(1 for x in st if x.startswith("trunk.")
                                      and x.endswith(".weight")),
                         sig_hi=tuple(float(x) for x in st["sig_hi"].tolist()))
    net.load_state_dict(st)
    net.eval()
    return net


print(f"{'arm':24s} {'point':16s} {'mean dpt/pt':>12s} {'mean deta[mrad]':>16s} "
      f"{'mean dphi[mrad]':>16s}")
rows = {}
for name, rel in ARMS.items():
    net = load(rel)
    rows[name] = {}
    for pt, eta, q in ((12.0, 0.8, 1.0), (12.0, 2.0, -1.0)):
        lp = torch.full((N,), float(np.log(pt)))
        et = torch.full((N,), eta)
        qq = torch.full((N,), q)
        with torch.no_grad():
            abc, _ = net.sample(lp, et, qq, torch.Generator().manual_seed(9))
        m = abc.mean(0).numpy()
        rows[name][f"pt{pt}_eta{eta}"] = {
            "mean_a": float(m[0]), "mean_b_mrad": float(m[1]) * 1e3,
            "mean_c_mrad": float(m[2]) * 1e3}
        r = rows[name][f"pt{pt}_eta{eta}"]
        print(f"{name:24s} pt={pt:4.0f} eta={eta:+.1f}  {r['mean_a']:+12.5f} "
              f"{r['mean_b_mrad']:+16.2f} {r['mean_c_mrad']:+16.2f}")

worst = max(abs(v["mean_b_mrad"]) for a in rows.values() for v in a.values())
print(f"\n  worst |mean deta| across arms and points: {worst:.2f} mrad")
