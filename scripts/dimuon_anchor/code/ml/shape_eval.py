"""Evaluate width-trained and shape-trained models on the full line shape.

Four models, one target construction, one set of cells:
  * Rochester family fitted to the core width (the existing width baseline)
  * Rochester family fitted to the full shape (new)
  * the delivered network, trained on the core width
  * the same network, trained on the full shape (new)

The primary metric is the RMS fraction difference over the ten inner
(signal-dominated) bins.  The full twelve-bin RMS is also recorded because it
closes the whole histogram, but it is dominated by the two wide window bins and
is not a signal-shape metric.  All shape bins are in units of the fitted core
sigma; psi(2S) and Upsilon(1S) are held out.

Run: python code/ml/shape_eval.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from measure_anchor import ETA_EDGES, PT_EDGES  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture  # noqa: E402
from ml.neural_response import NeuralResponse, dimuon_mass, reco_fourvec  # noqa: E402
from ml.shape_benchmark import (  # noqa: E402
    FIT_CELLS, expected_fracs, load_targets, rochester_cells, sim_fracs)

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "shape_models.json"
N_TRUTH = 300_000


def load_network(path):
    ck = torch.load(path, map_location="cpu")
    state = ck["state_dict"] if "state_dict" in ck else ck
    net = NeuralResponse(
        n_components=int(state["head_w.weight"].shape[0]),
        hidden=int(state["trunk.0.weight"].shape[0]),
        n_layers=sum(1 for k in state if k.startswith("trunk.") and k.endswith(".weight")),
        sig_hi=tuple(float(x) for x in state["sig_hi"].tolist()))
    net.load_state_dict(state)
    net.eval()
    return net


def truth_arrays(region):
    tm = TruthMixture(region, N_TRUTH, 0, "cpu")
    return (tm.pt1.numpy(), tm.eta1.numpy(), tm.phi1.numpy(),
            tm.pt2.numpy(), tm.eta2.numpy(), tm.phi2.numpy())


def network_cells(net, truth, seed=23):
    pt1, eta1, phi1, pt2, eta2, phi2 = truth
    g = torch.Generator().manual_seed(seed)
    out = []
    with torch.no_grad():
        for pt, eta, phi, q in ((pt1, eta1, phi1, 1.0), (pt2, eta2, phi2, -1.0)):
            abc, _ = net.sample(torch.as_tensor(np.log(np.maximum(pt, 1e-6)), dtype=torch.float32),
                                torch.as_tensor(eta, dtype=torch.float32),
                                torch.as_tensor(np.full(pt.shape, q), dtype=torch.float32),
                                generator=g)
            a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
            p4 = reco_fourvec(torch.as_tensor(pt, dtype=torch.float32),
                              torch.as_tensor(eta, dtype=torch.float32),
                              torch.as_tensor(phi, dtype=torch.float32),
                              a, b, c)
            out.append(tuple(t.detach() for t in p4))
        m = dimuon_mass(*out[0], *out[1]).detach().numpy()
    # reco kinematics for the cell assignment
    # the four-vectors are in (px,py,pz,E); rebuild pt/eta from them
    def kin(p4):
        px, py, pz, e = p4
        pt = torch.sqrt(px * px + py * py)
        eta = torch.asinh(pz / pt.clamp_min(1e-9))
        return pt.numpy(), eta.numpy()
    pt1r, eta1r = kin(out[0]); pt2r, eta2r = kin(out[1])
    abseta = 0.5 * (np.abs(eta1r) + np.abs(eta2r))
    apt = 0.5 * (pt1r + pt2r)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, len(ETA_EDGES) - 2)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, len(PT_EDGES) - 2)
    cells = {}
    for i, j in set(zip(ie.tolist(), ip.tolist())):
        sel = (ie == i) & (ip == j)
        cells[(i, j)] = m[sel]
    return cells


def eval_cells(cells, targets):
    rows = []
    bin_diffs = []
    for (region, ie, ip), cell in targets.items():
        if (ie, ip) not in cells:
            continue
        sf = sim_fracs(cells[(ie, ip)], cell)
        if sf is None:
            continue
        e = expected_fracs(sf, cell)
        d = np.asarray(cell["data_frac"])
        diff = e - d
        bin_diffs.append(diff)
        # The first and last bins are the wide, background-dominated window
        # bins.  The core bins are the signal-dominated part of the lineshape.
        core = diff[1:-1]
        inner = diff[3:9]
        w = d / max(d.sum(), 1e-12)
        split = "train" if (region == "jpsi" and (ie, ip) in FIT_CELLS) else "held_out"
        rows.append({"ieta": ie, "ipt": ip, "split": split,
                     "rms_frac": float(np.sqrt(np.mean(diff ** 2))),
                     "core_rms_frac": float(np.sqrt(np.mean(core ** 2))),
                     "inner_rms_frac": float(np.sqrt(np.mean(inner ** 2))),
                     "weighted_rms_frac": float(np.sqrt(np.sum(w * diff ** 2))),
                     "max_abs_frac": float(np.max(np.abs(diff))),
                     "n_data": cell["n_data"], "f_sig": cell["f_sig"]})
    if not rows:
        return None
    rms = [x["rms_frac"] for x in rows]
    worst = max(rows, key=lambda x: x["rms_frac"])
    bd = np.asarray(bin_diffs)
    out = {"n": len(rows), "mean_rms_frac": float(np.mean(rms)),
           "median_rms_frac": float(np.median(rms)),
           "mean_core_rms_frac": float(np.mean([x["core_rms_frac"] for x in rows])),
           "mean_inner_rms_frac": float(np.mean([x["inner_rms_frac"] for x in rows])),
           "mean_weighted_rms_frac": float(np.mean([x["weighted_rms_frac"] for x in rows])),
           "mean_bin_diff": bd.mean(axis=0).tolist(),
           "mean_abs_bin_diff": np.abs(bd).mean(axis=0).tolist(),
           "worst_cell": worst, "per_cell": rows, "splits": {}}
    for split in ("train", "held_out"):
        sub = [x for x in rows if x["split"] == split]
        if sub:
            out["splits"][split] = {
                "n": len(sub),
                "mean_rms_frac": float(np.mean([x["rms_frac"] for x in sub])),
                "mean_core_rms_frac": float(np.mean([x["core_rms_frac"] for x in sub])),
                "mean_inner_rms_frac": float(np.mean([x["inner_rms_frac"] for x in sub])),
                "mean_weighted_rms_frac": float(np.mean([x["weighted_rms_frac"] for x in sub])),
            }
    return out


def main() -> int:
    roch_width = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/rochester_baseline.json").read_text())["params"]
    rw = np.array([roch_width[k] for k in ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")])
    shape = json.loads((ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/shape_benchmark.json").read_text())
    rf = np.array([shape["params"][k] for k in ("a0", "eta_slope", "b_per_GeV", "sigma_eta", "sigma_phi")])
    nets = {
        "network_width": load_network(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_meanlim.pt"),
        "network_shape_open": load_network(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_shape.pt"),
        "network_shape": load_network(ROOT / "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/neural_response_v26_shape_window.pt"),
    }
    out = {"n_truth": N_TRUTH, "models": {}}
    for region in ("jpsi", "psi2s", "ups1s"):
        targets = load_targets(region)
        truth = truth_arrays(region)
        models = {
            "rochester_width": {(k[1], k[2]): v for k, v in
                                rochester_cells(region, *truth, rw, seed=23).items()},
            "rochester_full": {(k[1], k[2]): v for k, v in
                               rochester_cells(region, *truth, rf, seed=23).items()},
        }
        for name, net in nets.items():
            models[name] = network_cells(net, truth, seed=23)
        for name, cells in models.items():
            res = eval_cells(cells, targets)
            out["models"].setdefault(name, {})[region] = res
            if res:
                sp = res["splits"]
                extra = " ".join(f"{k}={v['n']}:{v['mean_rms_frac']:.4f}"
                                 for k, v in sp.items())
                print(f"{name:18s} {region:7s} n={res['n']:2d} "
                      f"mean RMS {res['mean_rms_frac']:.4f} core {res['mean_core_rms_frac']:.4f} "
                      f"inner {res['mean_inner_rms_frac']:.4f} weighted {res['mean_weighted_rms_frac']:.4f} "
                      f"median {res['median_rms_frac']:.4f} {extra}")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"wrote {OUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
