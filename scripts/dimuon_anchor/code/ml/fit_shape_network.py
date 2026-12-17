"""Train the same network on the full line shape instead of the core width.

The width benchmark asks one question per cell: is sigma_sim / sigma_data inside
+/-10%? A generation benchmark has to ask whether the whole distribution is
right. This script keeps the architecture, truth sample, training cells and tail
budget of the delivered model and changes only the objective: the loss is the
squared difference between the model's shape fractions and the data's, with the
measured flat background added to the model (nothing subtracted from the data).

Shape bins are in units of the fitted core sigma and span the same finite mass
window as the target histograms: [z_lo, -3, -2, -1.5, -1, -0.5, 0, 0.5, 1, 1.5, 2, 3, z_hi].
The model is trained on the 12 J/psi cells that the delivered width model used;
psi(2S) and Upsilon(1S) stay held out.

Run:  python code/ml/fit_shape_network.py --steps 700 --tag v26_shape_window
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fit_anchors_v2 import (  # noqa: E402
    N_PT, TruthMixture, enforce_hygiene, sample_bins_v2)
from ml.neural_response import NeuralResponse  # noqa: E402
from ml.shape_benchmark import FIT_CELLS, Z_EDGES, load_targets  # noqa: E402

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"
TEMPERATURE = 0.15   # in units of sigma; smooths the hard bin edges


def soft_fractions(z, z_lo, z_hi, device):
    """Fractions in the 12 finite window bins, differentiable in z.

    The bins are [z_lo, -3, -2, ..., 3, z_hi], i.e. the same finite window
    that the target histograms use.  An open-tail version would put events
    outside the window into the first and last bins and would not match the
    target normalisation.
    """
    edges = torch.cat([
        torch.as_tensor([z_lo], dtype=z.dtype, device=device),
        torch.as_tensor(Z_EDGES, dtype=z.dtype, device=device),
        torch.as_tensor([z_hi], dtype=z.dtype, device=device),
    ])
    cdf = torch.sigmoid((edges.view(1, -1) - z.view(-1, 1)) / TEMPERATURE).mean(dim=0)
    return cdf[1:] - cdf[:-1]


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-pairs", type=int, default=250_000)
    ap.add_argument("--sig-hi-a", type=float, default=0.06)
    ap.add_argument("--sig-hi-bc", type=float, default=0.01)
    ap.add_argument("--ftail", type=float, default=0.06)
    ap.add_argument("--components", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="v26_shape")
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(args.seed); np.random.seed(args.seed)
    enforce_hygiene(["jpsi"], False)

    targets = load_targets("jpsi")
    fit = {k: v for k, v in targets.items() if (k[1], k[2]) in FIT_CELLS}
    print(f"shape targets: {len(targets)} J/psi, fit cells {len(fit)}")
    for k, v in sorted(fit.items()):
        print(f"  {k[1]}{k[2]} n={v['n_data']:.0f} f_sig={v['f_sig']:.2f}")

    tm = TruthMixture("jpsi", args.n_pairs, 0, device)
    print(f"truth: {args.n_pairs:,} pairs, mass dev {tm.truth_mass_dev:.2e} GeV")
    model = NeuralResponse(n_components=args.components, hidden=96, n_layers=3,
                           sig_hi=(args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    data = {k: (torch.as_tensor(v["data_frac"], dtype=torch.float32, device=device),
                torch.as_tensor(v["bkg_frac"], dtype=torch.float32, device=device),
                float(v["f_sig"]), float(v["mu"]), float(v["sigma"]),
                float(v["n_data"]), float(v["z_lo"]), float(v["z_hi"]))
            for k, v in fit.items()}

    def loss_fn():
        m, flat, _ = sample_bins_v2(model, tm)
        total = torch.zeros((), device=device)
        used = 0
        for (region, ie, ip), (d, bkg, f_sig, mu, sigma, n_data, z_lo, z_hi) in data.items():
            sel = flat == ie * N_PT + ip
            if int(sel.sum()) < 300:
                continue
            z = (m[sel] - mu) / sigma
            sim = soft_fractions(z, z_lo, z_hi, device)
            sim = sim / sim.sum().clamp_min(1e-9)
            exp = f_sig * sim + (1.0 - f_sig) * bkg
            total = total + ((exp - d) ** 2).mean()
            used += 1
        return total / max(used, 1), used

    t0 = time.time(); best = (1e9, None); hist = []
    for step in range(1, args.steps + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        loss, used = loss_fn()
        if used == 0:
            print("no bins", file=sys.stderr); return 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        f = float(loss.detach()); hist.append({"step": step, "loss": f, "bins": used})
        if f < best[0]:
            best = (f, {k: v.clone() for k, v in model.state_dict().items()}, step)
        if step % 50 == 0:
            print(f"  step {step:4d} loss={f:.6e} bins={used} t={time.time()-t0:.0f}s", flush=True)
    if best[1]:
        model.load_state_dict(best[1])
    ck = {"state_dict": model.state_dict(),
          "arch": {"n_components": args.components, "hidden": model.hidden,
                   "n_layers": 3, "sig_hi": [args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc]}}
    torch.save(ck, OUT / f"neural_response_{args.tag}.pt")
    rep = {"tag": args.tag, "steps": args.steps, "n_pairs": args.n_pairs,
           "best_step": best[2], "best_train_loss": best[0],
           "final_loss": hist[-1]["loss"] if hist else None,
           "fit_cells": [[k[1], k[2]] for k in fit],
           "loss": "mean over 12 shape bins of (expected_fraction - data_fraction)^2, "
                   "expected = f_sig * model_shape + (1-f_sig) * flat_background",
           "selection": "lowest training loss; no validation split and no early stopping"}
    (OUT / f"fit_history_{args.tag}.json").write_text(json.dumps({"history": hist, **rep}, indent=1), encoding="utf-8")
    (OUT / f"fit_report_{args.tag}.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(f"trained {args.steps} steps, best loss {best[0]:.3e} at step {best[2]}")
    print(f"wrote {OUT / f'neural_response_{args.tag}.pt'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
