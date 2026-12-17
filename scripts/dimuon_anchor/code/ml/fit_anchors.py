"""Fit the neural detector response to the measured resonance anchors.

METHOD (literature-derived, see docs/ml/00_program.md Ã‚Â§1)
  * Response = neural conditional mixture density over per-muon residuals
    (code/ml/neural_response.py), conditioned on (log pT, eta, q).
  * Objective = moment AND shape matching to the measured anchor table:
        L = sum_bins { [log(sigma_sim / sigma_meas)]^2
                       + mean_k [logit(f_sim,k) - logit(f_meas,k)]^2 }
    where the f_k are the background-subtracted cumulative fractions inside a
    ladder of mass windows at c_k * sigma_meas (code/ml/shape_objective.py).
    The core-only version of this objective left the tails completely free and
    produced a simulator 2.7x too broad with 6.5x too much tail at J/psi --
    that is why the shape terms exist.
  * No per-sample heteroscedastic NLL is used, so the pathologies documented in
    2203.09168 p.1 and 2212.09184 p.1 do not apply. If a likelihood stage is
    added later, apply 2212.09184 first.

Information-budget byproduct
  `--regions jpsi` trains on the J/psi bins only; everything else is scored as
  held out. That turns "how much calibration information is needed" into a
  measurement on REAL data.

Run
  python code/ml/fit_anchors.py --regions jpsi,psi2s,ups1s --tag all3
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]   # project root (this file is code/ml/x.py)
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from otus_core import RESONANCES, kin_from_muons, lorentz_boost_dimuon  # noqa: E402
from ml.neural_response import (NeuralResponse, dimuon_mass, reco_fourvec,  # noqa: E402
                                soft_core_sigma)
from ml.shape_objective import (C_FRACS, logit, load_shape_targets,  # noqa: E402
                                smoothed_fracs)

ETA_EDGES = np.array([0.0, 0.6, 1.2, 1.8, 2.4])
PT_EDGES = np.array([3.5, 5.0, 8.0, 15.0, 40.0, 200.0])
N_ETA = len(ETA_EDGES) - 1
N_PT = len(PT_EDGES) - 1
MIN_BIN_EVENTS = 1500
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml"


def ensure_dirs() -> None:
    """Create every output directory ONCE, at program entry."""
    OUT.mkdir(parents=True, exist_ok=True)


def build_truth(region: str, n: int, seed: int, device):
    rng = np.random.default_rng(seed)
    pt = rng.uniform(3.0, 260.0, n)
    y = rng.uniform(-2.6, 2.6, n)
    phi = rng.uniform(-np.pi, np.pi, n)
    e1 = rng.normal(0.0, 1.2, n)
    p1 = rng.uniform(-np.pi, np.pi, n)
    mu1, mu2 = lorentz_boost_dimuon(pt, y, phi, RESONANCES[region].mass, e1, p1)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    t = {}
    for tag, k in (("1", k1), ("2", k2)):
        t[f"pt{tag}"] = torch.as_tensor(k["pt"], dtype=torch.float32, device=device)
        t[f"eta{tag}"] = torch.as_tensor(k["eta"], dtype=torch.float32, device=device)
        t[f"phi{tag}"] = torch.as_tensor(k["phi"], dtype=torch.float32, device=device)
    t["mass"] = RESONANCES[region].mass
    t["n"] = n
    return t


def sample_mass(model: NeuralResponse, truth: dict):
    """One response draw per pair -> (reco mass, flat bin index)."""
    aa, bb, cc = [], [], []
    for tag in ("1", "2"):
        pt = truth[f"pt{tag}"]; eta = truth[f"eta{tag}"]; phi = truth[f"phi{tag}"]
        q = torch.ones_like(pt) if tag == "1" else -torch.ones_like(pt)
        abc, _ = model.sample(torch.log(pt.clamp_min(1e-3)), eta, q)
        aa.append(abc[:, 0]); bb.append(abc[:, 1]); cc.append(abc[:, 2])
    p1 = reco_fourvec(truth["pt1"], truth["eta1"], truth["phi1"], aa[0], bb[0], cc[0])
    p2 = reco_fourvec(truth["pt2"], truth["eta2"], truth["phi2"], aa[1], bb[1], cc[1])
    m = dimuon_mass(*p1, *p2)
    pt1r = truth["pt1"] * (1.0 + aa[0]); pt2r = truth["pt2"] * (1.0 + aa[1])
    eta1r = truth["eta1"] + bb[0]; eta2r = truth["eta2"] + bb[1]
    abseta = 0.5 * (eta1r.abs() + eta2r.abs())
    apt = 0.5 * (pt1r + pt2r)
    ie = torch.bucketize(abseta, torch.as_tensor(ETA_EDGES, dtype=torch.float32,
                                                device=m.device)) - 1
    ip = torch.bucketize(apt, torch.as_tensor(PT_EDGES, dtype=torch.float32,
                                             device=m.device)) - 1
    ie = ie.clamp(0, N_ETA - 1); ip = ip.clamp(0, N_PT - 1)
    return m, ie * N_PT + ip


def loss_for(model, truths, shape_map, device, w_sigma=1.0, w_shape=1.0):
    total = torch.zeros((), device=device)
    used = 0
    detail = {}
    for region, truth in truths.items():
        want = shape_map.get(region)
        if not want:
            continue
        m, flat = sample_mass(model, truth)
        m0 = truth["mass"]
        for b, tgt in want.items():
            sel = flat == b
            n = int(sel.sum())
            if n < MIN_BIN_EVENTS:
                continue
            ms = m[sel]
            s_sim, _ = soft_core_sigma(ms, m0)
            r = torch.log(s_sim / tgt["sigma"])
            shape = smoothed_fracs(ms, m0, tgt["sigma"])
            dlogit = logit(shape) - logit(tgt["fracs_t"])
            total = total + w_sigma * r * r + w_shape * (dlogit * dlogit).mean()
            used += 1
            detail[(region, b)] = (float(s_sim.detach()), tgt["sigma"], n,
                                   float(shape[1].detach()))
    return total, used, detail


def build_shape_map(targets: dict, regions, device: str) -> dict:
    """Restrict the global shape-target table to the regions used for training.

    `device` is a REQUIRED argument on purpose: the target tensors are compared
    against tensors produced by a model on `device`, and building them on the
    wrong device is a runtime error that is trivial to prevent and easy to
    forget. Making it mandatory removes the class of bug rather than one case.
    """
    out: dict = {r: {} for r in regions}
    for (region, ieta, ipt), tgt in targets.items():
        if region not in out:
            continue
        out[region][ieta * N_PT + ipt] = {
            "sigma": tgt["sigma"], "mu": tgt["mu"], "n": tgt["n"],
            "fracs_t": torch.as_tensor(tgt["fracs"], dtype=torch.float32,
                                       device=device),
        }
    return out


def regions_for_eval(all_regions):
    return ["jpsi", "psi2s", "ups1s", "ups2s", "z"]


def main() -> int:
    ensure_dirs()
    ap = argparse.ArgumentParser()
    ap.add_argument("--regions", default="jpsi,psi2s,ups1s")
    ap.add_argument("--steps", type=int, default=900)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-truth", type=int, default=200_000)
    ap.add_argument("--components", type=int, default=6)
    ap.add_argument("--sig-hi-bc", type=float, default=0.35,
                    help="cap on sigma(deta) and sigma(dphi); the physical "
                         "resolution is ~1e-4")
    ap.add_argument("--sig-hi-a", type=float, default=0.35,
                    help="upper bound on the relative pT residual scale. The "
                         "core-width objective does not constrain tails, so this "
                         "bound is the ONLY thing stopping a tail component from "
                         "running away (validation showed 6.5x excess tail at 0.35).")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="all3")
    ap.add_argument("--no-shape", action="store_true",
                    help="disable the shape terms (core-width-only objective)")
    args = ap.parse_args()

    t0 = time.time()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")

    train_regions = [r.strip() for r in args.regions.split(",") if r.strip()]
    targets = load_shape_targets()
    shape_map = build_shape_map(targets, train_regions, device)
    n_bins = sum(len(v) for v in shape_map.values())
    print(f"training on {train_regions} -> {n_bins} measured anchor bins "
          f"(shape terms {'OFF' if args.no_shape else 'ON'}, "
          f"{len(C_FRACS)} cumulative fractions each)")

    truths = {r: build_truth(r, args.n_truth, seed=1000 + i, device=device)
              for i, r in enumerate(train_regions)}

    n_comp = max(1, int(args.components))
    ladder = tuple(1.0 + 0.5 * i for i in range(n_comp))
    sig_hi = (args.sig_hi_a, args.sig_hi_bc, args.sig_hi_bc)
    model = NeuralResponse(n_components=n_comp, sig_hi=sig_hi,
                           scale_ladder=ladder).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    w_shape = 0.0 if args.no_shape else 1.0
    best = (1e9, None)
    hist = []
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        loss, used, _ = loss_for(model, truths, shape_map, device, w_shape=w_shape)
        if used == 0:
            print("no usable bins; abort", file=sys.stderr)
            return 1
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        f = float(loss.detach())
        if not np.isfinite(f):
            print(f"  !! non-finite loss at step {step}; stopping "
                  f"(best {best[0]:.6f})", flush=True)
            break
        if f < best[0]:
            best = (f, {k: v.clone() for k, v in model.state_dict().items()})
        if step == 1 or step % 100 == 0:
            print(f"  step {step:4d}  loss={f:.5f}  bins={used}  "
                  f"t={time.time()-t0:.0f}s", flush=True)
        hist.append({"step": step, "loss": f, "used": used})

    if best[1] is not None:
        model.load_state_dict(best[1])
    torch.save({"state_dict": model.state_dict(), "arch": {"n_components": model.k, "hidden": model.hidden, "n_layers": 3, "sig_hi": [float(x) for x in sig_hi]}}, OUT / f"neural_response_{args.tag}.pt")

    model.eval()
    with torch.no_grad():
        loss, used, detail = loss_for(model, truths, shape_map, device,
                                     w_shape=w_shape)
        held = {}
        for region in regions_for_eval(None):
            if region in train_regions:
                continue
            want = build_shape_map(targets, [region], device)[region]
            if not want:
                continue
            tr = build_truth(region, args.n_truth, seed=2000, device=device)
            rows = []
            m, flat = sample_mass(model, tr)
            for b, tgt in want.items():
                sel = flat == b
                if int(sel.sum()) < MIN_BIN_EVENTS:
                    continue
                ms = m[sel]
                s_sim, _ = soft_core_sigma(ms, tr["mass"])
                shape = smoothed_fracs(ms, tr["mass"], tgt["sigma"])
                rows.append({"ieta": b // N_PT, "ipt": b % N_PT,
                             "sigma_sim": float(s_sim), "sigma_meas": tgt["sigma"],
                             "ratio": float(s_sim / tgt["sigma"]),
                             "fracs_sim": [float(x) for x in shape],
                             "fracs_meas": [float(x) for x in tgt["fracs_t"]]})
            if rows:
                rr = np.array([r["ratio"] for r in rows])
                held[region] = {"rows": rows,
                                "mean_ratio": float(rr.mean()),
                                "rms_log_ratio": float(np.sqrt((np.log(rr) ** 2).mean())),
                                "n_bins": len(rows)}

    print("\n" + "=" * 84)
    print(f"FINAL objective={float(loss):.5f} bins={used}")
    Eb, Pb = ETA_EDGES, PT_EDGES
    for (region, b), (s, sm, n, f1) in sorted(detail.items()):
        ieta, ipt = b // N_PT, b % N_PT
        print(f"  {region:7s} |eta| {Eb[ieta]:.1f}-{Eb[ieta+1]:.1f} "
              f"pT {Pb[ipt]:5.1f}-{Pb[ipt+1]:6.1f}  sim={s*1000:8.2f} "
              f"meas={sm*1000:8.2f} ratio={s/sm:6.3f}")
    if held:
        print("\nHELD-OUT (never used in this fit):")
        for region, h in held.items():
            print(f"  {region:7s} mean_ratio={h['mean_ratio']:.3f} "
                  f"rms_log={h['rms_log_ratio']:.4f} bins={h['n_bins']}")

    report = {"train_regions": train_regions, "n_target_bins": n_bins,
              "steps": args.steps, "n_truth_per_region": args.n_truth,
              "components": args.components, "sig_hi_a": args.sig_hi_a, "seed": args.seed,
              "shape_terms": not args.no_shape, "c_fracs": list(C_FRACS),
              "final_objective": float(loss), "bins_used": used,
              "per_bin": [{"region": k[0], "ieta": k[1] // N_PT, "ipt": k[1] % N_PT,
                           "sigma_sim": v[0], "sigma_meas": v[1], "n_sim": v[2],
                           "frac_at_1sigma_sim": v[3]}
                          for k, v in sorted(detail.items())],
              "held_out": held, "wall_s": round(time.time() - t0, 1),
              "notes": [
                  "shape terms match 7 cumulative fractions per bin; a core-only objective is known to leave the tails free",
                  "per-muon marginal response; event-level common mode not modelled",
                  "acceptance/efficiency not modelled",
              ]}
    (OUT / f"fit_report_{args.tag}.json").write_text(json.dumps(report, indent=1),
                                                     encoding="utf-8")
    print(f"\nwrote {OUT/f'fit_report_{args.tag}.json'}  wall={time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
