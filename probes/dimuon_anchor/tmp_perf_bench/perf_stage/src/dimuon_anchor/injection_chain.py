
"""Full-chain injection calibration of the closure instrument.

WHY THIS EXISTS
---------------
The closure compares a simulated width (response applied to a truth ensemble)
with a measured width (the data's own anchors). That ratio is only an
instrument reading if the instrument is linear and unbiased. This script
injects a KNOWN response into the same chain and runs it end to end:

    observed pairs -> truth at PDG -> R_inj -> pseudo-data
    pseudo-data -> anchor fits -> truth' -> train R_hat -> closure

If the chain recovered the injected response, the learned core scales would
equal the injected ones and the closure ratio would be 1. Any deviation is
the instrument bias, not a property of the detector.

The pseudo-data background is a flat Poisson background at the measured
J/psi S/B = 3.8; that is a stated simplification (the real background is
combinatorial and sloped). It affects the anchor fit in the same way on both
sides, so it cancels to first order in the ratio.

Run:
  python src/dimuon_anchor/injection_chain.py --sigmas 1e-4 3e-4 1e-3 --steps 700
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

from dimuon_anchor.paths import (REPO_ROOT as ROOT, DATA as DATA_ROOT, OUT as OUT_ROOT, MODELS, PAPER_NUMBERS)

from dimuon_anchor.measure_anchor import ETA_EDGES, PT_EDGES, fit_slice  # noqa: E402
from dimuon_anchor.fastsim import pair_observables  # noqa: E402
from dimuon_anchor.fit_anchors_v2 import sample_bins_v2  # noqa: E402
from dimuon_anchor.neural_response import (NeuralResponse, dimuon_mass, reco_fourvec,  # noqa: E402
                                soft_core_sigma)
from dimuon_anchor.validate_hist import load_kinematics  # noqa: E402
from dimuon_anchor import RESONANCES, kin_from_muons, rebuild_at_mass_4vec  # noqa: E402

M0 = RESONANCES["jpsi"].mass
ETA = ETA_EDGES
PT = PT_EDGES
N_ETA, N_PT = len(ETA) - 1, len(PT) - 1
EDGES = np.arange(2.55, 3.60, 0.0005)
CENTERS = 0.5 * (EDGES[:-1] + EDGES[1:])
SPEC = {"fit": (2.60, 3.55), "sb": ((2.60, 2.85), (3.30, 3.55))}
FIT_LO, FIT_HI = SPEC["fit"]
IN_WIN = (CENTERS >= FIT_LO) & (CENTERS <= FIT_HI)
BINW = float(CENTERS[1] - CENTERS[0])
A0 = 0.0090
B_SLOPE = 3.3e-4
SIGMA_ETA = 3.0e-4
SIGMA_PHI = 1.0e-4
SB = 3.8
MU_ERR = 0.045
W_MEAN = 200.0


def cell_of(abseta, apt):
    ie = np.clip(np.searchsorted(ETA, abseta, side="right") - 1, 0, N_ETA - 1)
    ip = np.clip(np.searchsorted(PT, apt, side="right") - 1, 0, N_PT - 1)
    return ie, ip


def truth_from_pairs(pt1, eta1, phi1, pt2, eta2, phi2, m0, device):
    mu1, mu2 = rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, m0)
    k1, k2 = kin_from_muons(mu1), kin_from_muons(mu2)
    t = type("T", (), {})()
    t.mass = m0
    t.n = len(k1["pt"])
    for tag, k in (("1", k1), ("2", k2)):
        for col in ("pt", "eta", "phi"):
            setattr(t, f"{col}{tag}", torch.as_tensor(k[col], dtype=torch.float32, device=device))
    t.q = {"1": torch.ones(t.n, device=device), "2": -torch.ones(t.n, device=device)}
    mo = pair_observables(np.asarray(k1["pt"]), np.asarray(k1["eta"]), np.asarray(k1["phi"]),
                          np.asarray(k2["pt"]), np.asarray(k2["eta"]), np.asarray(k2["phi"]))
    t.truth_mass_dev = float(np.max(np.abs(mo["m"] - m0)))
    return t


def inject(truth, sigma_phi, rng):
    """Apply a known per-muon response to a truth pair sample."""
    n = truth.n
    sig_a1 = np.sqrt(A0 ** 2 + (B_SLOPE * truth.pt1.detach().cpu().numpy()) ** 2)
    sig_a2 = np.sqrt(A0 ** 2 + (B_SLOPE * truth.pt2.detach().cpu().numpy()) ** 2)
    pt1, eta1, phi1 = (truth.pt1.cpu().numpy(), truth.eta1.cpu().numpy(), truth.phi1.cpu().numpy())
    pt2, eta2, phi2 = (truth.pt2.cpu().numpy(), truth.eta2.cpu().numpy(), truth.phi2.cpu().numpy())
    a1 = sig_a1 * rng.standard_normal(n); a2 = sig_a2 * rng.standard_normal(n)
    b1 = SIGMA_ETA * rng.standard_normal(n); b2 = SIGMA_ETA * rng.standard_normal(n)
    c1 = sigma_phi * rng.standard_normal(n); c2 = sigma_phi * rng.standard_normal(n)
    p1 = reco_fourvec(torch.as_tensor(pt1, dtype=torch.float32),
                      torch.as_tensor(eta1, dtype=torch.float32),
                      torch.as_tensor(phi1, dtype=torch.float32),
                      torch.as_tensor(a1, dtype=torch.float32),
                      torch.as_tensor(b1, dtype=torch.float32),
                      torch.as_tensor(c1, dtype=torch.float32))
    p2 = reco_fourvec(torch.as_tensor(pt2, dtype=torch.float32),
                      torch.as_tensor(eta2, dtype=torch.float32),
                      torch.as_tensor(phi2, dtype=torch.float32),
                      torch.as_tensor(a2, dtype=torch.float32),
                      torch.as_tensor(b2, dtype=torch.float32),
                      torch.as_tensor(c2, dtype=torch.float32))
    m = dimuon_mass(*p1, *p2).cpu().numpy()
    mu1d = {"px": p1[0].cpu().numpy(), "py": p1[1].cpu().numpy(), "pz": p1[2].cpu().numpy(), "e": p1[3].cpu().numpy()}
    mu2d = {"px": p2[0].cpu().numpy(), "py": p2[1].cpu().numpy(), "pz": p2[2].cpu().numpy(), "e": p2[3].cpu().numpy()}
    k1, k2 = kin_from_muons(mu1d), kin_from_muons(mu2d)
    return {"pt1": k1["pt"], "eta1": k1["eta"], "phi1": k1["phi"],
            "pt2": k2["pt"], "eta2": k2["eta"], "phi2": k2["phi"], "m": m}


def anchors_from_pseudo(d, rng, sb=SB):
    abseta = 0.5 * (np.abs(d["eta1"]) + np.abs(d["eta2"]))
    apt = 0.5 * (d["pt1"] + d["pt2"])
    ie, ip = cell_of(abseta, apt)
    targets = {}
    for e in range(N_ETA):
        for p in range(N_PT):
            sel = (ie == e) & (ip == p)
            n = int(sel.sum())
            if n < 20_000:
                continue
            counts, _ = np.histogram(d["m"][sel], bins=EDGES)
            n_sig = int(counts[IN_WIN].sum())
            if n_sig < 20_000:
                continue
            bkg = n_sig / sb / IN_WIN.sum()
            counts = counts.astype(np.float64)
            counts[IN_WIN] += rng.poisson(bkg, size=int(IN_WIN.sum()))
            fd = fit_slice(counts, CENTERS, SPEC, "gauss", f"inj-{e}-{p}", pdg=M0)
            f = fd.get("fit")
            if not fd.get("usable") or not f:
                continue
            targets[(e, p)] = {"sigma": float(f["sigma"]), "mu": float(f["mu"]),
                               "yield": float(f["yield_events"]),
                               "n_window": float(fd["n_window"]),
                               "bkg": float(np.median(np.r_[counts[:20], counts[-20:]]))}
    return targets


def train_response(d, targets, device, steps, seed, n_pairs):
    truth = truth_from_pairs(d["pt1"], d["eta1"], d["phi1"], d["pt2"], d["eta2"], d["phi2"],
                             M0, device)
    model = NeuralResponse(n_components=2, sig_hi=(0.06, 0.01, 0.01),
                           scale_ladder=(1.0, 1.5)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(0.06)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    torch.manual_seed(seed); np.random.seed(seed)
    rng = np.random.default_rng(seed)
    tmap = {e * N_PT + p: v for (e, p), v in targets.items()}
    best = (1e9, None); best_step = 0; hist = []
    for step in range(1, steps + 1):
        model.train(); opt.zero_grad(set_to_none=True)
        # fresh bootstrap of the truth pool each step
        if truth.n > n_pairs:
            take = rng.integers(0, truth.n, size=n_pairs)
            tm = type("T", (), {})()
            tm.mass = M0; tm.n = n_pairs
            for tag in ("1", "2"):
                for col in ("pt", "eta", "phi"):
                    setattr(tm, f"{col}{tag}", getattr(truth, f"{col}{tag}")[take])
            tm.q = {"1": truth.q["1"][take], "2": truth.q["2"][take]}
        else:
            tm = truth
        m, flat, resid = sample_bins_v2(model, tm)
        total = torch.zeros((), device=device); used = 0
        for b, tgt in tmap.items():
            sel = flat == b
            if int(sel.sum()) < 1500:
                continue
            s_, mu = soft_core_sigma(m[sel], M0)
            total = total + (torch.log(s_ / tgt["sigma"])) ** 2
            total = total + ((mu - tgt["mu"]) / MU_ERR) ** 2
            for comps in resid:
                for comp, lim in zip(comps, (0.020, 0.002, 0.002)):
                    excess = (comp[sel].mean().abs() - lim).clamp_min(0.0)
                    total = total + W_MEAN * excess * excess
            used += 1
        if used == 0:
            raise RuntimeError("no bins in injection training")
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step(); sched.step()
        f = float(total.detach())
        hist.append({"step": step, "loss": f, "bins": used})
        if f < best[0]:
            best = (f, {k: v.clone() for k, v in model.state_dict().items()}); best_step = step
        if step % 100 == 0:
            print(f"    step {step:4d} loss={f:.5f} bins={used}", flush=True)
    model.load_state_dict(best[1]); model.eval()
    return model, truth, {"best_step": best_step, "best_loss": float(best[0]), "history": hist}


def learned_scales(model, truth, device, max_events=100_000):
    n = min(truth.n, max_events)
    idx = torch.arange(n, device=device)
    with torch.no_grad():
        w, mu, L = model.params(truth.pt1[idx].clamp_min(1e-3).log(),
                                truth.eta1[idx], truth.q["1"][idx])
        diag = torch.diagonal(L, dim1=-2, dim2=-1)[:, 0, :] / model.scale_ladder[0]
    return {"a_core_median": float(diag[:, 0].median()),
            "b_core_median": float(diag[:, 1].median()),
            "c_core_median": float(diag[:, 2].median()),
            "a_injected_median": float(torch.sqrt(torch.as_tensor(A0 ** 2)
                + (B_SLOPE * truth.pt1[idx]) ** 2).median())}


def closure(model, truth, targets, rng, n_sim=120_000):
    rows = []
    with torch.no_grad():
        for (e, p), tgt in targets.items():
            abseta = 0.5 * (truth.eta1.abs() + truth.eta2.abs())
            apt = 0.5 * (truth.pt1 + truth.pt2)
            idx = torch.nonzero((abseta >= ETA[e]) & (abseta < ETA[e + 1])
                                & (apt >= PT[p]) & (apt < PT[p + 1]), as_tuple=False).flatten()
            if idx.numel() < 500:
                continue
            take = idx[torch.randint(0, idx.numel(), (n_sim,), device=idx.device)]
            abc1, abc2, _ = model.sample_pair(
                truth.pt1[take].clamp_min(1e-3).log(), truth.eta1[take], truth.q["1"][take],
                truth.pt2[take].clamp_min(1e-3).log(), truth.eta2[take], truth.q["2"][take])
            p1 = reco_fourvec(truth.pt1[take], truth.eta1[take], truth.phi1[take],
                              abc1[:, 0], abc1[:, 1], abc1[:, 2])
            p2 = reco_fourvec(truth.pt2[take], truth.eta2[take], truth.phi2[take],
                              abc2[:, 0], abc2[:, 1], abc2[:, 2])
            ms = dimuon_mass(*p1, *p2).cpu().numpy()
            hs, _ = np.histogram(ms, bins=EDGES)
            signal = tgt["yield"]
            bkg = tgt["bkg"]
            hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
            fs = fit_slice(hs, CENTERS, SPEC, "gauss", f"sim-{e}-{p}", pdg=M0)
            f = fs.get("fit")
            if not f:
                continue
            rows.append({"ieta": e, "ipt": p, "sigma_target_MeV": tgt["sigma"] * 1000,
                         "sigma_sim_MeV": f["sigma"] * 1000,
                         "ratio": float(f["sigma"] / tgt["sigma"]),
                         "dev": float(abs(f["sigma"] / tgt["sigma"] - 1.0))})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sigmas", nargs="+", type=float, default=[1e-4, 3e-4, 1e-3])
    ap.add_argument("--steps", type=int, default=700)
    ap.add_argument("--n-pairs", type=int, default=200_000)
    ap.add_argument("--n-data", type=int, default=1_200_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/injection_chain.json",
                    help="output JSON; seed0 uses the default, replicates pass a new path")
    args = ap.parse_args()
    if args.quick:
        args.steps = 5; args.n_pairs = 20_000; args.n_data = 120_000
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device={device}")
    kin = load_kinematics(2.55, 3.60, cap=args.n_data, split="all")
    print(f"observed pairs: {kin['pt1'].size:,}")
    truth0 = truth_from_pairs(kin["pt1"], kin["eta1"], kin["phi1"],
                              kin["pt2"], kin["eta2"], kin["phi2"], M0, "cpu")
    out = {"injected": {"a0": A0, "b_slope": B_SLOPE, "sigma_eta": SIGMA_ETA, "sb": SB},
           "n_data": int(kin["pt1"].size), "runs": []}
    for sigma_phi in args.sigmas:
        t0 = time.time()
        rng = np.random.default_rng(args.seed + 17)
        d = inject(truth0, sigma_phi, rng)
        targets = anchors_from_pseudo(d, rng)
        print(f"\nsigma_phi injected {sigma_phi:.1e}: {len(targets)} usable anchors")
        if len(targets) < 6:
            print("  too few anchors; skip"); continue
        model, truth, tr = train_response(d, targets, device, args.steps, args.seed, args.n_pairs)
        scales = learned_scales(model, truth, device)
        rows = closure(model, truth, targets, rng)
        npass = sum(1 for r in rows if r["dev"] <= 0.10)
        rep = {"sigma_phi_injected": sigma_phi,
               "injected_core": {"a0": A0, "b_slope": B_SLOPE,
                                  "sigma_eta": SIGMA_ETA, "sigma_phi": sigma_phi},
               "n_anchors": len(targets), "training": tr,
               "learned_core": scales,
               "closure": {"n": len(rows), "n_pass": npass,
                            "median_ratio": float(np.median([r["ratio"] for r in rows])) if rows else None,
                            "rows": rows},
               "wall_s": time.time() - t0}
        out["runs"].append(rep)
        print(f"  learned core: a={scales['a_core_median']:.3e} "
              f"(inj {scales['a_injected_median']:.3e}), "
              f"b={scales['b_core_median']:.3e} (inj {SIGMA_ETA:.1e}), "
              f"c={scales['c_core_median']:.3e} (inj {sigma_phi:.1e})")
        print(f"  closure: {npass}/{len(rows)} pass, median ratio "
              f"{np.median([r['ratio'] for r in rows]) if rows else float('nan'):.4f}")
    path = Path(args.out)
    if not path.is_absolute():
        path = ROOT / path
    path.parent.mkdir(parents=True, exist_ok=True)
    out["seed"] = args.seed
    path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(f"\nwrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())