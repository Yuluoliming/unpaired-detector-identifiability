"""Retrain the neural response against the EVALUATION functional (review item 1).

WHY
---
The delivered loss compares a model-side soft-core width with the anchor's
Gaussian-fit width (code/ml/shape_objective.py -> code/ml/fit_anchors_v2.py:417),
while every closure/benchmark number fits a Gaussian + quadratic background to
the simulated mass histogram (code/ml/validate_perbin.py:fit_peak).  Training and
evaluation therefore use two different functionals of two different data objects.

This script removes the width estimator from training entirely (option A of the
task): for each of the 12 delivered training cells (ieta 0-3 x ipt 1-3) the
model's mass distribution is compared with the SAME stored data histogram that
the anchor fit used, through a differentiable binned likelihood.  The mass
assignment is a linear (CDF) soft binning, so the likelihood is differentiable
in the sampled muon momenta.  Evaluation then applies fit_peak to the simulated
histogram exactly as before -- training never sees a width estimator.

TARGET CONSTRUCTION
-------------------
  d_b      stored J/psi histogram counts for the cell (0.5 MeV bins)
  mu,sigma anchor Gaussian fit for that cell (results/anchoring/summary.json)
  b_b      quadratic background fitted to the sidebands 3.5 < |m-mu|/sigma < 9
           (counts-weighted, clipped at 0)
  s_b      max(d_b - b_b, 0), restricted to |m-mu| <= 7 sigma, rebinned to 2 MeV
  p_data   s_b / sum(s_b)
The background is taken from the sidebands, NOT from fit_peak: fit_peak's
quadratic absorbs the non-Gaussian shoulder of the peak (measured ~1.3-1.7x
higher at the peak), which is signal the model must reproduce.

LOSS
----
  L = sum_cells  -sum_b p_data[b] * log p_model[b]
i.e. the multinomial (shape) likelihood implied by Poisson counts with a fixed
background; each cell carries equal weight.  p_model is the model's per-cell
normalised mass histogram, so the loss contains no width, no fit and no
residual moment.

Run:
  python code/ml/same_estimator_retrain.py --stage all --steps 1200 --n-pairs 1000000
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml import validate_hist as vh  # noqa: E402
from ml.fit_anchors_v2 import TruthMixture, sample_bins_v2, N_PT  # noqa: E402
from ml.neural_response import NeuralResponse, soft_core_sigma  # noqa: E402
from ml.validate_perbin import fit_peak  # noqa: E402

OUTDIR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "same_estimator_retrain"
OUTJSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "same_estimator_retrain.json"
ANCHOR = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "baseline_benchmark.json"
HIST_VALIDATION = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "v26_meanlim" / "hist_validation.json"
V26 = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"

TRAIN_CELLS = [(ie, ip) for ie in range(4) for ip in range(1, 4)]  # 12 cells
TOL = 0.10
BIN_FACTOR = 4          # 0.5 MeV stored bins -> 2 MeV likelihood bins
SB_LO, SB_HI = 3.5, 9.0  # sideband fit range in units of the anchor sigma
TGT_HALF = 7.0          # likelihood window in units of the anchor sigma


# --------------------------------------------------------------------------- #
def clean(o):
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.floating, float)):
        v = float(o)
        return v if math.isfinite(v) else None
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    return o


def dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(clean(obj), indent=1, allow_nan=False)
    path.write_text(text, encoding="utf-8")
    json.loads(path.read_text(encoding="utf-8"))  # the delivery gate


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def anchor_cells(region: str = "jpsi") -> dict:
    summary = json.loads(ANCHOR.read_text(encoding="utf-8"))
    out = {}
    for s in summary["regions"][region]["slices"]:
        if not s.get("usable"):
            continue
        ie = int(np.clip(np.searchsorted(
            vh.ETA_EDGES, 0.5 * (s["abseta"][0] + s["abseta"][1]), side="right") - 1, 0, 3))
        ip = int(np.clip(np.searchsorted(
            vh.PT_EDGES, 0.5 * (s["apt"][0] + s["apt"][1]), side="right") - 1, 0, 4))
        out[(ie, ip)] = {"mu": float(s["fit"]["mu"]), "sigma": float(s["fit"]["sigma"]),
                         "yield": float(s["fit"]["yield_events"]),
                         "n_window": int(s["n_window"]),
                         "bkg_per_bin": float(s["sideband"]["bkg_per_bin"])}
    return out


def sideband_bkg(d, centers, mu, sigma, lo=SB_LO, hi=SB_HI):
    x = centers - mu
    m = (np.abs(x) >= lo * sigma) & (np.abs(x) <= hi * sigma) & (d > 5)
    if int(m.sum()) < 8:
        return None, None
    w = 1.0 / np.sqrt(d[m] + 1.0)
    coef = np.polyfit(x[m], d[m], 2, w=w)
    return np.clip(np.polyval(coef, x), 0.0, None), coef


def build_targets(bin_factor=BIN_FACTOR, sb_hi=SB_HI):
    hz = np.load(vh.HISTS)
    h = hz["h_jpsi"]
    edges = hz["m_edges_jpsi"].astype(np.float64)
    centers = 0.5 * (edges[:-1] + edges[1:])
    cells = anchor_cells("jpsi")
    nb_fine = centers.size
    nb = nb_fine // bin_factor
    e_lo = edges[0]
    d_bin = (edges[-1] - edges[0]) / nb  # 2 MeV
    tgt = {}
    for (ie, ip) in TRAIN_CELLS:
        info = cells[(ie, ip)]
        mu, sig = info["mu"], info["sigma"]
        d = h[:, ie, ip].astype(np.float64)
        bkg, coef = sideband_bkg(d, centers, mu, sig, hi=sb_hi)
        if bkg is None:
            raise RuntimeError(f"cell {(ie, ip)}: sideband fit failed")
        x = centers - mu
        keep = np.abs(x) <= TGT_HALF * sig
        sig_counts = np.clip(d - bkg, 0.0, None) * keep
        s4 = sig_counts.reshape(nb, bin_factor).sum(1)
        d4 = d.reshape(nb, bin_factor).sum(1)
        b4 = bkg.reshape(nb, bin_factor).sum(1)
        p = s4 / max(s4.sum(), 1.0)
        tgt[(ie, ip)] = {
            "p_data": torch.as_tensor(p, dtype=torch.float32),
            "edges": (e_lo, d_bin, nb),
            "mu": mu, "sigma": sig,
            "s_sum": float(s4.sum()), "d_sum": float(d4.sum()),
            "bkg_sum": float(b4.sum()),
            "bkg_at_peak": float(np.interp(mu, centers, bkg)),
            "n_kept_bins": int(keep.sum()),
            "target_entropy": float(-(p[p > 0] * np.log(p[p > 0])).sum()),
            "coef": None if coef is None else [float(c) for c in coef],
        }
    return tgt, dict(e_lo=e_lo, d_bin=d_bin, nb=nb, bin_factor=bin_factor)


def soft_hist(m, flat, spec, n_cells, W=1):
    """Differentiable per-cell mass histogram.  Returns (n_cells, nb)."""
    e_lo, d_bin, nb = spec["e_lo"], spec["d_bin"], spec["nb"]
    x = (m - e_lo) / d_bin
    i0 = torch.floor(x)
    frac = x - i0
    ci = torch.full_like(flat, -1, dtype=torch.int64)
    for idx, (ie, ip) in enumerate(TRAIN_CELLS):
        ci = torch.where(flat == ie * N_PT + ip, torch.full_like(flat, idx), ci)
    buf = torch.zeros(n_cells * nb, dtype=torch.float32, device=m.device)
    base = ci * nb
    for k in range(-W + 1, W + 1):
        idx = i0 + k
        w = (1.0 - (frac - k).abs() / W).clamp_min(0.0) / W
        ok = (ci >= 0) & (idx >= 0) & (idx < nb)
        buf.index_add_(0, (base + idx)[ok].long(), w[ok])
    return buf.view(n_cells, nb)


# --------------------------------------------------------------------------- #
def train(args, tgt, spec):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    import ml.fit_anchors_v2 as f2
    f2.KIN_CAP = args.kin_cap
    t0 = time.time()
    tm = TruthMixture("jpsi", args.n_pairs, seed=1000, device=device)
    t_truth = time.time() - t0
    model = NeuralResponse(n_components=3, hidden=96, n_layers=3,
                           sig_hi=(0.06, 0.35, 0.35),
                           scale_ladder=(1.0, 1.5, 2.0)).to(device)
    with torch.no_grad():
        model.f_tail_max.fill_(args.ftail)
    if args.init:
        raw = torch.load(args.init, map_location=device)
        state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        model.load_state_dict(state, strict=False)
        print(f"warm start from {args.init}")
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    opt = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.steps)

    p_data = torch.stack([tgt[c]["p_data"] for c in TRAIN_CELLS]).to(device)
    p_data = p_data / p_data.sum(1, keepdim=True)
    history = []
    best = (1e9, None)
    best_step = 0
    for step in range(1, args.steps + 1):
        model.train()
        opt.zero_grad(set_to_none=True)
        m, flat, _ = sample_bins_v2(model, tm)
        hist = soft_hist(m, flat, spec, len(TRAIN_CELLS))
        p = hist / hist.sum(1, keepdim=True).clamp_min(1e-6)
        loss = -(p_data * torch.log(p + 1e-9)).sum()
        if not torch.isfinite(loss):
            print(f"non-finite loss at step {step}; abort")
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        sched.step()
        f = float(loss.detach())
        if f < best[0]:
            best = (f, {k: v.clone() for k, v in model.state_dict().items()})
            best_step = step
        if step == 1 or step % 10 == 0:
            history.append({"step": step, "loss": f, "lr": float(sched.get_last_lr()[0])})
        if step == 1 or step % 100 == 0:
            print(f"  step {step:4d} loss={f:.5f} best={best[0]:.5f} "
                  f"t={time.time()-t0:.0f}s", flush=True)
    wall = time.time() - t0
    model.load_state_dict(best[1])
    model.eval()
    ckpt = OUTDIR / f"neural_response_{args.tag}.pt"
    OUTDIR.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(),
                "arch": {"n_components": model.k, "hidden": model.hidden,
                         "n_layers": 3, "sig_hi": [0.06, 0.35, 0.35],
                         "scale_ladder": [1.0, 1.5, 2.0],
                         "f_tail_max": float(model.f_tail_max),
                         "init": args.init},
                "training": {"loss": "multinomial binned likelihood vs stored data hist",
                             "cells": TRAIN_CELLS, "steps": args.steps,
                             "best_step": best_step, "best_loss": best[0],
                             "n_pairs": args.n_pairs, "kin_cap": args.kin_cap,
                             "seed": args.seed}},
               ckpt)
    peak = (torch.cuda.max_memory_allocated() / 1e6) if device == "cuda" else None
    return {"device": device, "gpu_peak_MB": peak,
            "s_per_step": wall / max(1, args.steps),
            "checkpoint": str(ckpt), "sha256": sha256(ckpt),
            "best_step": best_step, "best_loss": best[0], "wall_s": wall,
            "truth_load_s": t_truth, "truth_mass_dev": tm.truth_mass_dev,
            "n_pairs": args.n_pairs, "kin_cap": args.kin_cap, "steps": args.steps,
            "lr": args.lr, "seed": args.seed, "ftail": args.ftail,
            "init": args.init or None, "history": history}


# --------------------------------------------------------------------------- #
def soft_width(mass, m0):
    t = torch.as_tensor(np.asarray(mass, dtype=np.float64), dtype=torch.float32)
    return float(soft_core_sigma(t, float(m0))[0])


def eval_ckpt(ckpt, n_resample, tag):
    """Same protocol as code/ml/rerun_same_estimator.py: per cell, fit_peak on
    data and on the simulated histogram normalised to the data signal+bkg."""
    sim = vh.FastSimulator(ckpt, device="cpu", seed=vh.SIM_SEED)
    hz = np.load(vh.HISTS)
    rng = np.random.default_rng(vh.RNG_SEED)
    rows = {}
    t0 = time.time()
    for region in ("jpsi", "psi2s", "ups1s"):
        h = hz[f"h_{region}"]
        edges = hz[f"m_edges_{region}"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        m0 = vh.RESONANCES[region].mass
        fit_w = vh.ANCHOR_FIT[region]
        kin = vh.load_kinematics(float(edges[0]), float(edges[-1]), vh.KIN_LOAD_CAP)
        abseta = 0.5 * (np.abs(kin["eta1"]) + np.abs(kin["eta2"]))
        apt = 0.5 * (kin["pt1"] + kin["pt2"])
        for ie in range(len(vh.ETA_EDGES) - 1):
            for ip in range(len(vh.PT_EDGES) - 1):
                hd = h[:, ie, ip].astype(np.float64)
                if hd.sum() < vh.MIN_DATA:
                    continue
                idx = np.flatnonzero((abseta >= vh.ETA_EDGES[ie])
                                     & (abseta < vh.ETA_EDGES[ie + 1])
                                     & (apt >= vh.PT_EDGES[ip])
                                     & (apt < vh.PT_EDGES[ip + 1]))
                if idx.size < 200:
                    continue
                fd = fit_peak(hd, centers, *fit_w, m0)
                if fd is None:
                    rows[(region, ie, ip)] = {"gated": "data fit failed"}
                    continue
                r = vh.simulate_slice(sim, kin, idx, m0, n_resample, rng)
                mass_sim = np.asarray(r["m"], dtype=np.float64)
                hs = np.histogram(mass_sim, bins=edges)[0].astype(np.float64)
                nb = hd.size
                kk = max(3, int(0.15 * nb))
                bkg = float(np.median(np.r_[hd[:kk], hd[-kk:]]))
                signal = fd["A"] * fd["sigma"] * np.sqrt(2 * np.pi) / fd["binw"]
                hs = hs * (signal / max(hs.sum(), 1.0)) + bkg
                fs = fit_peak(hs, centers, *fit_w, m0)
                rows[(region, ie, ip)] = {
                    "n_data": int(hd.sum()), "n_kin": int(idx.size),
                    "sigma_data_fit_MeV": float(fd["sigma"] * 1000),
                    "sigma_sim_fit_MeV": None if fs is None else float(fs["sigma"] * 1000),
                    "sigma_sim_soft_MeV": float(soft_width(mass_sim, m0) * 1000),
                    "ratio_fit_fit": None if fs is None else float(fs["sigma"] / fd["sigma"]),
                    "ratio_soft_fit": float(soft_width(mass_sim, m0) / fd["sigma"]),
                }
        print(f"  [{tag}] {region}: {sum(1 for k in rows if k[0]==region)} cells "
              f"t={time.time()-t0:.0f}s", flush=True)
    return rows


def summarize(vals):
    vals = [v for v in vals if v is not None]
    if not vals:
        return {"n": 0, "n_pass": 0, "median_abs_log": None, "mean_log_sq": None}
    p = [abs(v - 1.0) <= TOL for v in vals]
    lr = [abs(math.log(v)) for v in vals]
    return {"n": len(vals), "n_pass": int(sum(p)),
            "pass_fraction": float(np.mean(p)),
            "median_abs_log": float(np.median(lr)),
            "mean_log_sq": float(np.mean(np.square(lr)))}


# --------------------------------------------------------------------------- #
def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", choices=("targets", "train", "eval", "all"),
                    default="all")
    ap.add_argument("--steps", type=int, default=1200)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--n-pairs", type=int, default=1_000_000)
    ap.add_argument("--kin-cap", type=int, default=4_000_000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ftail", type=float, default=0.12)
    ap.add_argument("--init", default="")
    ap.add_argument("--tag", default="same_estimator_v1")
    ap.add_argument("--n-resample", type=int, default=vh.N_RESAMPLE)
    ap.add_argument("--skip-v26", action="store_true")
    ap.add_argument("--reuse-training", action="store_true",
                    help="with --stage eval: keep the training block of an existing JSON")
    args = ap.parse_args()

    report = {"script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/same_estimator_retrain.py",
              "generated_utc": __import__("datetime").datetime.now(
                  __import__("datetime").timezone.utc).isoformat(timespec="seconds"),
              "purpose": ("review item 1: retrain so that the training target is the "
                          "same data object the evaluation fits (stored per-cell mass "
                          "histogram) and no width estimator appears in the loss"),
              "torch": torch.__version__, "numpy": np.__version__,
              "train_cells": TRAIN_CELLS,
              "loss": ("multinomial binned likelihood -sum p_data log p_model, "
                       "linear (CDF) soft binning, 2 MeV bins, per-cell equal weight"),
              "target_window": f"|m-mu| <= {TGT_HALF} sigma",
              "sideband": f"{SB_LO} < |m-mu|/sigma < {SB_HI}"}

    tgt, spec = build_targets()

    # background-window sensitivity diagnostic (7 vs 9 sigma sideband)
    diag = []
    for (ie, ip) in TRAIN_CELLS:
        info = anchor_cells("jpsi")[(ie, ip)]
        hz = np.load(vh.HISTS)
        h = hz["h_jpsi"]
        edges = hz["m_edges_jpsi"]
        centers = 0.5 * (edges[:-1] + edges[1:])
        d = h[:, ie, ip].astype(np.float64)
        b7, _ = sideband_bkg(d, centers, info["mu"], info["sigma"], hi=7.0)
        b9, _ = sideband_bkg(d, centers, info["mu"], info["sigma"], hi=9.0)
        diag.append({"ieta": ie, "ipt": ip,
                     "sigma_MeV": info["sigma"] * 1000,
                     "bkg_at_peak_7sig": None if b7 is None else float(np.interp(info["mu"], centers, b7)),
                     "bkg_at_peak_9sig": None if b9 is None else float(np.interp(info["mu"], centers, b9)),
                     "peak_counts_per_bin": float(d.max())})
    report["background_window_check"] = diag
    report["targets"] = {
        "bin_factor": spec["bin_factor"], "bin_width_MeV": spec["d_bin"] * 1000,
        "n_bins": spec["nb"],
        "per_cell": [{"ieta": ie, "ipt": ip,
                      "sigma_MeV": tgt[(ie, ip)]["sigma"] * 1000,
                      "mu": tgt[(ie, ip)]["mu"],
                      "signal_counts": tgt[(ie, ip)]["s_sum"],
                      "window_counts": tgt[(ie, ip)]["d_sum"],
                      "bkg_at_peak_per_bin": tgt[(ie, ip)]["bkg_at_peak"],
                      "n_bins_kept": tgt[(ie, ip)]["n_kept_bins"]}
                     for (ie, ip) in TRAIN_CELLS]}

    if args.stage == "targets":
        print(json.dumps(report["background_window_check"], indent=1)[:4000])
        print("targets:", [(c, round(tgt[c]["s_sum"])) for c in TRAIN_CELLS])
        return 0

    if args.stage in ("train", "all"):
        tr = train(args, tgt, spec)
        floor = float(sum(tgt[c]["target_entropy"] for c in TRAIN_CELLS))
        tr["loss_floor_entropy"] = floor
        tr["kl_excess_at_best"] = tr["best_loss"] - floor
        tr["kl_excess_per_cell"] = (tr["best_loss"] - floor) / len(TRAIN_CELLS)
        tr["loss_at_step1"] = tr["history"][0]["loss"] if tr["history"] else None
        tr["note"] = ("cross-entropy against the stored data histogram; at "
                      "p_model == p_data the loss equals the data entropy sum over the "
                      "12 cells, so kl_excess_at_best is the remaining shape mismatch "
                      "in nats")
        report["training"] = tr
        print(f"trained {args.tag}: best {tr['best_loss']:.5f} @ {tr['best_step']} "
              f"wall {tr['wall_s']:.0f}s")

    if args.stage == "eval" and args.reuse_training and OUTJSON.exists():
        prev = json.loads(OUTJSON.read_text(encoding="utf-8"))
        for k in ("training", "targets", "background_window_check"):
            if k in prev:
                report[k] = prev[k]

    if args.stage in ("eval", "all"):
        new_ckpt = OUTDIR / f"neural_response_{args.tag}.pt"
        if not new_ckpt.exists():
            raise SystemExit(f"missing {new_ckpt}; run --stage train first")
        report.setdefault("training", {})["checkpoint"] = str(new_ckpt)
        report.setdefault("training", {})["sha256"] = sha256(new_ckpt)
        print("evaluating new checkpoint ...")
        new_rows = eval_ckpt(new_ckpt, args.n_resample, "new")
        old_rows = {} if args.skip_v26 else eval_ckpt(V26, args.n_resample, "v26")

        # anchor sigmas for all regions
        anchor_sigma = {}
        for region in ("jpsi", "psi2s", "ups1s"):
            for (ie, ip), v in anchor_cells(region).items():
                anchor_sigma[(region, ie, ip)] = v["sigma"]

        def rows_to_list(rows, label):
            out = []
            for k, v in sorted(rows.items()):
                if "gated" in v:
                    out.append({"region": k[0], "ieta": k[1], "ipt": k[2],
                                "gated": v["gated"]})
                    continue
                e = {"region": k[0], "ieta": k[1], "ipt": k[2], **v}
                a = anchor_sigma.get(k)
                e["anchor_sigma_MeV"] = None if a is None else a * 1000
                e["ratio_fit_anchor"] = (None if (a is None or v["sigma_sim_fit_MeV"] is None)
                                         else v["sigma_sim_fit_MeV"] / (a * 1000))
                e["ratio_soft_anchor"] = (None if a is None
                                          else v["sigma_sim_soft_MeV"] / (a * 1000))
                out.append(e)
            return out

        report["eval"] = {"n_resample": args.n_resample,
                          "sim_seed": vh.SIM_SEED, "rng_seed": vh.RNG_SEED,
                          "protocol": "validate_hist.simulate_slice + fit_peak (Gaussian+quadratic), same as rerun_same_estimator.py",
                          "new": rows_to_list(new_rows, "new"),
                          "v26": rows_to_list(old_rows, "v26")}

        # 12 training cells: before/after
        tr_rows = []
        for (ie, ip) in TRAIN_CELLS:
            k = ("jpsi", ie, ip)
            a = anchor_sigma.get(k)
            n = new_rows.get(k, {})
            o = old_rows.get(k, {})
            tr_rows.append({
                "ieta": ie, "ipt": ip,
                "anchor_sigma_MeV": None if a is None else a * 1000,
                "v26_fit_MeV": o.get("sigma_sim_fit_MeV"),
                "new_fit_MeV": n.get("sigma_sim_fit_MeV"),
                "v26_fit_over_anchor": (None if (a is None or o.get("sigma_sim_fit_MeV") is None)
                                        else o["sigma_sim_fit_MeV"] / (a * 1000)),
                "new_fit_over_anchor": (None if (a is None or n.get("sigma_sim_fit_MeV") is None)
                                        else n["sigma_sim_fit_MeV"] / (a * 1000)),
                "v26_soft_over_anchor": (None if (a is None or o.get("sigma_sim_soft_MeV") is None)
                                         else o["sigma_sim_soft_MeV"] / (a * 1000)),
                "new_soft_over_anchor": (None if (a is None or n.get("sigma_sim_soft_MeV") is None)
                                         else n["sigma_sim_soft_MeV"] / (a * 1000)),
                "v26_fit_over_datafit": o.get("ratio_fit_fit"),
                "new_fit_over_datafit": n.get("ratio_fit_fit"),
                "anchor_yield_events": None if a is None else anchor_cells("jpsi")[(ie, ip)]["yield"],
                "data_fit_MeV": n.get("sigma_data_fit_MeV"),
            })
        report["train12"] = tr_rows

        # ---- held-out benchmark, metric defined as in
        # results/ml/benchmark_seed_robustness.json ----
        bench = json.loads(BENCH.read_text(encoding="utf-8"))
        hist = json.loads(HIST_VALIDATION.read_text(encoding="utf-8"))
        hist_sigma = {}
        for region, blk in hist["regions"].items():
            for x in blk.get("rows", []):
                if x.get("sigma_data_MeV"):
                    hist_sigma[(region, int(x["ieta"]), int(x["ipt"]))] = float(x["sigma_data_MeV"])
        fam_src = bench["cells"]["roch-full"]
        net_src = bench["cells"]["neural"]
        cell_ids = {r: [(int(e["ieta"]), int(e["ipt"])) for e in net_src[r]]
                    for r in ("jpsi", "psi2s", "ups1s")}
        OOS = ("psi2s", "ups1s")

        def agg(rows):
            rows = [r for r in rows if r.get("log_ratio") is not None]
            if not rows:
                return {"n": 0, "n_pass": 0, "pass_fraction": None,
                        "median_abs_log": None, "mean_log_sq": None, "cells": []}
            lr = [abs(r["log_ratio"]) for r in rows]
            pf = [bool(r["pass"]) for r in rows]
            return {"n": len(rows), "n_pass": int(sum(pf)),
                    "pass_fraction": float(np.mean(pf)),
                    "median_abs_log": float(np.median(lr)),
                    "mean_log_sq": float(np.mean(np.square(lr))),
                    "cells": [f"{r['region']}:{r['ieta']},{r['ipt']}" for r in rows]}

        def new_rows_for(metric):
            fit, oos = [], []
            for region in ("jpsi",) + OOS:
                for (ie, ip) in cell_ids[region]:
                    k = (region, ie, ip)
                    ds = hist_sigma.get(k)
                    n = new_rows.get(k, {})
                    w = (n.get("sigma_sim_fit_MeV") if metric == "fit"
                         else n.get("sigma_sim_soft_MeV"))
                    row = {"region": region, "ieta": ie, "ipt": ip}
                    if ds is None or w is None:
                        row["log_ratio"] = None
                    else:
                        ratio = w / ds
                        row.update(ratio=ratio, log_ratio=math.log(ratio),
                                   pass_abs=(abs(ratio - 1.0) <= TOL))
                        row["pass"] = row["pass_abs"]
                    (fit if region == "jpsi" else oos).append(row)
            return fit, oos

        def stored_rows(src):
            fit, oos = [], []
            for region in ("jpsi",) + OOS:
                for e in src.get(region, []):
                    al = e.get("abs_log_ratio")
                    row = {"region": region, "ieta": int(e["ieta"]),
                           "ipt": int(e["ipt"]),
                           "log_ratio": None if al is None else float(al),
                           "abs_log_ratio": al, "pass": bool(e.get("pass")),
                           "note": "stored row: log_ratio is |log ratio|"}
                    (fit if region == "jpsi" else oos).append(row)
            return fit, oos

        def refit_rows(rows, key):
            fit, oos = [], []
            for region in ("jpsi",) + OOS:
                for (ie, ip) in cell_ids[region]:
                    k = (region, ie, ip)
                    v = rows.get(k, {})
                    ratio = (v.get("ratio_fit_fit") if key == "fit"
                             else v.get("ratio_soft_fit"))
                    row = {"region": region, "ieta": ie, "ipt": ip}
                    if ratio is None:
                        row["log_ratio"] = None
                    else:
                        row["ratio"] = ratio
                        row["log_ratio"] = math.log(ratio)
                        row["pass"] = abs(ratio - 1.0) <= TOL
                    (fit if region == "jpsi" else oos).append(row)
            return fit, oos

        table = {}
        for name, src in (("family_stored", fam_src), ("network_old_stored", net_src)):
            f, o = stored_rows(src)
            table[name] = {"in_sample_14jpsi": agg(f), "out_of_sample_20": agg(o)}
        for metric, name in (("fit", "network_new_fit"), ("soft", "network_new_soft")):
            f, o = new_rows_for(metric)
            table[name] = {"in_sample_14jpsi": agg(f), "out_of_sample_20": agg(o),
                           "cells_detail": f + o}
        for key, name in (("fit", "v26_refit_fit"), ("soft", "v26_refit_soft")):
            f, o = refit_rows(old_rows, key)
            table[name] = {"in_sample_14jpsi": agg(f), "out_of_sample_20": agg(o)}

        report["benchmark"] = {
            "definition": (
                "ratio = width_sim / sigma_data(MeV), sigma_data from fit_peak on the "
                "stored data histogram (results/ml/v26_meanlim/hist_validation.json); "
                "pass = |ratio-1| <= 0.10; mean_log_sq = mean((log ratio)^2); the 20 "
                "out-of-sample cells are psi2s + ups1s of baseline_benchmark.json "
                "cells.neural; the 14 in-sample cells are the jpsi ones."),
            "estimator": (
                "network_new_fit and v26_refit_fit apply fit_peak (Gaussian + quadratic "
                "background) to the simulated histogram, i.e. the evaluation functional; "
                "the new checkpoint was trained WITHOUT any width estimator (binned "
                "likelihood only)."),
            "cells": {r: [f"{ie},{ip}" for (ie, ip) in cell_ids[r]]
                      for r in ("jpsi", "psi2s", "ups1s")},
            "table": table,
            "summary": {k: v for k, v in {
                "family_soft_oos_n_pass": table["family_stored"]["out_of_sample_20"]["n_pass"],
                "family_soft_oos_mean_log_sq": table["family_stored"]["out_of_sample_20"]["mean_log_sq"],
                "network_old_fit_oos_n_pass": table["network_old_stored"]["out_of_sample_20"]["n_pass"],
                "network_old_fit_oos_mean_log_sq": table["network_old_stored"]["out_of_sample_20"]["mean_log_sq"],
                "network_new_fit_oos_n_pass": table["network_new_fit"]["out_of_sample_20"]["n_pass"],
                "network_new_fit_oos_mean_log_sq": table["network_new_fit"]["out_of_sample_20"]["mean_log_sq"],
                "network_new_soft_oos_n_pass": table["network_new_soft"]["out_of_sample_20"]["n_pass"],
                "network_new_soft_oos_mean_log_sq": table["network_new_soft"]["out_of_sample_20"]["mean_log_sq"],
                "v26_refit_fit_oos_n_pass": table["v26_refit_fit"]["out_of_sample_20"]["n_pass"],
                "v26_refit_fit_oos_mean_log_sq": table["v26_refit_fit"]["out_of_sample_20"]["mean_log_sq"],
            }.items()}
        }

    dump(OUTJSON, report)
    print(f"\nwrote {OUTJSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
