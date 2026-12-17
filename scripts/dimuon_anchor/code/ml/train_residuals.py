"""A3: per-cell residuals of the delivered model and the 5-parameter family.

The training estimator is reproduced exactly:
  - truth: fit_anchors_v2.TruthMixture('jpsi', 200000, seed=1000)
  - response: fit_anchors_v2.sample_bins_v2 (the function used in training)
  - width: soft_core_sigma(m, M0), default win_frac=0.03
  - bins: reco abseta = 0.5(|eta1|+|eta2|), apt = 0.5(pt1+pt2),
    ETA_EDGES / PT_EDGES
  - loss per bin: (log(sigma_sim/sigma_anchor))^2
                  + ((mu_sim-mu_anchor)/0.045)^2, summed over 12 bins.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\dimuon_anchor\code")))

from ml.fastsim import FastSimulator
from ml.fit_anchors_v2 import (ETA_EDGES, N_PT, PT_EDGES, TruthMixture, sample_bins_v2)
from ml.analytic_jacobian import M0
from ml.neural_response import soft_core_sigma

OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "train_residuals_v26.json"
SUMMARY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "anchoring" / "summary.json"
CKPT_MEANLIM = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_meanlim.pt"
CKPT_HISTORY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "neural_response_v26_history.pt"
N_PAIRS = 200_000
TORCH_SEED = 20261105
MU_ERR = 0.045
F_TAIL = 0.06
TAIL_K = 1.5
M_MU2 = 0.1056583755 ** 2

TRAIN12 = [(ie, ip) for ie in range(4) for ip in (1, 2, 3)]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def anchors() -> dict:
    d = json.loads(SUMMARY.read_text(encoding="utf-8"))
    out = {}
    for s in d["regions"]["jpsi"]["slices"]:
        if not s.get("usable"):
            continue
        ie = int(s.get("ieta", -1))
        ip = int(s.get("ipt", -1))
        if ie < 0 or ip < 0:
            # summary stores abseta/apt only in some versions
            ie = int(np.clip(np.searchsorted(ETA_EDGES, 0.5 * sum(s["abseta"]),
                                             side="right") - 1, 0, 3))
            ip = int(np.clip(np.searchsorted(PT_EDGES, 0.5 * sum(s["apt"]),
                                             side="right") - 1, 0, 4))
        out[(ie, ip)] = {
            "sigma": float(s["fit"]["sigma"]),
            "sigma_err": float(s["fit"]["sigma_err"]),
            "mu": float(s["fit"]["mu"]),
            "n_window": int(s["n_window"]),
        }
    return out


def binned(eta1, eta2, pt1, pt2):
    abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
    apt = 0.5 * (pt1 + pt2)
    ie = np.clip(np.searchsorted(ETA_EDGES, abseta, side="right") - 1, 0, 3)
    ip = np.clip(np.searchsorted(PT_EDGES, apt, side="right") - 1, 0, N_PT - 1)
    return ie * N_PT + ip


def widths(m, flat, anchor):
    m = m.detach().cpu().numpy() if hasattr(m, "detach") else np.asarray(m)
    flat = flat.detach().cpu().numpy() if hasattr(flat, "detach") else np.asarray(flat)
    rows = []
    for ie, ip in TRAIN12:
        b = ie * N_PT + ip
        sel = flat == b
        n = int(sel.sum())
        if n < 1500:
            raise RuntimeError(f"cell {ie},{ip}: only {n} simulated pairs")
        s, mu = soft_core_sigma(torch.as_tensor(m[sel], dtype=torch.float32), M0)
        a = anchor[(ie, ip)]
        ratio = float(s) / a["sigma"]
        rel = ratio - 1.0
        pull = rel / (a["sigma_err"] / a["sigma"])
        rows.append({
            "ieta": ie, "ipt": ip, "n_sim": n,
            "sigma_model_MeV": float(s) * 1000.0,
            "sigma_anchor_MeV": a["sigma"] * 1000.0,
            "sigma_err_MeV": a["sigma_err"] * 1000.0,
            "mu_model_GeV": float(mu),
            "mu_anchor_GeV": a["mu"],
            "ratio": ratio,
            "ratio_minus_one_pct": rel * 100.0,
            "pull": pull,
            "width_term": float(np.log(ratio) ** 2),
            "peak_term": float(((float(mu) - a["mu"]) / MU_ERR) ** 2),
        })
    return rows


def summarize(rows):
    rel = np.array([abs(r["ratio_minus_one_pct"]) for r in rows])
    pull = np.array([abs(r["pull"]) for r in rows])
    return {
        "median_abs_ratio_minus_one_pct": float(np.median(rel)),
        "max_abs_ratio_minus_one_pct": float(np.max(rel)),
        "median_abs_pull": float(np.median(pull)),
        "max_abs_pull": float(np.max(pull)),
        "width_sum": float(sum(r["width_term"] for r in rows)),
        "peak_sum": float(sum(r["peak_term"] for r in rows)),
        "total": float(sum(r["width_term"] + r["peak_term"] for r in rows)),
    }


def network_rows(ckpt: Path, tm: TruthMixture, anchor: dict, seed: int):
    sim = FastSimulator(ckpt, device="cpu", seed=seed)
    torch.manual_seed(seed)
    with torch.no_grad():
        m, flat, _ = sample_bins_v2(sim.model, tm)
    rows = widths(m, flat, anchor)
    return sim.ckpt_sha256, sim.arch, rows


def family_rows(tm: TruthMixture, anchor: dict, bin_mode: str = "truth",
                seed: int = 20261105):
    d = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "rochester_baseline.json").read_text(encoding="utf-8"))
    p = d["params"]
    a0 = float(p["a0"]); slope = float(p["eta_slope"])
    b = float(p["b_per_GeV"]); s_e = float(p["sigma_eta"]); s_p = float(p["sigma_phi"])
    rng = np.random.default_rng(seed)
    pt1, eta1, phi1 = tm.pt1.numpy(), tm.eta1.numpy(), tm.phi1.numpy()
    pt2, eta2, phi2 = tm.pt2.numpy(), tm.eta2.numpy(), tm.phi2.numpy()
    out = []
    for pt, eta, phi in ((pt1, eta1, phi1), (pt2, eta2, phi2)):
        sig = np.sqrt((a0 * (1.0 + slope * eta * eta)) ** 2 + (b * pt) ** 2)
        core = rng.normal(0.0, 1.0, size=pt.size)
        tail = rng.normal(0.0, 1.0, size=pt.size)
        pick = rng.random(pt.size) < F_TAIL
        eps = np.where(pick, TAIL_K * sig * tail, sig * core)
        out.append((pt * (1.0 + eps),
                    eta + rng.normal(0.0, s_e, size=pt.size),
                    phi + rng.normal(0.0, s_p, size=pt.size)))
    (p1r, e1r, f1r), (p2r, e2r, f2r) = out
    px1 = p1r * np.cos(f1r); py1 = p1r * np.sin(f1r); pz1 = p1r * np.sinh(e1r)
    px2 = p2r * np.cos(f2r); py2 = p2r * np.sin(f2r); pz2 = p2r * np.sinh(e2r)
    E1 = np.sqrt(px1 ** 2 + py1 ** 2 + pz1 ** 2 + M_MU2)
    E2 = np.sqrt(px2 ** 2 + py2 ** 2 + pz2 ** 2 + M_MU2)
    m2 = (E1 + E2) ** 2 - (px1 + px2) ** 2 - (py1 + py2) ** 2 - (pz1 + pz2) ** 2
    m = np.sqrt(np.clip(m2, 1e-8, None))
    if bin_mode == "truth":
        flat = binned(eta1, eta2, pt1, pt2)
    elif bin_mode == "reco":
        flat = binned(e1r, e2r, p1r, p2r)
    else:
        raise ValueError(bin_mode)
    rows = widths(m, flat, anchor)
    return rows, {"seed": seed, "bin_mode": bin_mode, "params": p,
                  "f_tail": F_TAIL, "tail_k": TAIL_K}


def main() -> int:
    anchor = anchors()
    missing = [b for b in TRAIN12 if b not in anchor]
    if missing:
        raise SystemExit(f"missing training anchors: {missing}")
    tm = TruthMixture("jpsi", N_PAIRS, seed=1000, device="cpu")
    print(f"truth: n={tm.n} mass_dev={tm.truth_mass_dev:.3e}")

    sha_ml, arch_ml, rows_ml = network_rows(CKPT_MEANLIM, tm, anchor, TORCH_SEED)
    sha_h, arch_h, rows_h = network_rows(CKPT_HISTORY, tm, anchor, TORCH_SEED)
    rows_f, fam_meta = family_rows(tm, anchor, bin_mode="truth")
    rows_fr, fam_meta_reco = family_rows(tm, anchor, bin_mode="reco")

    d_hist = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fit_history_v26_history.json").read_text(encoding="utf-8"))
    d_rep = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fit_report_v26_history.json").read_text(encoding="utf-8"))
    d_rep_ml = json.loads((Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / "fit_report_v26_meanlim.json").read_text(encoding="utf-8"))
    best_loss = float(d_hist["best_train_loss"])
    rep_w = sum(float(np.log(r["sigma_sim"] / r["sigma_meas"]) ** 2) for r in d_rep["per_bin"])
    rep_p = sum(float(((r["mu_sim"] - r["mu_meas"]) / MU_ERR) ** 2) for r in d_rep["per_bin"])
    total_h = summarize(rows_h)["total"]
    total_ml = summarize(rows_ml)["total"]

    # No separate step-700 checkpoint is written by fit_anchors_v2.py: it loads the
    # best state and saves a single file.  List the files that could be one.
    candidates = sorted(p.name for p in (Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml").glob("*.pt")
                        if "700" in p.name or "v26" in p.name)
    step700 = [n for n in candidates if "700" in n]

    out = {
        "task": "A3 per-cell residuals and early stopping",
        "meta": {
            "checkpoint_meanlim": str(CKPT_MEANLIM.relative_to(ROOT)),
            "checkpoint_meanlim_sha256": sha_ml,
            "checkpoint_history": str(CKPT_HISTORY.relative_to(ROOT)),
            "checkpoint_history_sha256": sha_h,
            "arch_meanlim": arch_ml,
            "arch_history": arch_h,
            "truth_source": "fit_anchors_v2.TruthMixture('jpsi', 200000, seed=1000)",
            "truth_n": tm.n,
            "truth_mass_dev_GeV": tm.truth_mass_dev,
            "n_pairs": N_PAIRS,
            "width_estimator": "soft_core_sigma(torch.float32, M0), win_frac=0.03",
            "response": "fit_anchors_v2.sample_bins_v2(model, tm); the training sampling function",
            "bins": "reco 0.5(|eta1|+|eta2|) and 0.5(pt1+pt2); ETA_EDGES/PT_EDGES",
            "torch_seed": TORCH_SEED,
            "train12": [list(b) for b in TRAIN12],
            "family_rng_seed": fam_meta["seed"],
            "mu_err_GeV": MU_ERR,
        },
        "network_meanlim": {
            "cells": rows_ml,
            "summary": summarize(rows_ml),
        },
        "network_history_630": {
            "cells": rows_h,
            "summary": summarize(rows_h),
        },
        "family_5p": {
            "bins": "truth kinematics (the convention used by rochester_baseline.py)",
            "cells": rows_f,
            "summary": summarize(rows_f),
            "params": fam_meta["params"],
            "f_tail": fam_meta["f_tail"],
            "tail_k": fam_meta["tail_k"],
        },
        "family_5p_reco_bins": {
            "bins": "reco kinematics (same binning as the network evaluation)",
            "cells": rows_fr,
            "summary": summarize(rows_fr),
            "params": fam_meta_reco["params"],
            "f_tail": fam_meta_reco["f_tail"],
            "tail_k": fam_meta_reco["tail_k"],
        },
        "loss_decomposition": {
            "definition": "sum over 12 cells of log(sigma_sim/sigma_anchor)^2 + ((mu_sim-mu_anchor)/0.045)^2",
            "history_630_direct": {
                "width_sum": summarize(rows_h)["width_sum"],
                "peak_sum": summarize(rows_h)["peak_sum"],
                "total": total_h,
                "best_train_loss_archived": best_loss,
                "relative_difference": float(total_h / best_loss - 1.0),
                "within_20pct": bool(abs(total_h / best_loss - 1.0) <= 0.20),
            },
            "meanlim_direct": {
                "width_sum": summarize(rows_ml)["width_sum"],
                "peak_sum": summarize(rows_ml)["peak_sum"],
                "total": total_ml,
                "final_loss_archived": float(d_rep_ml["final_loss"]),
                "relative_difference": float(total_ml / d_rep_ml["final_loss"] - 1.0),
            },
            "archived_report_history": {
                "width_sum": rep_w,
                "peak_sum": rep_p,
                "total": rep_w + rep_p,
                "final_loss_archived": float(d_rep["final_loss"]),
                "note": "re-evaluated on a different random draw than the training step; not the step-630 training loss",
            },
        },
        "step700_checkpoint": {
            "found": bool(step700),
            "files": step700,
            "candidates": candidates,
            "save_logic": "fit_anchors_v2.py loads the best state and writes one checkpoint at the end; no per-step 700 file",
            "action": "none: no 700-step checkpoint on disk; did not retrain",
        },
    }
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if OUT.exists():
        raise SystemExit(f"{OUT} exists; refusing to overwrite (append-only)")
    OUT.write_text(json.dumps(out, indent=1), encoding="utf-8")

    print(json.dumps({
        "out": str(OUT),
        "meanlim": out["network_meanlim"]["summary"],
        "history630": out["network_history_630"]["summary"],
        "family_truth_bins": out["family_5p"]["summary"],
        "family_reco_bins": out["family_5p_reco_bins"]["summary"],
        "loss": out["loss_decomposition"],
        "step700": out["step700_checkpoint"]["found"],
    }, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
