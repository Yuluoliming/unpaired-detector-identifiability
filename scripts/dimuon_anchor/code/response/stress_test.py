"""Capability stress test: can the model family express (a,b,c) CORRELATIONS and
CHARGE FLIPS?

WHY THIS IS NEEDED
------------------
The project's synthetic detector (otus_core/detector.py) produces exactly ZERO
cross-correlation between a,b,c (independent Gaussian noises, only a per-event
common-mode in a) and exactly ZERO charge flips (q_reco == q_true always).  So a
diagnostic on the project detector can never prove that the model family *can*
represent correlations or flips -- it only shows it can represent "nothing".

This script therefore injects a KNOWN correlated + charge-flipping response:
    e = (a/scale_a, b/scale_b, c/scale_c);   e' = M e ;  a'=scale_a e'_1 ...
    P(q_reco != q_true | x) = 0.02 + 0.03 * sigmoid((log pt - 3))
and trains the SAME MDN family on 150k such synthetic pairs.  Recovery of the
injected correlation matrix and flip probability is the capability evidence.

THIS STRESS RESPONSE IS FABRICATED FOR CAPABILITY TESTING ONLY.  It is NOT the
project detector and NOT anchored on data.  Never quote its numbers as physics.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

CODE_ROOT = Path(__file__).resolve().parents[1]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from otus_core.detector import DetectorConfig
from response.data import TruthSpec, make_pairs
from response.model import ModelConfig, ResponseModel

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response" / "stress"
MIX = np.array([[1.00, 0.45, 0.20],
                [0.20, 1.00, 0.35],
                [0.10, 0.20, 1.00]])
SA, SB, SC = 2.0e-2, 3.0e-4, 4.0e-4


def make_stress_pairs(n=150_000, seed=4242):
    det = DetectorConfig()
    base = make_pairs(det, TruthSpec(), n, seed=seed)
    pt = base["pt"]
    e = np.stack([base["a"] / SA, base["b"] / SB, base["c"] / SC], axis=1)
    e = e @ MIX.T
    a = e[:, 0] * SA
    b = e[:, 1] * SB
    c = (e[:, 2] * SC + np.pi) % (2 * np.pi) - np.pi
    logit = 0.02 + 0.03 / (1.0 + np.exp(-(np.log(pt) - 3.0)))
    flip = (np.random.default_rng(seed + 1).random(n) < logit).astype(np.float32)
    return dict(pt=pt, eta=base["eta"], q=base["q"], a=a, b=b, c=c,
                flip=flip, logit_true=logit), base


def main() -> int:
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    pairs, _base = make_stress_pairs()
    n = pairs["pt"].size
    rng = np.random.default_rng(11)
    perm = rng.permutation(n)
    n_val = max(1000, int(0.1 * n))
    iv, it = perm[:n_val], perm[n_val:]

    def x_of(idx):
        return torch.tensor(np.stack([pairs["pt"][idx], pairs["eta"][idx], pairs["q"][idx]], 1),
                            dtype=torch.float32)

    def r_of(idx):
        return torch.tensor(np.stack([pairs["a"][idx], pairs["b"][idx], pairs["c"][idx]], 1),
                            dtype=torch.float32)

    xt, rt = x_of(it), r_of(it)
    fl = torch.tensor(pairs["flip"][it])
    xv, rv, flv = x_of(iv), r_of(iv), torch.tensor(pairs["flip"][iv])
    logpt = np.log(pairs["pt"][it])
    xnorm = {"mu_logpt": float(logpt.mean()), "sd_logpt": float(logpt.std()),
             "mu_eta": float(pairs["eta"][it].mean()), "sd_eta": float(pairs["eta"][it].std())}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(0)
    model = ResponseModel(ModelConfig(family="mdn_gauss", n_components=10), xnorm).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=14, eta_min=4e-5)
    gen = torch.Generator().manual_seed(1)
    for ep in range(14):
        model.train()
        order = torch.randperm(xt.shape[0], generator=gen)
        for s in range(0, xt.shape[0], 4096):
            b = order[s:s + 4096]
            opt.zero_grad(set_to_none=True)
            nll = -model.log_prob_resid(rt[b].to(device), xt[b].to(device)).mean()
            logits = model.flip_head(model._xemb(xt[b].to(device))).squeeze(-1)
            loss = nll + F.binary_cross_entropy_with_logits(logits, fl[b].to(device))
            loss.backward()
            opt.step()
        sched.step()
    model.eval()
    train_s = time.time() - t0

    # ---- recovery ---------------------------------------------------------- #
    x = np.stack([pairs["pt"], pairs["eta"], pairs["q"]], 1)
    r = np.stack([pairs["a"], pairs["b"], pairs["c"]], 1)
    with torch.no_grad():
        rs = model.sample_resid(torch.tensor(x, dtype=torch.float32).to(device), n=1)[0].cpu().numpy()
        p_flip = torch.sigmoid(model.flip_head(model._xemb(
            torch.tensor(x, dtype=torch.float32).to(device))).squeeze(-1)).cpu().numpy()
    u = model.conditional_pit(r[: n_val], x[: n_val])

    def corr(a_, b_):
        a_ = a_ - a_.mean(); b_ = b_ - b_.mean()
        return float((a_ * b_).sum() / np.sqrt((a_ * a_).sum() * (b_ * b_).sum()))

    names = ["a", "b", "c"]
    corr_data = [[corr(r[:, i], r[:, j]) for j in range(3)] for i in range(3)]
    corr_model = [[corr(rs[:, i], rs[:, j]) for j in range(3)] for i in range(3)]
    corr_err = 1.0 / np.sqrt(r.size)
    corr_pull = [[(corr_model[i][j] - corr_data[i][j]) / corr_err for j in range(3)]
                 for i in range(3)]
    from scipy import stats as st
    pit = {names[k]: {"ks_uniform": float(st.kstest(u[:, k], "uniform").statistic),
                      "mean": float(u[:, k].mean())} for k in range(3)}
    flip_mean = float(np.mean(p_flip))
    flip_true = float(np.mean(pairs["logit_true"]))
    res = {
        "honesty": "FABRICATED stress response for capability testing only; NOT the project detector, NOT anchored",
        "injected_mix_matrix": MIX.tolist(),
        "corr_data": corr_data, "corr_model": corr_model, "corr_diff": [[corr_model[i][j] - corr_data[i][j] for j in range(3)] for i in range(3)],
        "corr_pull_sigma": corr_pull, "corr_stat_err": float(corr_err),
        "max_abs_corr_diff": float(np.max(np.abs(np.array(corr_model) - np.array(corr_data)))),
        "flip": {"mean_p_flip_model": flip_mean, "mean_p_flip_injected": flip_true,
                 "abs_diff": abs(flip_mean - flip_true),
                 "pt_dependence_model": [float(np.mean(p_flip[(np.log(pairs['pt']) > c) & (np.log(pairs['pt']) < c + 0.5)]))
                                         for c in (1.2, 2.0, 2.8, 3.6)]},
        "pit_ks_vs_uniform": pit,
        "train_s": train_s, "n_pairs": int(n), "device": device,
    }
    (OUT / "stress.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
    print(json.dumps(res, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
