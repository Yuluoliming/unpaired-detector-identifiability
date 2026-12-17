# -*- coding: utf-8 -*-
"""The pass fraction "both muons have a global track" as a function of the pair's kinematics, measured on data
(probe; GPU for the small network; data only).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Why.  Ziqing 2026-12-03: for the J/psi and the psi(2S), move each muon's phi to the decay point and drop the pairs that
cannot be moved.  ds_rule.py: "cannot be moved" is, to 5 pairs in 1.97 million, "a muon has no global track" (the
open-data files store the impact parameter of the global track only).  14.3% of the J/psi pairs are dropped, and not
at random: the two muons bend in opposite senses, and when the pair bends TOWARDS each other (D < 0) the two tracks
cross near the muon chambers, the chamber tracks overlap, and one muon is left without a global track
(ds_explore.py: pass fraction 0.1 to 0.6 where the tracks cross, 0.97 elsewhere).  The model's pairs have no such
loss.  The model's counterpart of the drop is a weight: the probability, measured on data, that a pair of the same
kinematics passes.

The map.  eps(x), x = (D, 1/pT+, 1/pT-, eta+, eta-), D = phi(mu-) - phi(mu+) wrapped to (-pi, pi], stored directions.
    R (why these five)  the two tracks are fixed by (pT, eta, phi) of each muon; the absolute phi of the pair drops
       out for a detector that is uniform in phi on average (checked below: closure against phi, which is not an
       input).  eta enters signed: the rows of the fit are signed in eta.
    R (why a network)  the edge of the loss is steep (0.5 to 0.97 within 0.04 rad of D) and moves with pT at a rate
       that differs between barrel and endcap (ds_explore.py: D + A s with A about 3 and about 1); a table with fixed
       bins blurs it.  A table is kept as the cross-check (same training pairs).
    Network: fully connected, SiLU, logistic loss (the maximum-likelihood estimate of a probability), AdamW, cosine
       schedule.  Size and number of epochs: the candidate with the lowest deviance on the validation part of the
       training half (CANDIDATES below); within a candidate, the best epoch on the same validation part.
Samples (J/psi: softer muon >= 8 GeV, harder >= 13 GeV; stored mass):
    training  event index even, peak core |m - 3.0969| < 0.060 GeV (purity: the background is about 6% there; the
              side bands are tested below, not used); of these every fifth event (index // 2 divisible by 5) is the
              validation part.
    test      event index odd.
    other resonances  psi(2S) and Upsilon(1S), wide windows of dc_origin.RES: never used for the map.
Pass = both muons have a stored impact parameter inside the guards (|dxy| < 50 cm, 0 < error < 10 cm; ds_rule.py: the
guards touch 5 pairs).  Nearly parallel pairs pass (they are kept, unmoved).

Written before any run of this script, the smoke included (2026-12-03; probability).  "obs - pred" is the observed
pass fraction of a bin minus the mean of the map over the bin's pairs.
  KP1 (known answer)  planted map: labels drawn from a known function of the same steepness on the real pairs; the
       same procedure recovers it on the test half: mean |eps - p0| below 0.01.
  KP2 (known answer)  the fitted map reproduces the pass fraction of its own training pairs to 0.002.
  PP1 (0.70)  test half, core: 20 equal-population bins of the predicted value: largest |obs - pred| below 0.010.
  PP2 (0.60)  test half, core: bins with at least 5,000 pairs of D, s, |d_eta|, eta+, eta-, pair pT and the pT
              asymmetry: largest |obs - pred| below 0.015.
  PP3 (0.70)  test half, core: the network's deviance per pair is lower than the binned table's by at least 1%.
  PP4 (0.60)  variables that are not inputs, test half, core: 12 bins of phi(mu+): largest |obs - pred| below 0.02;
              the two run periods (2012B, 2012C): |obs - pred| below 0.01 each.
  PP5 (0.50)  the side bands, test half ([2.80, 2.93) and [3.27, 3.40) GeV): obs - pred between -0.05 and 0 in both
              (pairs that are not J/psi pass a little less often at the same kinematics: muons faked by hadrons are
              mostly found without a chamber track).
  PP6 (0.60)  psi(2S), wide window, all eta: predicted pass fraction within 0.015 of the observed one, and the
              predicted share of D > 0 among the passing pairs within 0.010 of the observed one.
  PP7 (0.50)  Upsilon(1S), wide window, all eta: predicted pass fraction within 0.020 of the observed one.
  PP8 (0.60)  support (cells of the binned table with at least 20 training pairs): fewer than 15% of the psi(2S)
              pairs and more than 50% of the Upsilon(1S) pairs lie outside it.

Changed after the smoke run (DS_SMOKE=1: 3 epochs, its own seed, one network 5-128-128-128-1; its numbers are not
used, but it did print closure numbers of the test half, so the test half is not strictly unseen any more; the
psi(2S), the Upsilon(1S) and the fit's own rows remain independent).  The predictions above stand as first written.
  1. The pass fraction has structure in eta finer than 0.6 (observed 0.89 at |eta| 1.2-1.5, 0.70 at 1.5-1.8, in both
     endcaps).  The inputs are rescaled so that the scales of the structure are of order one (D / 0.1, eta / 0.5), a
     larger candidate is added, and the cross-check table takes the pair's mean |eta| in steps of 0.3 (it had the
     two muons' |eta| in steps of 0.6).  The planted map of KP1 got an eta feature of the same kind:
         g = exp(-((|eta_mean| - 1.65) / 0.15)^2 / 2)
         p0 = [0.97 - (0.6 + 0.3 g) exp(-((D + 2 s) / 0.05)^2 / 2) exp(-(d_eta / 0.1)^2 / 2)] x [1 - 0.2 g]
  2. Pairs in the side bands pass less often than pairs of the same kinematics at the peak (the smoke: by 0.05 to
     0.07).  Two things follow.  (a) The comparison with the psi(2S), whose wide window is half background, is also
     made on the signal alone: core minus two side bands of half the core's width each, placed symmetrically,
         S[f] = sum over |m - m0| < 0.06 of f  -  sum over 0.17 <= |m - m0| < 0.23 of f,
     observed = S[pass] / S[1], predicted = S[eps] / S[1].  No prediction is attached to these numbers.
     (b) A control map is trained on the wide window (2.95-3.25, twice the background share of the core); the two
     maps are compared, and ds_apply.py runs the fit with both.
usage: python -B ds_pass.py -> ds_pass.json, ds_pass_net.pt, ds_pass_net_wide.pt, ds_pass_binned.npz
       (DS_SMOKE=1: 3 epochs, one candidate, own files)
"""
import json
import math
import os
import sys
import time

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROBES = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(PROBES, "2026-12-03_displaced_charmonium"))
sys.stdout.reconfigure(encoding="utf-8")
import dc_origin as O  # noqa: E402

SMOKE = os.environ.get("DS_SMOKE", "") == "1"
TAG = "_smoke" if SMOKE else ""
DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED = 20261601 if not SMOKE else 880101
CANDIDATES = ((128, 3, 3),) if SMOKE else ((128, 3, 60), (256, 4, 150))      # (width, hidden layers, epochs)
CORE = 0.060
BAND = (0.17, 0.23)
XS = (0.1, 0.085, 0.03, 0.5)                        # scales of the inputs: D / 0.1, (1/pT - 0.085) / 0.03, eta / 0.5
E_DE = np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45, 1e9])
NC, NS, ND, DS, DD = 8, 7, 80, 0.03, 0.02           # binned table: mean |eta| in steps of 0.3, s in steps of 0.03, D in steps of 0.02 from -0.8
MIN_CELL, MIN_SUPPORT = 30, 20


# ------------------------------------------------------------------------------------------------ pairs
def pairs(raw, cfg, lo, hi):
    """Pairs of one resonance with stored mass in [lo, hi): charge-ordered kinematics, the pass flag, bookkeeping."""
    m = raw["m"]
    keep = (m >= lo) & (m < hi)
    if cfg["steps"]:
        keep &= (np.minimum(raw["pt1"], raw["pt2"]) >= 8.0) & (np.maximum(raw["pt1"], raw["pt2"]) >= 13.0)
    g = lambda k: raw[k][keep].astype(np.float64)
    pt1, pt2, e1, e2, f1, f2, q1 = g("pt1"), g("pt2"), g("eta1"), g("eta2"), g("phi1"), g("phi2"), g("q1")
    r1, r2, s1, s2 = g("dxy1"), g("dxy2"), g("dxyErr1"), g("dxyErr2")
    pos1 = q1 > 0
    d = {"m": g("m"), "ptp": np.where(pos1, pt1, pt2), "ptn": np.where(pos1, pt2, pt1), "ep": np.where(pos1, e1, e2), "en": np.where(pos1, e2, e1),
         "fp": np.where(pos1, f1, f2), "fn": np.where(pos1, f2, f1), "entry": raw["entry"][keep].astype(np.int64), "run": raw["run"][keep].astype(np.int64)}
    d["D"] = (d["fn"] - d["fp"] + math.pi) % (2.0 * math.pi) - math.pi
    d["ok"] = (np.abs(r1) < 50.0) & (np.abs(r2) < 50.0) & (s1 > 0) & (s1 < 10.0) & (s2 > 0) & (s2 < 10.0)
    return d


def features(D, ptp, ptn, ep, en, scales=XS):
    return np.stack([D / scales[0], (1.0 / ptp - scales[1]) / scales[2], (1.0 / ptn - scales[1]) / scales[2], ep / scales[3], en / scales[3]], axis=1).astype(np.float32)


def feat(d):
    return features(d["D"], d["ptp"], d["ptn"], d["ep"], d["en"])


def take(d, sel):
    return {k: v[sel] for k, v in d.items()}


# ------------------------------------------------------------------------------------------------ the network
def make(width, layers):
    L, mods, n = torch.nn.Linear, [], 5
    for _ in range(layers):
        mods += [L(n, width), torch.nn.SiLU()]
        n = width
    return torch.nn.Sequential(*mods, L(n, 1))


def predict(net, X):
    out = np.empty(X.shape[0], dtype=np.float64)
    net.eval()
    with torch.no_grad():
        for a in range(0, X.shape[0], 500_000):
            out[a:a + 500_000] = torch.sigmoid(net(torch.as_tensor(X[a:a + 500_000], device=DEV))[:, 0]).double().cpu().numpy()
    return out


def load_net(path):
    """A stored map -> (network on DEV, input scales)."""
    z = torch.load(path, map_location="cpu")
    net = make(z["width"], z["layers"]).to(DEV)
    net.load_state_dict(z["state"])
    net.eval()
    return net, tuple(z["input_scales"])


def dev_pp(p, y):
    """Deviance per pair, -2 mean log likelihood."""
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return float(-2.0 * np.mean(np.where(y, np.log(p), np.log1p(-p))))


def train(X, y, Xv, yv, seed, width, layers, epochs, log, tag):
    torch.manual_seed(seed)
    net = make(width, layers).to(DEV)
    Xt, yt = torch.as_tensor(X, device=DEV), torch.as_tensor(y.astype(np.float32), device=DEV)
    n, batch = X.shape[0], 4096
    steps = epochs * math.ceil(n / batch)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)
    gen = torch.Generator(device=DEV).manual_seed(seed)
    lossf = torch.nn.BCEWithLogitsLoss()
    best, hist, t0 = (float("inf"), None, -1), [], time.time()
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(n, device=DEV, generator=gen)
        for a in range(0, n, batch):
            idx = perm[a:a + batch]
            loss = lossf(net(Xt[idx])[:, 0], yt[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            sched.step()
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            dv = dev_pp(predict(net, Xv), yv)
            hist.append([ep + 1, dv])
            if dv < best[0]:
                best = (dv, {k: v.detach().clone() for k, v in net.state_dict().items()}, ep + 1)
    net.load_state_dict(best[1])
    log("   %-8s %d x %d, %3d epochs: validation deviance per pair %.5f at epoch %d   (%.0f s)" % (tag, width, layers, epochs, best[0], best[2], time.time() - t0))
    return net, {"width": width, "layers": layers, "epochs": epochs, "history": hist, "epoch_chosen": best[2], "validation_deviance_per_pair": best[0]}


def fit_map(X, y, Xv, yv, seed, log, tag):
    """Every candidate; the one with the lowest validation deviance is kept."""
    runs, best = [], None
    for k, (width, layers, epochs) in enumerate(CANDIDATES):
        net, h = train(X, y, Xv, yv, seed + 10 * k, width, layers, epochs, log, tag)
        runs.append(h)
        if best is None or h["validation_deviance_per_pair"] < best[1]["validation_deviance_per_pair"]:
            best = (net, h)
    return best[0], dict(best[1], candidates=runs)


def save_net(net, h, path):
    torch.save({"state": {k: v.cpu() for k, v in net.state_dict().items()}, "width": h["width"], "layers": h["layers"], "input_scales": XS, "seed": SEED, "epoch_chosen": h["epoch_chosen"]}, path)


# ------------------------------------------------------------------------------------------------ the binned table
def cells(D, ptp, ptn, ep, en):
    c1 = np.minimum((np.abs(0.5 * (ep + en)) / 0.3).astype(np.int64), NC - 1)
    ie = np.digitize(np.abs(en - ep), E_DE) - 1
    js = np.clip(((1.0 / ptp + 1.0 / ptn) / DS).astype(np.int64), 0, NS - 1)
    iD = np.clip(((D + 0.5 * ND * DD) / DD).astype(np.int64), 0, ND - 1)
    c2 = (c1 * 7 + ie) * ND + iD
    return ((c1 * 7 + ie) * NS + js) * ND + iD, c2, c1


N3, N2, N1 = NC * 7 * NS * ND, NC * 7 * ND, NC


def binned_fit(d):
    c3, c2, c1 = cells(d["D"], d["ptp"], d["ptn"], d["ep"], d["en"])
    y = d["ok"].astype(np.float64)
    return {"n3": np.bincount(c3, minlength=N3).astype(np.float64), "k3": np.bincount(c3, weights=y, minlength=N3), "n2": np.bincount(c2, minlength=N2).astype(np.float64),
            "k2": np.bincount(c2, weights=y, minlength=N2), "n1": np.bincount(c1, minlength=N1).astype(np.float64), "k1": np.bincount(c1, weights=y, minlength=N1),
            "mean": np.array(y.mean())}


def binned_predict(T, D, ptp, ptn, ep, en):
    """The cell's pass fraction when it holds at least MIN_CELL training pairs, else the cell summed over s, else the
    eta class.  Second output: the pair lies in the support (its cell holds at least MIN_SUPPORT training pairs)."""
    c3, c2, c1 = cells(D, ptp, ptn, ep, en)
    with np.errstate(divide="ignore", invalid="ignore"):
        p3, p2, p1 = T["k3"] / T["n3"], T["k2"] / T["n2"], np.where(T["n1"] > 0, T["k1"] / np.maximum(T["n1"], 1.0), float(T["mean"]))
    out = np.where(T["n3"][c3] >= MIN_CELL, p3[c3], np.where(T["n2"][c2] >= MIN_CELL, p2[c2], p1[c1]))
    return out, T["n3"][c3] >= MIN_SUPPORT


# ------------------------------------------------------------------------------------------------ closure tables
def closure(pred, y, v, edges, min_pairs=5000):
    """Per bin of v: pairs, observed and predicted pass fraction; chi2 with the binomial variance of the prediction."""
    i = np.digitize(v, edges) - 1
    nb = len(edges) - 1
    good = (i >= 0) & (i < nb)
    n = np.bincount(i[good], minlength=nb).astype(np.float64)
    ko = np.bincount(i[good], weights=y[good].astype(np.float64), minlength=nb)
    kp = np.bincount(i[good], weights=pred[good], minlength=nb)
    var = np.bincount(i[good], weights=pred[good] * (1.0 - pred[good]), minlength=nb)
    big = n >= min_pairs
    with np.errstate(divide="ignore", invalid="ignore"):
        diff = np.where(n > 0, (ko - kp) / np.maximum(n, 1.0), 0.0)
        z = np.where(var > 0, (ko - kp) / np.sqrt(np.maximum(var, 1e-300)), 0.0)
    return {"edges": [float(e) for e in edges], "pairs": n.tolist(), "observed": np.where(n > 0, ko / np.maximum(n, 1.0), np.nan).tolist(), "predicted": np.where(n > 0, kp / np.maximum(n, 1.0), np.nan).tolist(),
            "largest_abs_difference": float(np.abs(diff[big]).max()) if big.any() else None, "chi2": float(np.sum(z[big] ** 2)), "bins_used": int(big.sum())}


def closure_set(pred, d, names):
    y = d["ok"]
    s = 1.0 / d["ptp"] + 1.0 / d["ptn"]
    px, py = d["ptp"] * np.cos(d["fp"]) + d["ptn"] * np.cos(d["fn"]), d["ptp"] * np.sin(d["fp"]) + d["ptn"] * np.sin(d["fn"])
    ptpair = np.hypot(px, py)
    V = {"D": (d["D"], np.concatenate([[-math.pi], np.arange(-0.36, 0.3601, 0.04), [math.pi]])), "s": (s, np.array([0.0, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21])),
         "abs_d_eta": (np.abs(d["en"] - d["ep"]), np.array([0.0, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 5.0])), "eta_plus": (d["ep"], np.linspace(-2.4, 2.4, 17)),
         "eta_minus": (d["en"], np.linspace(-2.4, 2.4, 17)), "pair_pt": (ptpair, np.array([0.0, 20.0, 22.0, 24.0, 26.0, 29.0, 33.0, 40.0, 55.0, 1e4])),
         "pt_asymmetry": ((d["ptp"] - d["ptn"]) / (d["ptp"] + d["ptn"]), np.linspace(-0.8, 0.8, 9)), "phi_plus": (d["fp"], np.linspace(-math.pi, math.pi, 13)),
         "period": ((d["run"] >= 197000).astype(np.float64), np.array([-0.5, 0.5, 1.5])), "eta_plus_fine": (d["ep"], np.linspace(-2.4, 2.4, 49))}
    return {k: closure(pred, y, *V[k], **({"min_pairs": 1000} if k == "eta_plus_fine" else {})) for k in names}


def summary(pred, d):
    y, pos = d["ok"], d["D"] > 0
    out = {}
    for region, sel in (("all_eta", np.ones(y.size, bool)), ("barrel", (np.abs(d["ep"]) < 1.2) & (np.abs(d["en"]) < 1.2))):
        if sel.sum() < 100:
            continue
        out[region] = {"pairs": int(sel.sum()), "observed": float(y[sel].mean()), "predicted": float(pred[sel].mean()),
                       "observed_D_negative": float(y[sel & ~pos].mean()), "predicted_D_negative": float(pred[sel & ~pos].mean()),
                       "observed_D_positive": float(y[sel & pos].mean()), "predicted_D_positive": float(pred[sel & pos].mean()),
                       "share_D_positive_all": float(pos[sel].mean()), "share_D_positive_passing_observed": float((y & pos & sel).sum() / max((y & sel).sum(), 1)),
                       "share_D_positive_passing_predicted": float(pred[sel & pos].sum() / pred[sel].sum())}
    return out


def signal_only(pred, d, m0, sel=None):
    """Core minus the two side bands (each half the core's width, symmetric): the pass fraction of the peak alone."""
    x = np.abs(d["m"] - m0)
    sgn = np.where(x < CORE, 1.0, np.where((x >= BAND[0]) & (x < BAND[1]), -1.0, 0.0))
    if sel is not None:
        sgn = sgn * sel
    out = {}
    for name, w in (("all", sgn), ("D_negative", sgn * (d["D"] < 0)), ("D_positive", sgn * (d["D"] > 0))):
        S1, So, Sp = float(w.sum()), float((w * d["ok"]).sum()), float((w * pred).sum())
        n_abs = float(np.abs(w).sum())
        vo = float((np.abs(w) * pred * (1.0 - pred)).sum())
        out[name] = {"signal_pairs": S1, "pairs_used": n_abs, "observed": So / S1, "predicted": Sp / S1, "difference": (So - Sp) / S1, "error": math.sqrt(vo) / S1}
    out["share_D_positive_passing_observed"] = float((sgn * d["ok"] * (d["D"] > 0)).sum() / (sgn * d["ok"]).sum())
    out["share_D_positive_passing_predicted"] = float((sgn * pred * (d["D"] > 0)).sum() / (sgn * pred).sum())
    keep = np.ones(x.size, bool) if sel is None else (sel > 0)
    out["background_share_of_the_core"] = float(((x >= BAND[0]) & (x < BAND[1]) & keep).sum() / max(((x < CORE) & keep).sum(), 1))
    return out


# ------------------------------------------------------------------------------------------------ main
def main():
    log = lambda s: print(s, flush=True)
    t0 = time.time()
    out = {"label": "probe, sandbox; data only", "smoke": SMOKE, "seed": SEED, "candidates": CANDIDATES, "input_scales": XS, "core_half_width_GeV": CORE, "bands_GeV": BAND}
    raw = {"charm": O.load("charm")}
    cj = O.RES["J/psi"]
    J = pairs(raw["charm"], cj, cj["read"][0], cj["read"][1])
    even = J["entry"] % 2 == 0
    core = np.abs(J["m"] - cj["m0"]) < CORE
    wide = (J["m"] >= cj["wide"][0]) & (J["m"] < cj["wide"][1])
    vpart = (J["entry"] // 2) % 5 == 0
    val, trn, tst = even & core & vpart, even & core & ~vpart, ~even
    Xj = feat(J)
    out["pairs"] = {"read_range": int(J["m"].size), "training": int(trn.sum()), "validation": int(val.sum()), "test": int(tst.sum()), "test_core": int((tst & core).sum()),
                    "pass_fraction_training": float(J["ok"][trn].mean()), "pass_fraction_test_core": float(J["ok"][tst & core].mean())}
    log("J/psi read range %d pairs ; training %d, validation %d, test %d (core %d) ; pass fraction training %.4f, test core %.4f"
        % (J["m"].size, trn.sum(), val.sum(), tst.sum(), (tst & core).sum(), J["ok"][trn].mean(), J["ok"][tst & core].mean()))
    tc = tst & core
    # ---- KP1: a planted map of the same steepness, with a feature in eta, is recovered by the same procedure
    s_all = 1.0 / J["ptp"] + 1.0 / J["ptn"]
    gg = np.exp(-0.5 * ((np.abs(0.5 * (J["ep"] + J["en"])) - 1.65) / 0.15) ** 2)
    p0 = (0.97 - (0.6 + 0.3 * gg) * np.exp(-0.5 * ((J["D"] + 2.0 * s_all) / 0.05) ** 2) * np.exp(-0.5 * ((J["en"] - J["ep"]) / 0.1) ** 2)) * (1.0 - 0.2 * gg)
    yp = np.random.default_rng(SEED + 7).random(J["m"].size) < p0
    netp, hp = fit_map(Xj[trn], yp[trn], Xj[val], yp[val], SEED + 1, log, "planted")
    pp = predict(netp, Xj[tc])
    err = np.abs(pp - p0[tc])
    out["KP1"] = {"mean_abs_error": float(err.mean()), "q99_abs_error": float(np.quantile(err, 0.99)), "floor_deviance_per_pair": dev_pp(p0[tc], yp[tc]),
                  "deviance_per_pair": dev_pp(pp, yp[tc]), "chosen": [hp["width"], hp["layers"], hp["epoch_chosen"]], "range_of_p0": [float(p0.min()), float(p0.max())], "pass": bool(err.mean() < 0.01)}
    log("KP1: planted map, test half: mean |eps - p0| %.4f, 99%% %.4f ; deviance per pair %.5f against the floor %.5f -> %s"
        % (err.mean(), np.quantile(err, 0.99), out["KP1"]["deviance_per_pair"], out["KP1"]["floor_deviance_per_pair"], out["KP1"]["pass"]))
    del netp
    # ---- the map, and the control map trained on the wide window
    net, h = fit_map(Xj[trn], J["ok"][trn], Xj[val], J["ok"][val], SEED, log, "map")
    out["training"] = h
    save_net(net, h, os.path.join(HERE, "ds_pass_net%s.pt" % TAG))
    pj = predict(net, Xj)
    kp2 = abs(float(pj[trn].mean()) - float(J["ok"][trn].mean()))
    out["KP2"] = {"abs_difference": kp2, "pass": bool(kp2 < 0.002)}
    log("KP2: map against its own training pairs: |difference of the pass fraction| %.5f -> %s" % (kp2, kp2 < 0.002))
    netw, hw = fit_map(Xj[even & wide & ~vpart], J["ok"][even & wide & ~vpart], Xj[even & wide & vpart], J["ok"][even & wide & vpart], SEED + 100, log, "wide")
    save_net(netw, hw, os.path.join(HERE, "ds_pass_net_wide%s.pt" % TAG))
    pw = predict(netw, Xj)
    dd = pw[tc] - pj[tc]
    out["control_map_wide_window"] = {"training": hw, "pairs_training": int((even & wide & ~vpart).sum()), "mean_difference_on_test_core": float(dd.mean()), "rms_difference": float(dd.std()),
                                      "q01_q99": [float(v) for v in np.quantile(dd, [0.01, 0.99])]}
    log("control map (wide window): on the test core, wide - core: mean %+.4f, rms %.4f, 1%% and 99%% %+.4f %+.4f" % (dd.mean(), dd.std(), *np.quantile(dd, [0.01, 0.99])))
    del netw
    # ---- the binned table, same training pairs (training + validation parts)
    T = binned_fit(take(J, trn | val))
    np.savez_compressed(os.path.join(HERE, "ds_pass_binned%s.npz" % TAG), **T)
    pb, sup = binned_predict(T, J["D"], J["ptp"], J["ptn"], J["ep"], J["en"])
    dt = take(J, tc)
    dev = {"no_model": dev_pp(np.full(tc.sum(), J["ok"][trn].mean()), J["ok"][tc]), "binned_table": dev_pp(pb[tc], J["ok"][tc]), "network": dev_pp(pj[tc], J["ok"][tc])}
    out["deviance_per_pair_test_core"] = dev
    out["outside_support_test_core"] = float(1.0 - sup[tc].mean())
    out["occupied_cells_of_the_table"] = {"cells": N3, "with_training_pairs": int((T["n3"] > 0).sum()), "with_at_least_30": int((T["n3"] >= MIN_CELL).sum())}
    log("test half, core: deviance per pair: no model %.5f ; binned table %.5f ; network %.5f ; outside the table's support %.4f" % (dev["no_model"], dev["binned_table"], dev["network"], 1.0 - sup[tc].mean()))
    # ---- closure on the test half
    q = np.quantile(pj[tc], np.linspace(0.0, 1.0, 21))
    q[0], q[-1] = -1.0, 2.0
    out["closure_by_prediction"] = closure(pj[tc], J["ok"][tc], pj[tc], np.unique(q))
    names = ("D", "s", "abs_d_eta", "eta_plus", "eta_minus", "pair_pt", "pt_asymmetry")
    out["closure_network"] = closure_set(pj[tc], dt, names + ("phi_plus", "period", "eta_plus_fine"))
    out["closure_binned_table"] = closure_set(pb[tc], dt, names + ("phi_plus", "period", "eta_plus_fine"))
    for k, v in out["closure_network"].items():
        log("   closure, network, %-13s: largest |obs - pred| %.4f, chi2 %.1f / %d bins   (binned table: %.4f, %.1f)"
            % (k, v["largest_abs_difference"], v["chi2"], v["bins_used"], out["closure_binned_table"][k]["largest_abs_difference"], out["closure_binned_table"][k]["chi2"]))
    log("   closure by predicted value: largest |obs - pred| %.4f, chi2 %.1f / %d bins" % (out["closure_by_prediction"]["largest_abs_difference"], out["closure_by_prediction"]["chi2"], out["closure_by_prediction"]["bins_used"]))
    # ---- slices of the stored mass, test half; and the peak alone
    sl = {}
    for name, (a, b) in (("low_band", (2.80, 2.93)), ("low_shoulder", (2.93, cj["m0"] - CORE)), ("core", (cj["m0"] - CORE, cj["m0"] + CORE)), ("high_shoulder", (cj["m0"] + CORE, 3.27)), ("high_band", (3.27, 3.40))):
        w = tst & (J["m"] >= a) & (J["m"] < b)
        se = math.sqrt(float(np.sum(pj[w] * (1.0 - pj[w])))) / max(w.sum(), 1)
        sl[name] = {"mass_GeV": [a, b], "pairs": int(w.sum()), "observed": float(J["ok"][w].mean()), "predicted": float(pj[w].mean()), "difference": float(J["ok"][w].mean() - pj[w].mean()), "error": se}
        log("   mass %-13s [%.3f, %.3f): pairs %7d ; observed %.4f, predicted %.4f, obs - pred %+.4f +- %.4f" % (name, a, b, w.sum(), sl[name]["observed"], sl[name]["predicted"], sl[name]["difference"], se))
    out["mass_slices_test"] = sl
    so = signal_only(pj[tst], take(J, tst), cj["m0"])
    out["signal_only_test"] = so
    log("   J/psi peak alone (test half, core minus bands): observed %.4f, predicted %.4f, obs - pred %+.4f +- %.4f ; D < 0: %+.4f +- %.4f ; D > 0: %+.4f +- %.4f ; bands / core %.3f"
        % (so["all"]["observed"], so["all"]["predicted"], so["all"]["difference"], so["all"]["error"], so["D_negative"]["difference"], so["D_negative"]["error"], so["D_positive"]["difference"], so["D_positive"]["error"],
           so["background_share_of_the_core"]))
    tw = tst & wide
    out["test_summary_wide"] = summary(pj[tw], take(J, tw))
    # ---- curves for the figure: test half, core, |d_eta| < 0.15, by |eta| class and D, three ranges of s
    fig = {}
    eD = np.arange(-0.40, 0.4001, 0.02)
    cls = np.minimum((np.abs(dt["ep"]) / 0.6).astype(int), 3) * 4 + np.minimum((np.abs(dt["en"]) / 0.6).astype(int), 3)
    st = 1.0 / dt["ptp"] + 1.0 / dt["ptn"]
    for cname, c in (("both_abs_eta_0.0_0.6", 0), ("both_abs_eta_0.6_1.2", 5), ("both_abs_eta_1.2_1.8", 10), ("both_abs_eta_1.8_2.4", 15)):
        for sname, (a, b) in (("s_0.09_0.12", (0.09, 0.12)), ("s_0.12_0.15", (0.12, 0.15)), ("s_0.15_0.18", (0.15, 0.18))):
            w = (cls == c) & (np.abs(dt["en"] - dt["ep"]) < 0.15) & (st >= a) & (st < b)
            fig["%s|%s" % (cname, sname)] = closure(pj[tc][w], dt["ok"][w], dt["D"][w], eD, min_pairs=200)
    out["figure_curves"] = fig
    # ---- the other resonances
    other = {}
    for name in ("psi(2S)", "Upsilon(1S)"):
        cfg = O.RES[name]
        if cfg["file"] not in raw:
            raw[cfg["file"]] = O.load(cfg["file"])
        d = pairs(raw[cfg["file"]], cfg, cfg["wide"][0], cfg["wide"][1])
        p = predict(net, feat(d))
        _, sp = binned_predict(T, d["D"], d["ptp"], d["ptn"], d["ep"], d["en"])
        r = {"wide": summary(p, d), "outside_support": float(1.0 - sp.mean()), "inside_support": summary(p[sp], take(d, sp)) if sp.sum() > 1000 else None,
             "closure_D": closure(p, d["ok"], d["D"], np.concatenate([[-math.pi], np.arange(-0.60, 0.6001, 0.05), [math.pi]]), min_pairs=500)}
        if name == "psi(2S)":
            dr = pairs(raw[cfg["file"]], cfg, cfg["read"][0], cfg["read"][1])
            pr = predict(net, feat(dr))
            _, spr = binned_predict(T, dr["D"], dr["ptp"], dr["ptn"], dr["ep"], dr["en"])
            r["signal_only"] = signal_only(pr, dr, cfg["m0"])
            r["signal_only_inside_support"] = signal_only(pr, dr, cfg["m0"], spr.astype(np.float64))
            for key in ("signal_only", "signal_only_inside_support"):
                so = r[key]
                log("%-12s %-27s: signal pairs %.0f ; observed %.4f, predicted %.4f, obs - pred %+.4f +- %.4f ; D < 0: %+.4f +- %.4f ; D > 0: %+.4f +- %.4f ; share of D > 0 among passing %.4f / %.4f ; bands / core %.3f"
                    % (name, key, so["all"]["signal_pairs"], so["all"]["observed"], so["all"]["predicted"], so["all"]["difference"], so["all"]["error"], so["D_negative"]["difference"], so["D_negative"]["error"],
                       so["D_positive"]["difference"], so["D_positive"]["error"], so["share_D_positive_passing_observed"], so["share_D_positive_passing_predicted"], so["background_share_of_the_core"]))
        other[name] = r
        a = r["wide"]["all_eta"]
        log("%-12s wide, all eta: pairs %d ; pass observed %.4f, predicted %.4f ; D < 0: %.4f / %.4f ; D > 0: %.4f / %.4f ; share of D > 0 among passing: observed %.4f, predicted %.4f ; outside the support %.3f"
            % (name, a["pairs"], a["observed"], a["predicted"], a["observed_D_negative"], a["predicted_D_negative"], a["observed_D_positive"], a["predicted_D_positive"],
               a["share_D_positive_passing_observed"], a["share_D_positive_passing_predicted"], r["outside_support"]))
    out["other_resonances"] = other
    # ---- predictions
    cn = out["closure_network"]
    T_ = {}
    T_["PP1"] = {"largest_abs_difference": out["closure_by_prediction"]["largest_abs_difference"], "hit": bool(out["closure_by_prediction"]["largest_abs_difference"] < 0.010)}
    worst = max(cn[k]["largest_abs_difference"] for k in names)
    T_["PP2"] = {"largest_abs_difference": worst, "by_variable": {k: cn[k]["largest_abs_difference"] for k in names}, "hit": bool(worst < 0.015)}
    T_["PP3"] = {"network_over_binned": dev["network"] / dev["binned_table"], "hit": bool(dev["network"] < 0.99 * dev["binned_table"])}
    T_["PP4"] = {"phi": cn["phi_plus"]["largest_abs_difference"], "period": cn["period"]["largest_abs_difference"], "hit": bool(cn["phi_plus"]["largest_abs_difference"] < 0.02 and cn["period"]["largest_abs_difference"] < 0.01)}
    T_["PP5"] = {"low_band": sl["low_band"]["difference"], "high_band": sl["high_band"]["difference"], "hit": bool(-0.05 <= sl["low_band"]["difference"] <= 0.0 and -0.05 <= sl["high_band"]["difference"] <= 0.0)}
    a = other["psi(2S)"]["wide"]["all_eta"]
    T_["PP6"] = {"pass_difference": a["observed"] - a["predicted"], "share_difference": a["share_D_positive_passing_observed"] - a["share_D_positive_passing_predicted"],
                 "hit": bool(abs(a["observed"] - a["predicted"]) < 0.015 and abs(a["share_D_positive_passing_observed"] - a["share_D_positive_passing_predicted"]) < 0.010)}
    a = other["Upsilon(1S)"]["wide"]["all_eta"]
    T_["PP7"] = {"pass_difference": a["observed"] - a["predicted"], "hit": bool(abs(a["observed"] - a["predicted"]) < 0.020)}
    T_["PP8"] = {"psi2S_outside": other["psi(2S)"]["outside_support"], "upsilon_outside": other["Upsilon(1S)"]["outside_support"], "hit": bool(other["psi(2S)"]["outside_support"] < 0.15 and other["Upsilon(1S)"]["outside_support"] > 0.50)}
    out["tests"] = T_
    log("predictions: " + json.dumps(T_))
    out["wall_s"] = time.time() - t0
    json.dump(out, open(os.path.join(HERE, "ds_pass%s.json" % TAG), "w", encoding="utf-8"), indent=1)
    log("done %.0f s" % (time.time() - t0))


if __name__ == "__main__":
    main()
