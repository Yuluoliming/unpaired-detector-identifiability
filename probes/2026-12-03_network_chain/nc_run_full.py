# -*- coding: utf-8 -*-
"""The network on EVERY pair of the pool: the gradient accumulated in chunks (probe, sandbox; GPU).

Label: probe, sandbox; my check (Fable).  Numbers not to be quoted.

Ziqing 2026-12-03, on "which representation of the fields": option (c), "时间有我们都做试试看" -- bring BOTH the
network and the fine grid to every pair of the pool, then compare.  The fine grid already runs there (nc_gn.py,
nc_gn_honest.py).  The network of nc_run.py holds every pair's intermediate values at once and fits only a tenth of
the pool on this 12 GB card.  This script removes that limit without changing the loss.

A row's statistic is a ratio of two sums over pairs, S1 / S0, and the loss is a function of those sums, so
    dL/dtheta = sum over chunks of  d/dtheta [ sum_i ( a0[bin_i] ws_i + a1[bin_i] ws_i x_i ) ] ,
    a0 = dL/dS0,  a1 = dL/dS1   taken at the sums of a first pass without gradient.
Exact (not a stochastic gradient), and the memory needed does not grow with the pool: two forward passes and one
backward pass over the pairs per evaluation.  Network, priors, optimiser and schedule are nc_run's.

Stages (NC_FULL):
  ka      KC4 (below) and the time of one evaluation on every pair
  worldm  world M on every pair: the pseudo-rows of nc_gn's full-pool stage (same seeds), four ELLs, seed 11
  data    all the data at the ELL nc_gn_honest.py chose, seed 11
  honest  choosing the strength as nc_gn_honest.py does, one rotation (folds 8 and 9 held out): the model in two
          halves, trained against the even pairs along five ELLs, scored against the odd pairs (honest) and against
          the even pairs (shared)

Known answer, written before any run (2026-12-03):
  KC4  on the tenth of the pool, where everything fits in one piece, the chunked two-pass evaluation (chunks of
       300,000 pairs) gives nc_run's one-piece loss to 1e-9 (relative) and its gradient to 1e-5 (norm of the
       difference over the norm).
Predictions, written before the runs (probability):
  F0 (0.6)  one evaluation on every pair takes between 1 and 3 seconds.
  F1 (0.7)  world M: at ELL 0.25 and 0.125 the network's held-out chi2 is within 15 of the fine grid's
            (3,844.0 and 3,840.0), and the network's held-out chi2 is smallest at the same ELL (0.125).
  F2 (0.6)  world M, ELL 0.125: the network's O and the fine grid's correlate above 0.995 (fine grid, phi-mean of
            each eta row removed); the network's correlation with the truth is within 0.01 of the fine grid's 0.913.
  F3 (0.6)  data, ELL 0.1768: the network's chi2 is within 15 of the fine grid's 3,569.0; its O correlates with the
            fine grid's above 0.995 and its E above 0.98.
  F4 (0.6)  honest, the rotation that holds out folds 8 and 9: the network's honest score is smallest at the ELL
            where the fine grid's is (0.1768 of the five), and at 0.25, 0.1768 and 0.125 the two honest scores
            differ by less than 10.
usage: NC_FULL=ka|worldm|data|honest python -B nc_run_full.py
"""
import json
import os
import sys
import time

import numpy as np
import torch

sys.stdout.reconfigure(encoding="utf-8")
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
os.environ.setdefault("NC_STAGE", "ka")
import nc_run as R  # noqa: E402

C, T, DEV, NBIN = R.C, R.T, R.DEV, R.NBIN
STAGE = os.environ.get("NC_FULL", "ka")
CACHE_FULL = "D:/otus_program_data/probe_cache/phi_network_2026-12-03/z_chain_s1.npz"
CHUNK = int(os.environ.get("NC_CHUNK", "1000000"))
F64 = torch.float64
STEPS, LB_FIRST, LB_NEXT = R.STEPS, R.LB_FIRST, R.LB_NEXT
ELLS4 = (0.5, 0.25, 0.125, 0.0625)
ELLS5 = tuple(0.5 / np.sqrt(2.0) ** k for k in range(1, 6))          # 0.354, 0.25, 0.177, 0.125, 0.088


def chunks(S, size=None):
    n, size = S.ch.n, size or CHUNK
    return [slice(a, min(a + size, n)) for a in range(0, n, size)]


def chunk_terms(S, net, sl):
    ch = S.ch
    Ep, Op = net(ch.eta_p[sl], ch.phi_p[sl])
    En, On = net(ch.eta_n[sl], ch.phi_n[sl])
    m = ch.mass(Ep.double(), Op.double(), En.double(), On.double(), sl=sl)
    ws = ch.w[sl] * ch.soft(m)
    return ws, ws * (m - C.M0), ch.bin[sl]


def sums(S, net, size=None):
    s0 = torch.zeros(NBIN, dtype=F64, device=DEV)
    s1 = torch.zeros(NBIN, dtype=F64, device=DEV)
    with torch.no_grad():
        for sl in chunks(S, size):
            a, b, bins = chunk_terms(S, net, sl)
            s0.index_add_(0, bins, a)
            s1.index_add_(0, bins, b)
    return s0, s1


def rows_of(S, net, size=None):
    s0, s1 = sums(S, net, size)
    return (s1 / torch.clamp(s0, min=1e-30))[S.tb]


def value_and_grad(S, net, yt, w, ell, size=None):
    """chi2, bin prior, smoothness; the gradient of their sum is left in the network's parameters."""
    s0, s1 = sums(S, net, size)
    s0.requires_grad_(True)
    s1.requires_grad_(True)
    chi = S.chi2((s1 / torch.clamp(s0, min=1e-30))[S.tb], yt, w)
    a0, a1 = torch.autograd.grad(chi, (s0, s1))
    for sl in chunks(S, size):
        a, b, bins = chunk_terms(S, net, sl)
        torch.sum(a0[bins] * a + a1[bins] * b).backward()
    pr, sm = S.penalties(net, ell)
    (pr + sm).backward()
    return chi.detach(), pr.detach(), sm.detach()


def flat_grad(net):
    return torch.cat([p.grad.reshape(-1).double() for p in net.parameters()])


def train_path(S, y, w, seed, ells, log=None):
    """nc_run.train_path with the chunked evaluation.  -> {ell: dict}, the trained network."""
    torch.manual_seed(int(seed))
    net = T.Net(seed).to(DEV)
    yt = torch.as_tensor(y, device=DEV, dtype=F64)
    out = {}
    for i, ell in enumerate(ells):
        if i == 0:
            opt = torch.optim.Adam(net.parameters(), lr=3e-3)
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=STEPS, eta_min=1e-4)
            for _ in range(STEPS):
                opt.zero_grad(set_to_none=True)
                value_and_grad(S, net, yt, w, ell)
                opt.step()
                sched.step()
        lb = torch.optim.LBFGS(net.parameters(), lr=1.0, max_iter=(LB_FIRST if i == 0 else LB_NEXT), history_size=50,
                               tolerance_grad=1e-9, tolerance_change=1e-12, line_search_fn="strong_wolfe")

        def closure():
            lb.zero_grad(set_to_none=True)
            c_, p_, s_ = value_and_grad(S, net, yt, w, ell)
            return c_ + p_ + s_
        lb.step(closure)
        with torch.no_grad():
            pred = rows_of(S, net)
            pr, sm = S.penalties(net, ell)
            E, O = S.grid(net)
            out[ell] = {"chi2": float(S.chi2(pred, yt, w)), "prior": float(pr), "smooth": float(sm), "pred": pred.clone(),
                        "E": E.cpu().numpy(), "O": O.cpu().numpy()}
        if log:
            log(ell, out[ell], net)
    return out, net


def centred(a):
    return a - a.mean(axis=1, keepdims=True)


def corr_centred(a, b):
    a, b = centred(a), centred(b)
    return float(np.sum(a * b) / np.sqrt(np.sum(a * a) * np.sum(b * b))), float(np.sqrt(np.mean((a - b) ** 2)) / np.sqrt(np.mean(b * b)))


def stage_ka():
    S = R.Setup()
    ch = S.ch
    w = S.weights(S.var_d)
    sig = np.sqrt(S.var_d + S.var_m)
    with torch.no_grad():
        y_true = ch.sums(ch.mass_truth())[1][S.tb]
    yt = y_true + torch.as_tensor(np.random.default_rng(20261250).standard_normal(S.nrow) * sig, device=DEV)
    net = T.Net(11).to(DEV)
    ell = 0.25
    for p in net.parameters():
        p.grad = None
    chi = S.chi2(S.rows(net), yt, w)
    pr, sm = S.penalties(net, ell)
    (chi + pr + sm).backward()
    L1, g1 = float(chi + pr + sm), flat_grad(net).clone()
    for p in net.parameters():
        p.grad = None
    c2, p2, s2 = value_and_grad(S, net, yt, w, ell, size=300_000)
    L2, g2 = float(c2 + p2 + s2), flat_grad(net).clone()
    rel_l, rel_g = abs(L2 / L1 - 1.0), float(torch.linalg.norm(g1 - g2) / torch.linalg.norm(g1))
    out = {"KC4_loss_rel": rel_l, "KC4_grad_rel": rel_g, "loss_one_piece": L1, "loss_chunked": L2, "n_chunks": len(chunks(S, 300_000)),
           "tests": {"KC4": bool(rel_l < 1e-9 and rel_g < 1e-5)}}
    print("KC4  tenth of the pool, %d chunks: loss %.9e (one piece) against %.9e (chunked), relative %.1e ; gradient: relative difference %.1e" % (out["n_chunks"], L1, L2, rel_l, rel_g), flush=True)
    del S, ch
    torch.cuda.empty_cache()
    # time of one evaluation on every pair
    S = R.Setup(CACHE_FULL, 1)
    w = S.weights(S.var_d)
    yt = torch.as_tensor(S.base, device=DEV)
    net = T.Net(11).to(DEV)
    ts = []
    for k in range(4):
        for p in net.parameters():
            p.grad = None
        torch.cuda.synchronize()
        t0 = time.time()
        value_and_grad(S, net, yt, w, ell)
        torch.cuda.synchronize()
        ts.append(time.time() - t0)
    out.update({"n_pairs_full": S.ch.n, "n_rows_full": S.nrow, "seconds_per_evaluation": ts, "chunk": CHUNK,
                "gpu_memory_peak_GB": float(torch.cuda.max_memory_allocated() / 2 ** 30)})
    out["tests"]["F0"] = bool(1.0 < min(ts[1:]) < 3.0)
    print("every pair (%d, %d rows), chunks of %d: one evaluation takes %s s ; peak GPU memory %.1f GB" % (S.ch.n, S.nrow, CHUNK, " ".join("%.2f" % t for t in ts), out["gpu_memory_peak_GB"]))
    print(out["tests"])
    json.dump(out, open(os.path.join(HERE, "nc_full_ka.json"), "w", encoding="utf-8"), indent=1)


def stage_worldm():
    t0 = time.time()
    S = R.Setup(CACHE_FULL, 1)
    ch = S.ch
    cmap = ch.cmap.cpu().numpy()
    w = S.weights(S.var_d)
    sig = np.sqrt(S.var_d + S.var_m)
    with torch.no_grad():
        y_true = ch.sums(ch.mass_truth())[1][S.tb]
    yA = (y_true + torch.as_tensor(np.random.default_rng(20261250).standard_normal(S.nrow) * sig, device=DEV)).cpu().numpy()
    tB = y_true + torch.as_tensor(np.random.default_rng(20261251).standard_normal(S.nrow) * sig, device=DEV)
    gn = json.load(open(os.path.join(HERE, "nc_gn_worldm_full.json"), encoding="utf-8"))
    gf = np.load(os.path.join(HERE, "nc_gn_worldm_full.npz"))
    val_true = float(S.chi2(y_true, tB, w))
    print("pairs %d, rows %d in %d groups ; held-out chi2 with the true fields %.1f (fine-grid run: %.1f)" % (ch.n, S.nrow, S.G, val_true, gn["val_true_fields"]), flush=True)
    out = {"label": "probe, sandbox; closed world", "n_pairs": ch.n, "n_rows": S.nrow, "n_groups": S.G, "val_true_fields": val_true, "seed": 11, "ells": {}}

    def log(ell, r, net):
        r["val"] = float(S.chi2(r["pred"], tB, w))
        c_f, d_f = T.corr(r["O"], cmap)
        g = gn["ells"][str(ell)]
        r.update({"corr_fine": c_f, "rms_diff_over_truth": d_f, "corr_binned": T.corr(T.binned_of(r["O"]), T.binned_of(cmap))[0], "E_over_O": R.e_over_o(r["E"], r["O"]),
                  "gn_train": g["chi2_train"], "gn_val": g["chi2_val"], "gn_corr_fine": g["corr_fine"]})
        print("  ELL %-7g network: train %.1f  held-out %.1f | O against the truth: fine %.3f, 8 x 12 %.4f | rms(E)/rms(O) %.3f  || fine grid: train %.1f held-out %.1f fine %.3f   (%.0f s)"
              % (ell, r["chi2"], r["val"], c_f, r["corr_binned"], r["E_over_O"], g["chi2_train"], g["chi2_val"], g["corr_fine"], time.time() - t0), flush=True)
    p, net = train_path(S, yA, w, 11, ELLS4, log=log)
    out["ells"] = {str(e): {k: v for k, v in r.items() if k not in ("pred", "E", "O")} for e, r in p.items()}
    best = min(ELLS4, key=lambda e: p[e]["val"])
    e_gn = float(gn["tiers_at_ell"])
    cO, cE = corr_centred(p[e_gn]["O"], gf["O"]), corr_centred(p[e_gn]["E"], gf["E"])
    out.update({"best_ell": best, "best_ell_gn": gn["best_ell_gn"], "network_O_against_gn": {"ell": e_gn, "corr": cO[0], "rms_diff_over_rms": cO[1]},
                "network_E_against_gn": {"ell": e_gn, "corr": cE[0], "rms_diff_over_rms": cE[1]}})
    out["tests"] = {"F1": bool(all(abs(p[e]["val"] - gn["ells"][str(e)]["chi2_val"]) < 15 for e in (0.25, 0.125)) and best == gn["best_ell_gn"]),
                    "F2": bool(cO[0] > 0.995 and abs(p[0.125]["corr_fine"] - gn["ells"]["0.125"]["corr_fine"]) < 0.01)}
    print("the network's held-out chi2 is smallest at ELL %g (fine grid: %g) ; at ELL %g its O against the fine grid's: correlation %.4f, difference %.3f of the rms ; its E: correlation %.3f"
          % (best, gn["best_ell_gn"], e_gn, cO[0], cO[1], cE[0]))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_full_worldm_fields.npz"), cmap=cmap, **{"ell%g_%s" % (e, n): p[e][n] for e in p for n in ("E", "O")})
    json.dump(out, open(os.path.join(HERE, "nc_full_worldm.json"), "w", encoding="utf-8"), indent=1)


def stage_data():
    t0 = time.time()
    S = R.Setup(CACHE_FULL, 1)
    hj = json.load(open(os.path.join(HERE, "nc_gn_honest_data.json"), encoding="utf-8"))
    hf = np.load(os.path.join(HERE, "nc_gn_honest_data.npz"))
    ell = float(hj["best_honest"])
    s0f, mean_f, var_f = C.data_rows(S.dfold.sum(axis=0)[S.bins])
    w = S.weights(var_f)
    p, net = train_path(S, mean_f, w, 11, (ell,))
    r = p[ell]
    cO, cE = corr_centred(r["O"], hf["O"]), corr_centred(r["E"], hf["E"])
    c_net, s_net = R.harmonic1(centred(T.binned_of(r["O"])))
    a = hj["all_data"]
    out = {"label": "probe, sandbox; real data, not a result", "n_pairs": S.ch.n, "n_rows": S.nrow, "n_groups": S.G, "ell": ell, "seed": 11,
           "chi2": r["chi2"], "prior": r["prior"], "smooth": r["smooth"], "gn_chi2": a["chi2"], "chi2_no_fields": a["chi2_no_fields"],
           "E_over_O": R.e_over_o(r["E"], r["O"]), "gn_E_over_O": a["E_over_O"],
           "network_O_against_gn": {"corr": cO[0], "rms_diff_over_rms": cO[1]}, "network_E_against_gn": {"corr": cE[0], "rms_diff_over_rms": cE[1]},
           "cos1": c_net.tolist(), "sin1": s_net.tolist(), "cos1_gn": a["cos1"], "sin1_gn": a["sin1"], "cos1_binned_map": a["cos1_binned_map"], "sin1_binned_map": a["sin1_binned_map"]}
    out["tests"] = {"F3": bool(abs(r["chi2"] - a["chi2"]) < 15 and cO[0] > 0.995 and cE[0] > 0.98)}
    print("every pair (%d), all the data, ELL %.4g: network chi2 %.1f (fine grid %.1f; no fields %.1f; n - G = %d) ; bin prior %.1f, smoothness %.1f ; rms(E)/rms(O) %.3f (fine grid %.3f)"
          % (S.ch.n, ell, r["chi2"], a["chi2"], a["chi2_no_fields"], S.nrow - S.G, r["prior"], r["smooth"], out["E_over_O"], a["E_over_O"]))
    print("  the network's O against the fine grid's: correlation %.4f, difference %.3f of the rms ; its E: correlation %.4f, difference %.3f" % (cO[0], cO[1], cE[0], cE[1]))
    print("  cos amplitude of O per eta bin (x1e3): network   %s" % " ".join("%+.2f" % (1e3 * v) for v in c_net))
    print("                                         fine grid %s" % " ".join("%+.2f" % (1e3 * v) for v in a["cos1"]))
    print("  sin amplitude of O per eta bin (x1e3): network   %s" % " ".join("%+.2f" % (1e3 * v) for v in s_net))
    print("                                         fine grid %s" % " ".join("%+.2f" % (1e3 * v) for v in a["sin1"]))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    np.savez(os.path.join(HERE, "nc_full_data_fields.npz"), E=r["E"], O=r["O"])
    json.dump(out, open(os.path.join(HERE, "nc_full_data.json"), "w", encoding="utf-8"), indent=1)


def stage_honest():
    t0 = time.time()
    import nc_gn_honest as H
    Se, So = R.Setup(CACHE_FULL, 2, 0), R.Setup(CACHE_FULL, 2, 1)
    hj = json.load(open(os.path.join(HERE, "nc_gn_honest_data.json"), encoding="utf-8"))
    ho, tr = (8, 9), [f for f in range(10) if f not in (8, 9)]
    (yA, wA), (yB, wB), (yS, wS) = H.data_part(Se, tr), H.data_part(So, ho), H.data_part(Se, ho)
    out = {"label": "probe, sandbox; real data, not a result", "pairs_per_half": Se.ch.n, "rows_even": Se.nrow, "rows_odd": So.nrow, "heldout_folds": list(ho), "seed": 11, "ells": {}}

    def log(ell, r, net):
        key = "%.6g" % ell
        g = hj["ells"][key]
        with torch.no_grad():
            r["honest"] = float(So.chi2(rows_of(So, net), yB, wB))
            r["shared"] = float(Se.chi2(r["pred"], yS, wS))
        r.update({"gn_honest": g["honest"][0], "gn_shared": g["shared"][0], "gn_train": g["train"][0]})
        print("  ELL %-8.4g network: train %.1f | held-out: honest %.1f, shared %.1f  || fine grid: train %.1f | honest %.1f, shared %.1f   (%.0f s)"
              % (ell, r["chi2"], r["honest"], r["shared"], g["train"][0], g["honest"][0], g["shared"][0], time.time() - t0), flush=True)
    p, net = train_path(Se, yA.cpu().numpy(), wA, 11, ELLS5, log=log)
    out["ells"] = {"%.6g" % e: {k: v for k, v in r.items() if k not in ("pred", "E", "O")} for e, r in p.items()}
    b_net = min(ELLS5, key=lambda e: p[e]["honest"])
    b_gn = min(ELLS5, key=lambda e: p[e]["gn_honest"])
    near = [e for e in ELLS5 if 0.12 < e < 0.26]
    out.update({"best_honest_network": float(b_net), "best_honest_gn": float(b_gn),
                "tests": {"F4": bool(abs(np.log2(b_net / b_gn)) < 0.01 and all(abs(p[e]["honest"] - p[e]["gn_honest"]) < 10 for e in near))}})
    print("smallest honest held-out chi2: network at ELL %.4g, fine grid at ELL %.4g (this rotation, these five ELLs)" % (b_net, b_gn))
    print(out["tests"], " %.0f s" % (time.time() - t0))
    json.dump(out, open(os.path.join(HERE, "nc_full_honest.json"), "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    {"ka": stage_ka, "worldm": stage_worldm, "data": stage_data, "honest": stage_honest}[STAGE]()
