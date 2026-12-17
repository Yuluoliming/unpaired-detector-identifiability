# -*- coding: utf-8 -*-
"""IDN-C2ST: Closed-world Classifier Two-Sample Test on IDN-B5 saved generators & IDN-S1 injections.

Design & pre-run predictions: probes/2026-12-11_idn_c2st/DESIGN.md
Read-only imports from: task_book/IDN-S1_payload/idn_s1.py, studies/IDN-B5/, task_book/idn/idn_lib.py.
Outputs (under this folder):
  --smoke -> idn_c2st_smoke.json
  full    -> idn_c2st.json

usage: python -B idn_c2st.py [--smoke]
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from scipy import stats
import torch
import torch.nn as nn

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
sys.path.insert(0, os.path.join(ROOT, "task_book", "IDN-S1_payload"))

import taskkit as T  # noqa: E402
import idn_s1 as S1  # noqa: E402

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
SEED_BASE = 20267101
N_PERM_REPS = 5
LINE_Z_SINGLE = float(stats.norm.isf(1.0 - S1.CONF))              # 2.7478 (one-sided 99.7%)
LINE_Z_BONF130 = float(stats.norm.isf(1.0 - S1.CONF ** (1.0 / 130)))  # 4.074

FEAT_NAMES = (
    "ln_pt_pos", "ln_pt_neg", "eta_pos", "eta_neg",
    "cos_phi_pos", "sin_phi_pos", "cos_phi_neg", "sin_phi_neg",
    "ln_m", "ln_ptll", "y_ll", "acop", "ln_pm_pos", "ln_pm_neg",
)
FEAT_GROUPS = {
    "pt_single": [0, 1],
    "angles_single": [2, 3, 4, 5, 6, 7],
    "mass": [8],
    "pair_kin": [9, 10, 11],
    "pseudo_mass": [12, 13],
}


def build_features(lib, pt, eta, phi):
    """Build 14 reconstructed-only features (zero generator truth) -> float32 [N, 14]."""
    o = lib.pair_obs(pt, eta, phi)
    pm = S1.pseudo_mass(lib, pt, eta, phi)
    pt_c = np.clip(pt, 1e-3, None)
    m_c = np.clip(o["m"], 1e-3, None)
    ptll_c = np.clip(o["ptpair"], 1e-3, None)
    pm_c = np.clip(pm, 1e-3, None)
    feats = np.column_stack([
        np.log(pt_c[:, 0] / lib.PT_REF),
        np.log(pt_c[:, 1] / lib.PT_REF),
        eta[:, 0],
        eta[:, 1],
        np.cos(phi[:, 0]),
        np.sin(phi[:, 0]),
        np.cos(phi[:, 1]),
        np.sin(phi[:, 1]),
        np.log(m_c / lib.M_Z),
        np.log(ptll_c / lib.PT_REF),
        o["y"],
        o["acop"],
        np.log(pm_c[:, 0] / lib.M_Z),
        np.log(pm_c[:, 1] / lib.M_Z),
    ]).astype(np.float32)
    assert np.isfinite(feats).all(), "Non-finite reconstructed features!"
    return feats


class C2STNet(nn.Module):
    def __init__(self, d_in=14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_in, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 128), nn.LayerNorm(128), nn.SiLU(),
            nn.Linear(128, 64), nn.LayerNorm(64), nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def roc_auc_exact(scores, y_bin):
    ranks = stats.rankdata(scores, method="average")
    n1 = int(np.sum(y_bin == 1))
    n0 = int(y_bin.size - n1)
    u = float(np.sum(ranks[y_bin == 1]) - 0.5 * n1 * (n1 + 1))
    return u / (n0 * n1)


def train_eval_c2st(X_p, X_d, seed, max_epochs=35, batch_size=2048, perm_importance=False):
    """Balanced 50/25/25 C2ST (PART_P label 1 vs PART_D label 0) on GPU."""
    n_cls = min(X_p.shape[0], X_d.shape[0])
    rng = np.random.default_rng(seed)
    idx_p = rng.permutation(X_p.shape[0])[:n_cls]
    idx_d = rng.permutation(X_d.shape[0])[:n_cls]
    Xp = X_p[idx_p]
    Xd = X_d[idx_d]

    n_tr = n_cls // 2
    n_va = n_cls // 4
    n_te = n_cls - n_tr - n_va

    def cat_split(a, b):
        return (
            np.concatenate([Xp[a:b], Xd[a:b]], axis=0),
            np.concatenate([np.ones(b - a, dtype=np.float32), np.zeros(b - a, dtype=np.float32)]),
        )

    X_tr, y_tr = cat_split(0, n_tr)
    X_va, y_va = cat_split(n_tr, n_tr + n_va)
    X_te, y_te = cat_split(n_tr + n_va, n_cls)

    mu = X_tr.mean(axis=0, keepdims=True)
    sd = np.maximum(X_tr.std(axis=0, keepdims=True), 1e-6)
    X_tr = (X_tr - mu) / sd
    X_va = (X_va - mu) / sd
    X_te = (X_te - mu) / sd

    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    xt_tr = torch.as_tensor(X_tr, device=DEV)
    yt_tr = torch.as_tensor(y_tr, device=DEV)
    xt_va = torch.as_tensor(X_va, device=DEV)
    yt_va = torch.as_tensor(y_va, device=DEV)
    xt_te = torch.as_tensor(X_te, device=DEV)
    yt_te = torch.as_tensor(y_te, device=DEV)

    model = C2STNet(X_tr.shape[1]).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=2e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max_epochs)
    loss_fn = nn.BCEWithLogitsLoss()

    best_va = float("inf")
    best_state = None
    best_ep = 0
    bad = 0
    n_total_tr = xt_tr.shape[0]
    gen = torch.Generator(device=DEV).manual_seed(seed)

    for ep in range(1, max_epochs + 1):
        model.train()
        perm = torch.randperm(n_total_tr, generator=gen, device=DEV)
        for i in range(0, n_total_tr, batch_size):
            b = perm[i:i + batch_size]
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt_tr[b]), yt_tr[b])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_loss = float(loss_fn(model(xt_va), yt_va))
        if va_loss < best_va - 1e-6:
            best_va = va_loss
            best_ep = ep
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            bad = 0
        else:
            bad += 1
            if bad >= 8:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_te = model(xt_te)
        bce_te = float(loss_fn(logits_te, yt_te))
        sc_te = logits_te.detach().cpu().numpy()

    y_np = y_te.astype(np.int64)
    acc = float(np.mean((sc_te > 0.0).astype(np.int64) == y_np))
    n_test_total = int(y_np.size)
    z_acc = float((acc - 0.5) * math.sqrt(4.0 * n_test_total))
    auc = float(roc_auc_exact(sc_te, y_np))
    se_auc = math.sqrt((2 * n_te + 1.0) / (12.0 * n_te * n_te))
    z_auc = float((auc - 0.5) / se_auc)

    out = {
        "n_per_class": int(n_cls), "n_test": n_test_total,
        "best_epoch": int(best_ep), "val_bce": best_va,
        "test_bce": bce_te, "bce_gain": float(math.log(2.0) - bce_te),
        "acc": acc, "z_acc": z_acc, "auc": auc, "se_auc": se_auc, "z_auc": z_auc,
        "seen_single": bool(z_auc > LINE_Z_SINGLE),
        "seen_bonf130": bool(z_auc > LINE_Z_BONF130),
    }

    if perm_importance:
        pi_rng = np.random.default_rng(seed + 999)
        imp = {}
        for gname, cols in FEAT_GROUPS.items():
            drops = []
            for _ in range(N_PERM_REPS):
                Xp_perm = X_te.copy()
                pidx = pi_rng.permutation(n_test_total)
                Xp_perm[:, cols] = Xp_perm[pidx][:, cols]
                with torch.no_grad():
                    s_p = model(torch.as_tensor(Xp_perm, device=DEV)).cpu().numpy()
                drops.append(auc - float(roc_auc_exact(s_p, y_np)))
            imp[gname] = {"mean_dAUC": float(np.mean(drops)), "sd_dAUC": float(np.std(drops, ddof=1))}
        out["perm_importance"] = imp

    del model, opt, sched, xt_tr, yt_tr, xt_va, yt_va, xt_te, yt_te, best_state
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    smoke = args.smoke
    t0 = time.time()

    s = S1.stack()
    lib, b5, trn, wd, E = s["L"], s["B5"], s["TR"], s["wd"], s["E"]
    part_p = E["part"] == lib.PART_P
    part_d = E["part"] == lib.PART_D
    test_sel = E["part"] == lib.PART_T
    X_d = build_features(lib, E["xpt"][part_d], E["xeta"][part_d], E["xphi"][part_d])

    print(f"IDN-C2ST | device={DEV} | smoke={smoke} | PART_P={int(part_p.sum())} PART_D={int(part_d.sum())}", flush=True)
    max_ep = 15 if smoke else 45

    # 1. Known Answer K0: I0_true null calibration
    cand_true = lib.cand_true(E)
    X_true_p = build_features(lib, cand_true["pt"][part_p], cand_true["eta"][part_p], cand_true["phi"][part_p])
    n_null = 2 if smoke else 10
    null_runs = []
    for k in range(n_null):
        r = train_eval_c2st(X_true_p, X_d, SEED_BASE + k, max_epochs=max_ep)
        null_runs.append(r)
        print(f"  K0_null[{k}]: auc={r['auc']:.5f} z_auc={r['z_auc']:+.2f} acc={r['acc']:.5f} z_acc={r['z_acc']:+.2f}", flush=True)

    z_null = np.array([r["z_auc"] for r in null_runs])
    k0_pass = bool(abs(z_null[0]) < 3.0 and (smoke or (abs(z_null.mean()) < 1.0 and 0.5 <= z_null.std(ddof=1) <= 1.5 and np.sum(z_null > LINE_Z_BONF130) == 0)))

    # 2. Known Answer K1: GROSS (5x width)
    gross_cand = S1.inject(lib, E, S1.GROSS)
    X_gross_p = build_features(lib, gross_cand["pt"][part_p], gross_cand["eta"][part_p], gross_cand["phi"][part_p])
    gross_res = train_eval_c2st(X_gross_p, X_d, SEED_BASE + 100, max_epochs=max_ep)
    k1_pass = bool(gross_res["auc"] > 0.65 and gross_res["z_auc"] > 50.0)
    print(f"  K1_gross: auc={gross_res['auc']:.5f} z_auc={gross_res['z_auc']:+.2f} pass={k1_pass}", flush=True)

    # 3. Injections (plus K3 swap symmetry on I3_region)
    inj_s1 = T.load_json(os.path.join(ROOT, "studies", "IDN-S1", "S2_injections.json"))["rows"]
    inj_out = {}
    k3_pass = True
    for i, (name, spec) in enumerate(S1.INJECTIONS.items()):
        cand = S1.inject(lib, E, spec)
        Xp = build_features(lib, cand["pt"][part_p], cand["eta"][part_p], cand["phi"][part_p])
        res = train_eval_c2st(Xp, X_d, SEED_BASE + 200 + i, max_epochs=max_ep, perm_importance=(not smoke and name != "I0_true"))
        res["idn_s1_max_abs"] = inj_s1[name]["new"]["max_abs"]
        res["idn_s1_seen"] = inj_s1[name]["seen_new"]
        res["idn_b5_old_pass"] = inj_s1[name]["old_pass"]
        inj_out[name] = res
        print(f"  INJ {name:18s}: auc={res['auc']:.5f} z_auc={res['z_auc']:+.2f} (IDN-S1={res['idn_s1_max_abs']:.2f})", flush=True)
        if name == "I3_region":
            sw = train_eval_c2st(X_d, Xp, SEED_BASE + 250, max_epochs=max_ep)
            k3_pass = bool(abs(sw["auc"] - res["auc"]) < 0.01)
            print(f"  K3_swap(I3_region): auc_swapped={sw['auc']:.5f} vs {res['auc']:.5f} pass={k3_pass}", flush=True)

    # 4. Saved 130 IDN-B5 models (K2 + C2ST)
    recs = S1.b5_records()
    s1_mods = T.load_json(os.path.join(ROOT, "studies", "IDN-S1", "S3_models.json"))["rows"]
    if smoke:
        # 1 per selected representative architecture/training
        picks = [0, 30, 60, 70, 90, 100]
    else:
        picks = list(range(len(recs)))

    seen_groups_pi = set()
    model_rows = []
    k2_pass = True
    for idx_pos, i in enumerate(picks):
        r = recs[i]
        mpath = S1.model_file(r)
        if T.sha256_file(mpath) != r["model"]["sha256"]:
            raise RuntimeError("SHA mismatch for model " + mpath)
        cand = trn.generate(b5.load_model(r["arch"], r["seed"], mpath), wd["data"], E, r["seed"] + 1000, 0)
        ro = lib.readout(E, cand, test_sel)
        wdiff = max(abs(float(ro["width_ratio_" + c]) - float(r["test"]["width_ratio_" + c])) for c in S1.CELLS)
        if wdiff > 1e-9:
            k2_pass = False
            raise RuntimeError(f"K2 regen mismatch at model {i}: {wdiff}")

        Xp = build_features(lib, cand["pt"][part_p], cand["eta"][part_p], cand["phi"][part_p])
        gkey = (r["arch"], r["training"])
        do_pi = (not smoke) and (gkey not in seen_groups_pi)
        seen_groups_pi.add(gkey)
        res = train_eval_c2st(Xp, X_d, SEED_BASE + 1000 + i, max_epochs=max_ep, perm_importance=do_pi)
        s1_r = s1_mods[i]
        model_rows.append({
            "index": i, "arch": r["arch"], "training": r["training"], "seed": r["seed"],
            "old_pass": bool(b5.pass_sample(r)),
            "idn_s1_max_abs": s1_r["new"]["max_abs"], "idn_s1_seen": s1_r["seen_new"],
            "cells_width_ratio": [float(r["test"]["width_ratio_" + c]) for c in S1.CELLS],
            "c2st": res,
        })
        if (idx_pos + 1) % 10 == 0 or smoke:
            print(f"  MOD [{idx_pos+1:3d}/{len(picks)}] {r['arch']:9s} {r['training']:8s} s={r['seed']} | auc={res['auc']:.4f} z={res['z_auc']:+.2f} | S1={s1_r['new']['max_abs']:.2f}", flush=True)

    # Group summaries
    group_summ = []
    seen_order = []
    for row in model_rows:
        gk = (row["arch"], row["training"])
        if gk not in seen_order:
            seen_order.append(gk)
    for arch, tr in seen_order:
        g = [row for row in model_rows if row["arch"] == arch and row["training"] == tr]
        k_single = int(sum(row["c2st"]["seen_single"] for row in g))
        k_bonf = int(sum(row["c2st"]["seen_bonf130"] for row in g))
        aucs = [row["c2st"]["auc"] for row in g]
        zs = [row["c2st"]["z_auc"] for row in g]
        s1_k = int(sum(row["idn_s1_seen"] for row in g))
        pi_row = next((row["c2st"]["perm_importance"] for row in g if "perm_importance" in row["c2st"]), None)
        group_summ.append({
            "arch": arch, "training": tr, "n": len(g),
            "k_seen_single": k_single, "verdict_single": S1.seen_verdict(k_single, len(g)),
            "k_seen_bonf130": k_bonf, "verdict_bonf130": S1.seen_verdict(k_bonf, len(g)),
            "idn_s1_k_seen": s1_k,
            "auc_median": float(np.median(aucs)), "auc_min": float(min(aucs)), "auc_max": float(max(aucs)),
            "z_auc_median": float(np.median(zs)), "z_auc_min": float(min(zs)), "z_auc_max": float(max(zs)),
            "rep_perm_importance": pi_row,
        })

    out = {
        "label": "probe (local RTX 4080, single implementation; see DESIGN.md)",
        "smoke": smoke, "device": str(DEV), "wall_s": time.time() - t0,
        "thresholds": {"z_single_997": LINE_Z_SINGLE, "z_bonf130_997": LINE_Z_BONF130},
        "known_answers": {
            "K0_null_true": {"pass": k0_pass, "z_auc_list": [float(v) for v in z_null],
                             "mean_z": float(z_null.mean()), "sd_z": float(z_null.std(ddof=1)) if len(z_null) > 1 else None,
                             "false_bonf130": int(np.sum(z_null > LINE_Z_BONF130))},
            "K1_gross": {"pass": k1_pass, **gross_res},
            "K2_regen": {"pass": k2_pass, "checked_models": len(picks)},
            "K3_swap_symmetry": {"pass": k3_pass},
        },
        "injections": inj_out,
        "group_summary": group_summ,
        "models": model_rows,
    }
    out["known_answers_all_pass"] = bool(k0_pass and k1_pass and k2_pass and k3_pass)
    jpath = os.path.join(HERE, "idn_c2st%s.json" % ("_smoke" if smoke else ""))
    T.write_json(jpath, out)
    print(f"DONE in {out['wall_s']:.1f}s -> {jpath} | KA_all_pass={out['known_answers_all_pass']}", flush=True)
    if not out["known_answers_all_pass"]:
        raise RuntimeError("Known answers failed!")


if __name__ == "__main__":
    main()
