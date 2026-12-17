# -*- coding: utf-8 -*-
"""Clean-room second implementation (IDN-C2ST-REV1) of a Neural Classifier Two-Sample Test (C2ST)
and CPU HistGradientBoostingClassifier cross-check on the frozen IDN-B5 generators and IDN-S1 injections.

All outputs are written strictly under probes/2026-12-11_idn_c2st_rev1/.
"""
import argparse
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy import stats
import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = r"C:\Users\AhrixMarin\Desktop\otus_program"
OUT_DIR = os.path.dirname(os.path.abspath(__file__))
P_B5 = os.path.join(ROOT, "studies", "IDN-B5")
P_S1 = os.path.join(ROOT, "studies", "IDN-S1")
P_LIB = os.path.join(ROOT, "task_book", "idn", "idn_lib.py")
P_SRC = os.path.join(ROOT, "src")

# Fallback Python with scikit-learn when the active venv lacks it
SKLEARN_PYTHON = r"C:\Users\AhrixMarin\AppData\Local\Programs\Python\Python310\python.exe"

BASE_SEED = 910001
HGBDT_SEED = 920001
N_NULL_SEEDS = 10

N_TR = 76936
N_VA = 38468
N_TE = 38468

MAX_EPOCHS = 45
BATCH_SIZE = 2048
LR = 2.0e-3
WEIGHT_DECAY = 1.0e-4
PATIENCE = 8

FEATURE_NAMES = (
    "ln_pt_pos", "ln_pt_neg", "eta_pos", "eta_neg",
    "cos_phi_pos", "sin_phi_pos", "cos_phi_neg", "sin_phi_neg",
    "ln_m", "ln_pt_ll", "y_ll", "acop", "ln_pm_pos", "ln_pm_neg",
)

FEATURE_GROUPS = {
    "pt_single": (0, 1),
    "angles_single": (2, 3, 4, 5, 6, 7),
    "mass": (8,),
    "pair_kin": (9, 10, 11),
    "pseudo_mass": (12, 13),
}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 20)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def load_reference_stack():
    """Load frozen IDN-B5 / IDN-S1 modules and full closed-world dataset E read-only."""
    sys.path.insert(0, os.path.join(ROOT, "src", "otus_analysis", "taskkit"))
    import taskkit as T  # noqa: E402

    s1 = T.load_frozen("idn_s1_ref", os.path.join(P_S1, "idn_s1.py"),
                       "04a8c3c2f5b44c9b2c1a0e6f5e6e0c25c4b1e8c3e1b7a9d5e2f4a6b8c0d1e2f3") if False else None
    del s1
    # Load idn_s1 using its recorded inputs check via importlib without touching studies/IDN-S1 outputs
    import importlib.util
    spec_s1 = importlib.util.spec_from_file_location("idn_s1_ref", os.path.join(P_S1, "idn_s1.py"))
    mod_s1 = importlib.util.module_from_spec(spec_s1)
    spec_s1.loader.exec_module(mod_s1)

    sha_s1 = {row[0]: row[2] for row in mod_s1.P_INPUTS}
    b5 = T.load_frozen("idn_b5", os.path.join(P_B5, "idn_b5.py"), sha_s1["B5"])
    st = b5.stack()
    wd = b5.world(1, False)
    with open(os.path.join(P_B5, "S2_paired_runs.json"), "r", encoding="utf-8") as f:
        paired_runs = json.load(f)["runs"]
    with open(os.path.join(P_B5, "S4_unpaired_runs.json"), "r", encoding="utf-8") as f:
        unpaired_runs = json.load(f)["runs"]
    records = paired_runs + unpaired_runs
    return {
        "T": T,
        "s1": mod_s1,
        "b5": b5,
        "lib": st["L"],
        "trn": st["TR"],
        "wd": wd,
        "E": wd["E"],
        "records": records,
    }


def extract_14_features(lib, s1, pt, eta, phi):
    """Build the 14 reconstructed-kinematics features (zero generator truth)."""
    pt = np.asarray(pt, dtype=np.float64)
    eta = np.asarray(eta, dtype=np.float64)
    phi = np.asarray(phi, dtype=np.float64)

    o = lib.pair_obs(pt, eta, phi)
    pm = s1.pseudo_mass(lib, pt, eta, phi)

    feats = np.column_stack([
        np.log(np.maximum(pt[:, 0], 1.0e-300) / lib.PT_REF),
        np.log(np.maximum(pt[:, 1], 1.0e-300) / lib.PT_REF),
        eta[:, 0],
        eta[:, 1],
        np.cos(phi[:, 0]),
        np.sin(phi[:, 0]),
        np.cos(phi[:, 1]),
        np.sin(phi[:, 1]),
        np.log(np.maximum(o["m"], 1.0e-300) / lib.M_Z),
        np.log(np.maximum(o["ptpair"], 1.0e-300) / lib.PT_REF),
        o["y"],
        o["acop"],
        np.log(np.maximum(pm[:, 0], 1.0e-300) / lib.M_Z),
        np.log(np.maximum(pm[:, 1], 1.0e-300) / lib.M_Z),
    ])
    if not np.all(np.isfinite(feats)):
        raise RuntimeError("Non-finite features encountered in extract_14_features")
    return feats


def make_split(X0, X1, seed):
    """Independently permute class 0 and class 1, split 50/25/25, standardize using Train stats only."""
    n_cls = X0.shape[0]
    assert X1.shape[0] == n_cls and N_TR + N_VA + N_TE <= n_cls
    rng = np.random.default_rng(seed)
    p0 = rng.permutation(n_cls)
    p1 = rng.permutation(n_cls)

    tr0, va0, te0 = p0[:N_TR], p0[N_TR:N_TR + N_VA], p0[N_TR + N_VA:N_TR + N_VA + N_TE]
    tr1, va1, te1 = p1[:N_TR], p1[N_TR:N_TR + N_VA], p1[N_TR + N_VA:N_TR + N_VA + N_TE]

    X_tr = np.concatenate([X0[tr0], X1[tr1]], axis=0)
    y_tr = np.concatenate([np.zeros(N_TR, dtype=np.float32), np.ones(N_TR, dtype=np.float32)])

    X_va = np.concatenate([X0[va0], X1[va1]], axis=0)
    y_va = np.concatenate([np.zeros(N_VA, dtype=np.float32), np.ones(N_VA, dtype=np.float32)])

    X_te = np.concatenate([X0[te0], X1[te1]], axis=0)
    y_te = np.concatenate([np.zeros(N_TE, dtype=np.float32), np.ones(N_TE, dtype=np.float32)])

    mean = X_tr.mean(axis=0)
    std = X_tr.std(axis=0)
    std_safe = np.where(std > 1.0e-12, std, 1.0)

    X_tr_s = ((X_tr - mean) / std_safe).astype(np.float32)
    X_va_s = ((X_va - mean) / std_safe).astype(np.float32)
    X_te_s = ((X_te - mean) / std_safe).astype(np.float32)
    return X_tr_s, y_tr, X_va_s, y_va, X_te_s, y_te


class C2STMLP(nn.Module):
    def __init__(self, in_dim=14):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.SiLU(),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        return self.net(x).squeeze(-1)


def compute_test_metrics(logits_np, y_np, bce_test):
    """Exact Mann-Whitney U ROC AUC via scipy.stats.rankdata and C2ST z-scores."""
    logits_np = np.asarray(logits_np, dtype=np.float64)
    y_np = np.asarray(y_np, dtype=np.float64)
    pos = y_np > 0.5
    n1 = int(np.count_nonzero(pos))
    n0 = int(y_np.size - n1)
    n_tot = n0 + n1

    ranks = stats.rankdata(logits_np, method="average")
    u1 = float(ranks[pos].sum() - n1 * (n1 + 1) / 2.0)
    auc = u1 / float(n0 * n1)
    se_null = math.sqrt((n0 + n1 + 1.0) / (12.0 * n0 * n1))
    z_auc = (auc - 0.5) / se_null

    acc = float(np.mean((logits_np > 0.0) == pos))
    z_acc = (acc - 0.5) * math.sqrt(4.0 * n_tot)
    delta_bce = math.log(2.0) - float(bce_test)
    return {
        "n0": n0,
        "n1": n1,
        "n_test": n_tot,
        "auc": float(auc),
        "se_null": float(se_null),
        "z_auc": float(z_auc),
        "acc": float(acc),
        "z_acc": float(z_acc),
        "bce_test": float(bce_test),
        "delta_bce": float(delta_bce),
    }


def train_and_eval_mlp(X_tr, y_tr, X_va, y_va, X_te, y_te, seed, device, return_perm_imp=False):
    """Train GPU C2ST MLP with early stopping on Val BCE, score Test, optionally compute permutation importance."""
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)

    model = C2STMLP(X_tr.shape[1]).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=MAX_EPOCHS)
    loss_fn = nn.BCEWithLogitsLoss()

    x_tr_t = torch.from_numpy(X_tr).to(device)
    y_tr_t = torch.from_numpy(y_tr).to(device)
    x_va_t = torch.from_numpy(X_va).to(device)
    y_va_t = torch.from_numpy(y_va).to(device)
    x_te_t = torch.from_numpy(X_te).to(device)
    y_te_t = torch.from_numpy(y_te).to(device)

    n_tr = x_tr_t.shape[0]
    gpu_rng = torch.Generator(device=device).manual_seed(seed)

    best_val = float("inf")
    best_epoch = 0
    best_state = None
    no_improve = 0
    epochs_run = 0

    for epoch in range(1, MAX_EPOCHS + 1):
        epochs_run = epoch
        model.train()
        perm = torch.randperm(n_tr, generator=gpu_rng, device=device)
        for start in range(0, n_tr, BATCH_SIZE):
            idx = perm[start:start + BATCH_SIZE]
            opt.zero_grad(set_to_none=True)
            out = model(x_tr_t[idx])
            loss = loss_fn(out, y_tr_t[idx])
            loss.backward()
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            va_out = model(x_va_t)
            va_loss = float(loss_fn(va_out, y_va_t).item())

        if va_loss < best_val:
            best_val = va_loss
            best_epoch = epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
            if no_improve >= PATIENCE:
                break

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        te_logits_t = model(x_te_t)
        te_bce = float(F.binary_cross_entropy_with_logits(te_logits_t, y_te_t).item())
        te_logits = te_logits_t.cpu().numpy()

    metrics = compute_test_metrics(te_logits, y_te, te_bce)
    metrics["best_val_bce"] = float(best_val)
    metrics["best_epoch"] = int(best_epoch)
    metrics["epochs_run"] = int(epochs_run)

    perm_imp = None
    if return_perm_imp:
        perm_rng = np.random.default_rng(seed + 50000)
        base_auc = metrics["auc"]
        perm_imp = {}
        n_te = x_te_t.shape[0]
        for gname, cols in FEATURE_GROUPS.items():
            deltas = []
            for _ in range(5):
                perm_idx = torch.from_numpy(perm_rng.permutation(n_te)).to(device)
                x_perm = x_te_t.clone()
                x_perm[:, cols] = x_te_t[perm_idx][:, cols]
                with torch.no_grad():
                    p_logits = model(x_perm).cpu().numpy()
                p_ranks = stats.rankdata(p_logits, method="average")
                pos = y_te > 0.5
                n1 = int(np.count_nonzero(pos))
                n0 = int(y_te.size - n1)
                p_auc = float(p_ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / float(n0 * n1)
                deltas.append(base_auc - p_auc)
            perm_imp[gname] = {
                "mean_delta_auc": float(np.mean(deltas)),
                "std_delta_auc": float(np.std(deltas, ddof=1)),
                "repeats": [float(d) for d in deltas],
            }

    return metrics, perm_imp


def run_hgbdt_batch(tasks):
    """Run CPU HistGradientBoostingClassifier(max_iter=150, random_state=HGBDT_SEED) on (X_tv, y_tv, X_te, y_te).
    Uses direct import if sklearn is available, else delegates cleanly via SKLEARN_PYTHON subprocess."""
    try:
        from sklearn.ensemble import HistGradientBoostingClassifier  # noqa: F401
        has_sklearn = True
    except ImportError:
        has_sklearn = False

    if has_sklearn:
        from sklearn.ensemble import HistGradientBoostingClassifier
        results = {}
        for name, (X_tv, y_tv, X_te, y_te) in tasks.items():
            t0 = time.time()
            clf = HistGradientBoostingClassifier(max_iter=150, random_state=HGBDT_SEED)
            clf.fit(X_tv, y_tv.astype(np.int64))
            probs = clf.predict_proba(X_te)[:, 1]
            eps = 1.0e-15
            p_clip = np.clip(probs, eps, 1.0 - eps)
            logits = np.log(p_clip / (1.0 - p_clip))
            bce = float(-np.mean(y_te * np.log(p_clip) + (1.0 - y_te) * np.log(1.0 - p_clip)))
            m = compute_test_metrics(logits, y_te, bce)
            m["wall_s"] = float(time.time() - t0)
            results[name] = m
        return results

    if not os.path.exists(SKLEARN_PYTHON):
        raise RuntimeError(f"scikit-learn unavailable in {sys.executable} and fallback {SKLEARN_PYTHON} not found")

    worker_code = """
import json, math, sys, time
import numpy as np
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

in_npz, out_json = sys.argv[1], sys.argv[2]
data = np.load(in_npz)
names = json.loads(str(data["__names__"]))
seed = int(data["__seed__"])
results = {}
for i, name in enumerate(names):
    t0 = time.time()
    X_tv = data[f"X_tv_{i}"]
    y_tv = data[f"y_tv_{i}"].astype(np.int64)
    X_te = data[f"X_te_{i}"]
    y_te = data[f"y_te_{i}"].astype(np.float64)
    clf = HistGradientBoostingClassifier(max_iter=150, random_state=seed)
    clf.fit(X_tv, y_tv)
    probs = clf.predict_proba(X_te)[:, 1]
    p_clip = np.clip(probs, 1.0e-15, 1.0 - 1.0e-15)
    logits = np.log(p_clip / (1.0 - p_clip))
    bce = float(-np.mean(y_te * np.log(p_clip) + (1.0 - y_te) * np.log(1.0 - p_clip)))
    pos = y_te > 0.5
    n1 = int(np.count_nonzero(pos))
    n0 = int(y_te.size - n1)
    ranks = stats.rankdata(logits, method="average")
    auc = float(ranks[pos].sum() - n1 * (n1 + 1) / 2.0) / float(n0 * n1)
    se_null = math.sqrt((n0 + n1 + 1.0) / (12.0 * n0 * n1))
    z_auc = (auc - 0.5) / se_null
    acc = float(np.mean((logits > 0.0) == pos))
    z_acc = (acc - 0.5) * math.sqrt(4.0 * y_te.size)
    results[name] = {
        "n0": n0, "n1": n1, "n_test": int(y_te.size),
        "auc": auc, "se_null": se_null, "z_auc": z_auc,
        "acc": acc, "z_acc": z_acc,
        "bce_test": bce, "delta_bce": math.log(2.0) - bce,
        "wall_s": float(time.time() - t0),
    }
with open(out_json, "w", encoding="utf-8") as f:
    json.dump(results, f)
"""
    names = list(tasks.keys())
    with tempfile.TemporaryDirectory(dir=OUT_DIR) as tmpdir:
        in_npz = os.path.join(tmpdir, "hgbdt_in.npz")
        out_json = os.path.join(tmpdir, "hgbdt_out.json")
        arrays = {"__names__": np.array(json.dumps(names)), "__seed__": np.array(HGBDT_SEED)}
        for i, name in enumerate(names):
            X_tv, y_tv, X_te, y_te = tasks[name]
            arrays[f"X_tv_{i}"] = X_tv
            arrays[f"y_tv_{i}"] = y_tv
            arrays[f"X_te_{i}"] = X_te
            arrays[f"y_te_{i}"] = y_te
        np.savez(in_npz, **arrays)
        proc = subprocess.run(
            [SKLEARN_PYTHON, "-B", "-c", worker_code, in_npz, out_json],
            capture_output=True, text=True, check=False,
        )
        if proc.returncode != 0:
            raise RuntimeError(f"HGBDT subprocess failed ({proc.returncode}):\n{proc.stderr}\n{proc.stdout}")
        with open(out_json, "r", encoding="utf-8") as f:
            return json.load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick timing/sanity check (K0 seed 0 + K1 + K3)")
    args = parser.parse_args()

    t_start = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[IDN-C2ST-REV1] device={device}, out_dir={OUT_DIR}", flush=True)

    ref = load_reference_stack()
    lib, s1, b5, trn, wd, E = ref["lib"], ref["s1"], ref["b5"], ref["trn"], ref["wd"], ref["E"]
    records = ref["records"]

    idx_d = np.flatnonzero(E["part"] == lib.PART_D)
    n_cls = int(idx_d.size)
    idx_p = np.flatnonzero(E["part"] == lib.PART_P)[:n_cls]
    test_sel = E["part"] == lib.PART_T
    assert n_cls == 153873 and idx_p.size == 153873

    z_single = float(stats.norm.isf(0.003))
    z_bonf = float(stats.norm.isf(1.0 - 0.997 ** (1.0 / 130.0)))
    print(f"[IDN-C2ST-REV1] n_cls={n_cls}, z_single={z_single:.4f}, z_bonf={z_bonf:.4f}", flush=True)

    # Precompute reference PART_D features once
    X0 = extract_14_features(lib, s1, E["xpt"][idx_d], E["xeta"][idx_d], E["xphi"][idx_d])

    def cand_features(cand):
        return extract_14_features(lib, s1, cand["pt"][idx_p], cand["eta"][idx_p], cand["phi"][idx_p])

    def eval_cand_mlp(X1, seed, return_perm_imp=False):
        X_tr, y_tr, X_va, y_va, X_te, y_te = make_split(X0, X1, seed)
        m, imp = train_and_eval_mlp(X_tr, y_tr, X_va, y_va, X_te, y_te, seed, device, return_perm_imp)
        return m, imp, (X_tr, y_tr, X_va, y_va, X_te, y_te)

    # ------------------------------------------------------------------ K0_null_true
    print("[K0_null_true] Evaluating I0_true...", flush=True)
    cand_i0 = s1.inject(lib, E, s1.INJECTIONS["I0_true"])
    X1_i0 = cand_features(cand_i0)
    k0_seeds = [BASE_SEED + i for i in range(1 if args.smoke else N_NULL_SEEDS)]
    k0_runs = []
    i0_base_split = None
    i0_base_metrics = None
    for idx_s, sd in enumerate(k0_seeds):
        m, _, split_data = eval_cand_mlp(X1_i0, sd, return_perm_imp=False)
        k0_runs.append({"seed": sd, **m})
        if idx_s == 0:
            i0_base_split = split_data
            i0_base_metrics = m
        print(f"  seed={sd} auc={m['auc']:.6f} z_auc={m['z_auc']:+.3f} best_ep={m['best_epoch']}", flush=True)

    k0_z = np.array([r["z_auc"] for r in k0_runs], dtype=np.float64)
    if args.smoke:
        k0_pass = abs(k0_z[0]) < 3.0
    else:
        k0_pass = bool(
            abs(k0_z[0]) < 3.0
            and -1.0 <= float(k0_z.mean()) <= 1.0
            and 0.5 <= float(k0_z.std(ddof=1)) <= 1.5
            and int(np.count_nonzero(k0_z > z_bonf)) == 0
        )
    k0_summary = {
        "seeds": k0_seeds,
        "runs": k0_runs,
        "seed0_abs_z": float(abs(k0_z[0])),
        "mean_z": float(k0_z.mean()),
        "std_z": float(k0_z.std(ddof=1)) if k0_z.size > 1 else None,
        "n_above_z_bonf": int(np.count_nonzero(k0_z > z_bonf)),
        "n_above_z_single": int(np.count_nonzero(k0_z > z_single)),
        "pass": k0_pass,
    }
    print(f"[K0_null_true] pass={k0_pass} mean_z={k0_summary['mean_z']:+.3f} std_z={k0_summary['std_z']}", flush=True)

    # ------------------------------------------------------------------ K1_gross
    print("[K1_gross] Evaluating GROSS (5x width)...", flush=True)
    cand_gross = s1.inject(lib, E, s1.GROSS)
    X1_gross = cand_features(cand_gross)
    gross_m, gross_imp, gross_split = eval_cand_mlp(X1_gross, BASE_SEED, return_perm_imp=True)
    k1_pass = bool(gross_m["auc"] > 0.65 and gross_m["z_auc"] > 50.0)
    k1_summary = {
        "seed": BASE_SEED,
        "metrics": gross_m,
        "perm_importance": gross_imp,
        "pass": k1_pass,
    }
    print(f"[K1_gross] pass={k1_pass} auc={gross_m['auc']:.6f} z_auc={gross_m['z_auc']:.2f}", flush=True)

    # ------------------------------------------------------------------ Injections (6 total)
    print("[Injections] Evaluating all 6 IDN-S1 injections...", flush=True)
    inj_results = {}
    hgbdt_tasks = {}

    for inj_name, spec in s1.INJECTIONS.items():
        if inj_name == "I0_true":
            # Compute permutation importance on seed BASE_SEED with the exact same I0_true model/split
            m_i0, imp_i0, split_i0 = eval_cand_mlp(X1_i0, BASE_SEED, return_perm_imp=True)
            assert abs(m_i0["auc"] - i0_base_metrics["auc"]) < 1e-12
            inj_results[inj_name] = {
                "seed": BASE_SEED,
                "metrics": m_i0,
                "seen_bonf": bool(m_i0["z_auc"] > z_bonf),
                "seen_single": bool(m_i0["z_auc"] > z_single),
                "perm_importance": imp_i0,
            }
            X_tr, y_tr, X_va, y_va, X_te, y_te = split_i0
        else:
            cand = s1.inject(lib, E, spec)
            X1 = cand_features(cand)
            m, imp, split = eval_cand_mlp(X1, BASE_SEED, return_perm_imp=True)
            inj_results[inj_name] = {
                "seed": BASE_SEED,
                "metrics": m,
                "seen_bonf": bool(m["z_auc"] > z_bonf),
                "seen_single": bool(m["z_auc"] > z_single),
                "perm_importance": imp,
            }
            X_tr, y_tr, X_va, y_va, X_te, y_te = split
            if inj_name == "I3_region":
                X1_i3 = X1

        X_tv = np.concatenate([X_tr, X_va], axis=0)
        y_tv = np.concatenate([y_tr, y_va], axis=0)
        hgbdt_tasks[f"inj::{inj_name}"] = (X_tv, y_tv, X_te, y_te)
        print(f"  {inj_name}: auc={inj_results[inj_name]['metrics']['auc']:.6f} "
              f"z_auc={inj_results[inj_name]['metrics']['z_auc']:+.2f} "
              f"ep={inj_results[inj_name]['metrics']['best_epoch']}/{inj_results[inj_name]['metrics']['epochs_run']} "
              f"val_bce={inj_results[inj_name]['metrics']['best_val_bce']:.6f} "
              f"seen_bonf={inj_results[inj_name]['seen_bonf']}", flush=True)

    # Add GROSS to HGBDT tasks
    Xg_tr, yg_tr, Xg_va, yg_va, Xg_te, yg_te = gross_split
    hgbdt_tasks["inj::GROSS"] = (
        np.concatenate([Xg_tr, Xg_va], axis=0),
        np.concatenate([yg_tr, yg_va], axis=0),
        Xg_te, yg_te,
    )

    # ------------------------------------------------------------------ K3_swap_symmetry
    print("[K3_swap_symmetry] Evaluating I3_region with labels 0 <-> 1...", flush=True)
    # Swap X0 <-> X1 so original PART_D becomes label=1 and I3_region becomes label=0
    X_tr_sw, y_tr_sw, X_va_sw, y_va_sw, X_te_sw, y_te_sw = make_split(X1_i3, X0, BASE_SEED)
    m_sw, _ = train_and_eval_mlp(X_tr_sw, y_tr_sw, X_va_sw, y_va_sw, X_te_sw, y_te_sw, BASE_SEED, device, False)
    auc_orig = inj_results["I3_region"]["metrics"]["auc"]
    auc_diff = abs(m_sw["auc"] - auc_orig)
    k3_pass = bool(auc_diff <= 0.01)
    k3_summary = {
        "seed": BASE_SEED,
        "auc_original": auc_orig,
        "auc_swapped": m_sw["auc"],
        "abs_diff": float(auc_diff),
        "swapped_metrics": m_sw,
        "pass": k3_pass,
    }
    print(f"[K3_swap_symmetry] pass={k3_pass} orig={auc_orig:.6f} swap={m_sw['auc']:.6f} diff={auc_diff:.6f}", flush=True)

    if args.smoke:
        hgbdt_res = run_hgbdt_batch(hgbdt_tasks)
        print("[SMOKE] HGBDT results:")
        for k, v in hgbdt_res.items():
            print(f"  {k}: auc={v['auc']:.6f} z_auc={v['z_auc']:+.2f} ({v['wall_s']:.1f}s)")
        print(f"[SMOKE] Done in {time.time() - t_start:.1f}s")
        return

    # ------------------------------------------------------------------ K2_regen + All 130 IDN-B5 models
    print("[IDN-B5 130 models] Verifying SHA-256, regeneration, and running Neural C2ST...", flush=True)
    model_rows = []
    sha_mismatches = []
    regen_mismatches = []
    max_regen_diff = 0.0

    for idx_m, rec in enumerate(records):
        t_m = time.time()
        mfile = os.path.join(P_B5, "models", rec["model"]["file"])
        got_sha = sha256_file(mfile)
        sha_ok = bool(got_sha == rec["model"]["sha256"])
        if not sha_ok:
            sha_mismatches.append({"index": idx_m, "file": rec["model"]["file"], "got": got_sha, "want": rec["model"]["sha256"]})

        gen = b5.load_model(rec["arch"], rec["seed"], mfile)
        cand = trn.generate(gen, wd["data"], E, rec["seed"] + 1000, 0)
        ro = lib.readout(E, cand, test_sel)
        regen_diff = max(abs(float(ro["width_ratio_" + c]) - float(rec["test"]["width_ratio_" + c])) for c in s1.CELLS)
        max_regen_diff = max(max_regen_diff, regen_diff)
        regen_ok = bool(regen_diff <= 1.0e-9)
        if not regen_ok:
            regen_mismatches.append({"index": idx_m, "file": rec["model"]["file"], "regen_diff": regen_diff})

        X1 = cand_features(cand)
        m, _, _ = eval_cand_mlp(X1, BASE_SEED, return_perm_imp=False)

        row = {
            "index": idx_m,
            "arch": rec["arch"],
            "training": rec["training"],
            "seed": int(rec["seed"]),
            "file": rec["model"]["file"],
            "sha_ok": sha_ok,
            "regen_diff": float(regen_diff),
            "regen_ok": regen_ok,
            "n_invalid": int(cand["n_invalid"]),
            "metrics": m,
            "seen_bonf": bool(m["z_auc"] > z_bonf),
            "seen_single": bool(m["z_auc"] > z_single),
            "wall_s": float(time.time() - t_m),
        }
        model_rows.append(row)
        if (idx_m + 1) % 10 == 0 or not row["seen_bonf"]:
            print(
                f"  [{idx_m + 1:3d}/130] {rec['arch']:6s} {rec['training']:10s} seed={rec['seed']} "
                f"auc={m['auc']:.6f} z={m['z_auc']:+7.2f} bonf={row['seen_bonf']} ({row['wall_s']:.2f}s)",
                flush=True,
            )

    k2_pass = bool(len(records) == 130 and len(sha_mismatches) == 0 and len(regen_mismatches) == 0)
    k2_summary = {
        "n_models": len(records),
        "n_sha_ok": int(sum(r["sha_ok"] for r in model_rows)),
        "n_regen_ok": int(sum(r["regen_ok"] for r in model_rows)),
        "max_regen_diff": float(max_regen_diff),
        "sha_mismatches": sha_mismatches,
        "regen_mismatches": regen_mismatches,
        "pass": k2_pass,
    }
    print(f"[K2_regen] pass={k2_pass} max_regen_diff={max_regen_diff:.3e}", flush=True)

    # ------------------------------------------------------------------ Group summaries + Rep models
    group_order = []
    for r in model_rows:
        key = (r["arch"], r["training"])
        if key not in group_order:
            group_order.append(key)

    group_summaries = []
    rep_models = {}
    missed_unpaired = []

    for r in model_rows:
        if r["training"] == "unpaired" and not r["seen_bonf"]:
            missed_unpaired.append({
                "index": r["index"],
                "arch": r["arch"],
                "training": r["training"],
                "seed": r["seed"],
                "auc": r["metrics"]["auc"],
                "z_auc": r["metrics"]["z_auc"],
                "seen_single": r["seen_single"],
            })

    for arch, training in group_order:
        grp = [r for r in model_rows if r["arch"] == arch and r["training"] == training]
        n = len(grp)
        k_bonf = int(sum(r["seen_bonf"] for r in grp))
        k_single = int(sum(r["seen_single"] for r in grp))
        aucs = [r["metrics"]["auc"] for r in grp]
        zs = [r["metrics"]["z_auc"] for r in grp]
        verdict = s1.seen_verdict(k_bonf, n)

        # Pick median-z_auc representative model in group
        grp_sorted = sorted(grp, key=lambda r: r["metrics"]["z_auc"])
        rep = grp_sorted[len(grp_sorted) // 2]
        rep_key = f"{arch}__{training}"
        rep_models[rep_key] = rep

        group_summaries.append({
            "arch": arch,
            "training": training,
            "n": n,
            "k_seen_bonf": k_bonf,
            "k_seen_single": k_single,
            "verdict_bonf": verdict,
            "auc_min": float(min(aucs)),
            "auc_median": float(np.median(aucs)),
            "auc_max": float(max(aucs)),
            "z_min": float(min(zs)),
            "z_median": float(np.median(zs)),
            "z_max": float(max(zs)),
            "rep_index": rep["index"],
            "rep_seed": rep["seed"],
        })

    # ------------------------------------------------------------------ Rep model Perm Imp + HGBDT
    print("[Rep Models] Computing 5-repeat permutation importance and preparing HGBDT...", flush=True)
    rep_results = {}
    for rep_key, rep in rep_models.items():
        rec = records[rep["index"]]
        mfile = os.path.join(P_B5, "models", rec["model"]["file"])
        gen = b5.load_model(rec["arch"], rec["seed"], mfile)
        cand = trn.generate(gen, wd["data"], E, rec["seed"] + 1000, 0)
        X1 = cand_features(cand)
        m_chk, imp, split = eval_cand_mlp(X1, BASE_SEED, return_perm_imp=True)
        assert abs(m_chk["auc"] - rep["metrics"]["auc"]) < 1e-12
        rep_results[rep_key] = {
            "index": rep["index"],
            "arch": rep["arch"],
            "training": rep["training"],
            "seed": rep["seed"],
            "metrics": m_chk,
            "perm_importance": imp,
        }
        X_tr, y_tr, X_va, y_va, X_te, y_te = split
        hgbdt_tasks[f"rep::{rep_key}"] = (
            np.concatenate([X_tr, X_va], axis=0),
            np.concatenate([y_tr, y_va], axis=0),
            X_te, y_te,
        )
        top_grp = max(imp.items(), key=lambda kv: kv[1]["mean_delta_auc"])
        print(f"  {rep_key:20s} (idx={rep['index']:3d}, seed={rep['seed']}) "
              f"z={m_chk['z_auc']:+.2f} top_group={top_grp[0]} ({top_grp[1]['mean_delta_auc']:+.5f})", flush=True)

    print(f"[HGBDT] Running CPU HistGradientBoostingClassifier(max_iter=150, random_state={HGBDT_SEED}) "
          f"on {len(hgbdt_tasks)} targets...", flush=True)
    hgbdt_results = run_hgbdt_batch(hgbdt_tasks)
    for k, v in hgbdt_results.items():
        print(f"  HGBDT {k:24s}: auc={v['auc']:.6f} z_auc={v['z_auc']:+7.2f} ({v['wall_s']:.1f}s)", flush=True)

    known_answers = {
        "K0_null_true": k0_summary,
        "K1_gross": k1_summary,
        "K2_regen": k2_summary,
        "K3_swap_symmetry": k3_summary,
        "all_pass": bool(k0_pass and k1_pass and k2_pass and k3_pass),
    }

    output = {
        "study": "IDN-C2ST-REV1",
        "device": str(device),
        "config": {
            "base_seed": BASE_SEED,
            "hgbdt_seed": HGBDT_SEED,
            "n_cls": n_cls,
            "n_train_per_class": N_TR,
            "n_val_per_class": N_VA,
            "n_test_per_class": N_TE,
            "mlp": "14 -> 128(LN+SiLU) -> 128(LN+SiLU) -> 64(LN+SiLU) -> 1",
            "optimizer": f"AdamW(lr={LR}, weight_decay={WEIGHT_DECAY})",
            "scheduler": f"CosineAnnealingLR(T_max={MAX_EPOCHS})",
            "max_epochs": MAX_EPOCHS,
            "batch_size": BATCH_SIZE,
            "patience": PATIENCE,
            "feature_names": list(FEATURE_NAMES),
            "feature_groups": {k: list(v) for k, v in FEATURE_GROUPS.items()},
            "z_single": z_single,
            "z_bonf": z_bonf,
        },
        "known_answers": known_answers,
        "injections": inj_results,
        "group_summaries": group_summaries,
        "rep_models": rep_results,
        "missed_unpaired": missed_unpaired,
        "models": model_rows,
        "hgbdt_crosscheck": hgbdt_results,
        "wall_s": float(time.time() - t_start),
    }

    out_json = os.path.join(OUT_DIR, "idn_c2st_rev1.json")
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)
    print(f"[IDN-C2ST-REV1] Wrote {out_json} in {output['wall_s']:.1f}s | all_pass={known_answers['all_pass']}", flush=True)


if __name__ == "__main__":
    main()
