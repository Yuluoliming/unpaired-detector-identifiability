"""Train the production response model R(y|x) on SYNTHETIC paired data.

    python code/response/train.py --family mdn_gauss --n-pairs 150000 --epochs 20

Data: paired muon measurements produced by code/otus_core/detector.py, with the
detector parameters taken from results/response/anchor_calibration.json (the
Lead's real-data resonance anchors) when that file exists, else the upstream
defaults.  These are SYNTHETIC pairs, never real paired data.

Reproducibility: seeds, full resolved config, n_pairs and the detector override
are written into results/response/runs/<run_id>/ together with the checkpoint.
"""
from __future__ import annotations

import argparse
import copy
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
RUNS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response" / "runs"
ANCHOR_FILE = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "response" / "anchor_calibration.json"

DEFAULT_TRAIN = dict(
    n_pairs=150_000, val_frac=0.10, batch_size=4096, lr=2.0e-3,
    weight_decay=1.0e-4, epochs=20, eval_every=4, seed=0,
    device="auto", flip_loss_weight=1.0, run_id=None,
)


def _deep_merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def default_config() -> dict:
    det = DetectorConfig().to_dict()
    provenance = "otus_core.detector.DetectorConfig defaults"
    if ANCHOR_FILE.exists():
        try:
            anchor = json.loads(ANCHOR_FILE.read_text(encoding="utf-8"))
            det = _deep_merge(det, anchor["override"])
            provenance = f"anchored override from {ANCHOR_FILE.name}"
        except Exception as exc:  # pragma: no cover
            print(f"[warn] could not read anchor override: {exc}")
    return {
        "detector": det,
        "detector_provenance": provenance,
        "truth": TruthSpec().to_dict(),
        "model": ModelConfig().to_dict(),
        "train": copy.deepcopy(DEFAULT_TRAIN),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, default=None, help="JSON overriding any config block")
    ap.add_argument("--family", default=None,
                    choices=["mdn_gauss", "mdn_studentt", "flow_maf"])
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--out-root", type=Path, default=RUNS)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()

    cfg = default_config()
    if args.config is not None:
        cfg = _deep_merge(cfg, json.loads(args.config.read_text(encoding="utf-8")))
    tr = cfg["train"]
    if args.family:
        cfg["model"]["family"] = args.family
    if args.n_pairs is not None:
        tr["n_pairs"] = int(args.n_pairs)
    if args.epochs is not None:
        tr["epochs"] = int(args.epochs)
    if args.seed is not None:
        tr["seed"] = int(args.seed)
    if args.device is not None:
        tr["device"] = args.device
    if args.run_id:
        tr["run_id"] = args.run_id
    family = cfg["model"]["family"]
    run_id = tr.get("run_id") or f"{family}_n{tr['n_pairs']}_s{tr['seed']}"
    run_dir = args.out_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    if tr["device"] == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = tr["device"]
    torch.manual_seed(int(tr["seed"]))
    np.random.seed(int(tr["seed"]))
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    t_start = time.time()
    det_cfg = DetectorConfig.from_dict(cfg["detector"])
    truth_spec = TruthSpec.from_dict(cfg["truth"])
    pairs = make_pairs(det_cfg, truth_spec, int(tr["n_pairs"]), int(tr["seed"]))
    n = pairs["a"].size
    rng = np.random.default_rng(int(tr["seed"]) + 555)
    perm = rng.permutation(n)
    n_val = max(1000, int(tr["val_frac"] * n))
    idx_val, idx_tr = perm[:n_val], perm[n_val:]
    print(f"[data] synthetic pairs={n:,} train={idx_tr.size:,} val={idx_val.size:,} "
          f"pass_frac={pairs['pass_'].mean():.3f} "
          f"flip_frac={pairs['flip'].mean():.4f} ({time.time()-t_start:.1f}s)")

    def to_x(idx):
        return torch.tensor(
            np.stack([pairs["pt"][idx], pairs["eta"][idx], pairs["q"][idx]], axis=1),
            dtype=torch.float32)

    def to_r(idx):
        return torch.tensor(
            np.stack([pairs["a"][idx], pairs["b"][idx], pairs["c"][idx]], axis=1),
            dtype=torch.float32)

    x_tr, r_tr = to_x(idx_tr), to_r(idx_tr)
    flip_tr = torch.tensor(pairs["flip"][idx_tr].astype(np.float32))
    x_va, r_va = to_x(idx_val), to_r(idx_val)
    flip_va = torch.tensor(pairs["flip"][idx_val].astype(np.float32))

    logpt = np.log(pairs["pt"][idx_tr])
    xnorm = {"mu_logpt": float(logpt.mean()), "sd_logpt": float(logpt.std()),
             "mu_eta": float(pairs["eta"][idx_tr].mean()),
             "sd_eta": float(pairs["eta"][idx_tr].std())}
    mcfg = ModelConfig.from_dict(cfg["model"])
    model = ResponseModel(mcfg, xnorm, meta={"run_id": run_id,
                                             "detector_provenance": cfg["detector_provenance"]})
    model.to(device)
    n_params = sum(p.numel() for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=float(tr["lr"]),
                            weight_decay=float(tr["weight_decay"]))
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(
        opt, T_max=max(1, int(tr["epochs"])), eta_min=float(tr["lr"]) * 0.02)
    gen = torch.Generator().manual_seed(int(tr["seed"]) + 7)
    batch = int(tr["batch_size"])
    history = []
    t_train = time.time()
    for epoch in range(1, int(tr["epochs"]) + 1):
        model.train()
        order = torch.randperm(x_tr.shape[0], generator=gen)
        ep_loss, ep_flip, nb = 0.0, 0.0, 0
        for s in range(0, x_tr.shape[0], batch):
            b = order[s:s + batch]
            xb, rb = x_tr[b].to(device), r_tr[b].to(device)
            fl = flip_tr[b].to(device)
            opt.zero_grad(set_to_none=True)
            nll = -model.log_prob_resid(rb, xb).mean()
            if model.flip_head is not None:
                logits = model.flip_head(model._xemb(xb)).squeeze(-1)
                flip_loss = F.binary_cross_entropy_with_logits(logits, fl)
            else:
                flip_loss = torch.zeros((), device=device)
            loss = nll + float(tr["flip_loss_weight"]) * flip_loss
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            ep_loss += float(nll.detach()) * b.numel()
            ep_flip += float(flip_loss.detach()) * b.numel()
            nb += b.numel()
        sched.step()
        epoch_nll = ep_loss / max(nb, 1)
        if epoch % int(tr["eval_every"]) == 0 or epoch == int(tr["epochs"]):
            model.eval()
            with torch.no_grad():
                va_nll = float(-model.log_prob_resid(r_va.to(device), x_va.to(device)).mean())
            dt = time.time() - t_train
            history.append({"epoch": epoch, "train_nll": epoch_nll,
                            "val_nll": va_nll, "flip_bce": ep_flip / max(nb, 1),
                            "lr": float(sched.get_last_lr()[0]), "elapsed_s": dt})
            print(f"[epoch {epoch:3d}] train_nll={epoch_nll: .6f} val_nll={va_nll: .6f} "
                  f"flip_bce={ep_flip/max(nb,1):.3e} t={dt:.1f}s", flush=True)
        else:
            print(f"[epoch {epoch:3d}] train_nll={epoch_nll: .6f} t={time.time()-t_train:.1f}s",
                  flush=True)
    total_s = time.time() - t_start
    train_s = time.time() - t_train

    model.save(run_dir / "model.pt")
    meta = {
        "run_id": run_id, "family": family, "n_pairs": n, "n_train": int(idx_tr.size),
        "n_val": int(idx_val.size), "seed": int(tr["seed"]), "device": device,
        "n_parameters": int(n_params), "train_wall_s": float(train_s),
        "total_wall_s": float(total_s), "epochs": int(tr["epochs"]),
        "train_nll_final": history[-1]["train_nll"] if history else None,
        "val_nll_final": history[-1]["val_nll"] if history else None,
        "pass_frac": float(pairs["pass_"].mean()), "flip_frac": float(pairs["flip"].mean()),
        "synthetic_pairs": True,
        "honesty": "paired data are SYNTHETIC (otus_core.detector); no real pairing exists",
        "detector_provenance": cfg["detector_provenance"],
    }
    (run_dir / "metrics.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    (run_dir / "history.json").write_text(json.dumps(history, indent=1), encoding="utf-8")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=1), encoding="utf-8")
    print(f"[done] saved {run_dir/'model.pt'}  train_wall={train_s:.1f}s total={total_s:.1f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
