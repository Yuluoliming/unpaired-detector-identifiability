#!/usr/bin/env python
"""T7b S9: train the KSIM configurations (8 cNF + 2 CFM velocity fields).

The 12 PREREG_G2 v1.2 section 3.3 configurations share one target space: the
standardised residual r / sigma68 with the standardised condition
(q, 1/pT, eta, sin(phi), cos(phi)).  cNF configurations are trained with the
negative log-likelihood of the flow; F1/F2 and F3/F4 share one velocity field
trained with the linear-path flow-matching MSE.  Training uses the Bprime train
split, a fixed 4096 minibatch, Adam with lr 1e-3 and a cosine schedule over the
30-epoch budget, and early stopping on the val loss with patience 3 (PREREG
section 3.3).  GPU utilisation and memory are sampled with nvidia-smi every
30 s for the whole run.

Outputs: checkpoints under repo/artifacts/ksim/<config>/model.pt and the run
record verify/T7b/S9_training.json.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
SRC = REPO / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from otus_fastsim.models import ksim  # noqa: E402

DERIVED = Path(r"D:\otus_program_data\otus_fastsim\derived") / "caliber_Bprime" / "ksim"
NORM_JSON = Path(r"D:\otus_program_data\otus_fastsim\derived") / "caliber_Bprime" / "ksim_normalisation_v1.json"
ARTIFACTS = REPO / "artifacts" / "ksim"
OUT_JSON = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S9_training.json"

SEED = 20261106
BATCH = 4096
MAX_EPOCHS = 30
LR = 1e-3
PATIENCE = 3
MAX_HOURS_PER_CONFIG = 8.0  # R11: per-configuration wall-clock cap; best checkpoint is kept
VAL_BATCH = 65536
TORCH_THREADS = 8
GPU_SAMPLE_S = 30.0


class GpuSampler(threading.Thread):
    def __init__(self, interval: float = GPU_SAMPLE_S) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        t0 = time.time()
        while not self._stop_event.wait(self.interval):
            util, used = None, None
            try:
                done = subprocess.run(
                    [
                        "nvidia-smi",
                        "--query-gpu=utilization.gpu,memory.used",
                        "--format=csv,noheader,nounits",
                    ],
                    capture_output=True,
                    text=True,
                    timeout=20,
                )
                line = (done.stdout or "").strip().splitlines()[0]
                util, used = [float(part.strip()) for part in line.split(",")]
            except Exception as exc:  # pragma: no cover - diagnostics only
                util, used = None, str(exc)[:120]
            self.samples.append(
                {"t": round(time.time() - t0, 3), "util_pct": util, "memory_used_mib": used}
            )

    def stop(self):
        self._stop_event.set()
        self.join(timeout=20.0)
        return self.samples


def git_state() -> dict:
    def run(args):
        done = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True
        )
        return (done.stdout or "").strip()

    return {"commit": run(["rev-parse", "HEAD"]), "dirty": bool(run(["status", "--porcelain"]))}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def gpu_info() -> dict:
    info = {
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_version": torch.__version__,
        "device_count": int(torch.cuda.device_count()),
    }
    if torch.cuda.is_available():
        info["device_name"] = torch.cuda.get_device_name(0)
        props = torch.cuda.get_device_properties(0)
        info["total_memory_mib"] = round(props.total_memory / (1024 ** 2), 1)
    try:
        done = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=20,
        )
        info["nvidia_smi"] = (done.stdout or "").strip()
    except Exception as exc:  # pragma: no cover
        info["nvidia_smi"] = "<error: %s>" % exc
    return info


def load_split(name: str):
    targets = torch.from_numpy(np.load(DERIVED / (name + "_targets_std.npy")))
    conditions = torch.from_numpy(np.load(DERIVED / (name + "_conditions_std.npy")))
    if targets.shape[0] != conditions.shape[0]:
        raise SystemExit("row mismatch in %s arrays" % name)
    return targets, conditions


def standardised_targets(raw: torch.Tensor, asinh: bool) -> torch.Tensor:
    if not asinh:
        return raw
    return torch.cat([torch.asinh(raw[:, :1]), raw[:, 1:]], dim=-1)


@torch.no_grad()
def evaluate_cnf(model, targets, conditions, device, val_batch=VAL_BATCH) -> float:
    total = 0.0
    rows = 0
    asinh = bool(model.config["asinh"])
    for start in range(0, targets.shape[0], val_batch):
        raw = targets[start:start + val_batch].to(device, non_blocking=True)
        cond = conditions[start:start + val_batch].to(device, non_blocking=True)
        y = standardised_targets(raw, asinh)
        loss = -model.log_prob_standardised(cond, y).mean()
        total += float(loss) * raw.shape[0]
        rows += raw.shape[0]
    return total / max(rows, 1)


@torch.no_grad()
def evaluate_cfm(model, targets, conditions, device, val_batch=VAL_BATCH) -> float:
    generator = torch.Generator(device=device)
    generator.manual_seed(SEED)
    total = 0.0
    rows = 0
    for start in range(0, targets.shape[0], val_batch):
        x1 = targets[start:start + val_batch].to(device, non_blocking=True)
        cond = conditions[start:start + val_batch].to(device, non_blocking=True)
        x0 = torch.randn(x1.shape, generator=generator, device=device)
        t = torch.rand((x1.shape[0], 1), generator=generator, device=device)
        x_t = (1.0 - t) * x0 + t * x1
        v = model.velocity_field(x_t, t, cond)
        loss = ((v - (x1 - x0)) ** 2).mean()
        total += float(loss) * x1.shape[0]
        rows += x1.shape[0]
    return total / max(rows, 1)


def train_one(
    name: str,
    config: dict,
    normaliser,
    device: torch.device,
    train_data,
    val_data,
    *,
    max_epochs: int,
    limit_steps: int | None,
    max_seconds: float | None = None,
) -> dict:
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    model = ksim.build_model(name, normaliser, config=config).to(device)
    model.train()
    family = str(config["family"])
    n_params = sum(parameter.numel() for parameter in model.parameters())
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    train_targets, train_conditions = train_data
    val_targets, val_conditions = val_data
    n_train = int(train_targets.shape[0])
    steps = (n_train + BATCH - 1) // BATCH
    if limit_steps is not None:
        steps = min(steps, int(limit_steps))
    history = []
    best = {"val_loss": float("inf"), "epoch": -1, "state": None}
    started = time.time()
    for epoch in range(max_epochs):
        epoch_started = time.time()
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)
        permutation = torch.randperm(n_train)
        total_loss = 0.0
        seen = 0
        for step in range(steps):
            start = step * BATCH
            index = permutation[start:start + BATCH]
            raw = train_targets[index].to(device, non_blocking=True)
            cond = train_conditions[index].to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            if family == "cnf":
                y = standardised_targets(raw, bool(config["asinh"]))
                loss = -model.log_prob_standardised(cond, y).mean()
            else:
                x1 = raw
                x0 = torch.randn_like(x1)
                t = torch.rand((x1.shape[0], 1), device=device)
                x_t = (1.0 - t) * x0 + t * x1
                v = model.velocity_field(x_t, t, cond)
                loss = ((v - (x1 - x0)) ** 2).mean()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.detach()) * index.numel()
            seen += int(index.numel())
        scheduler.step()
        train_loss = total_loss / max(seen, 1)
        if family == "cnf":
            val_loss = evaluate_cnf(model, val_targets, val_conditions, device)
        else:
            val_loss = evaluate_cfm(model, val_targets, val_conditions, device)
        peak_mib = (
            round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
            if device.type == "cuda"
            else None
        )
        entry = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "lr": float(optimizer.param_groups[0]["lr"]),
            "seconds": round(time.time() - epoch_started, 3),
            "gpu_peak_mib": peak_mib,
        }
        history.append(entry)
        print(
            "[train] %s epoch %d train %.6g val %.6g (%.1f s)"
            % (name, epoch, train_loss, val_loss, entry["seconds"]),
            flush=True,
        )
        if val_loss < best["val_loss"]:
            best = {
                "val_loss": float(val_loss),
                "epoch": epoch,
                "state": {key: value.detach().cpu().clone() for key, value in model.state_dict().items()},
            }
        elif epoch - best["epoch"] >= PATIENCE:
            print("[train] %s early stop at epoch %d" % (name, epoch), flush=True)
            break
        if limit_steps is not None:
            break
        if max_seconds is not None and (time.time() - started) >= max_seconds:
            print(
                "[train] %s hit the %.2f h per-config cap after epoch %d (best epoch %d)"
                % (name, max_seconds / 3600.0, epoch, best["epoch"]),
                flush=True,
            )
            break
    train_seconds = time.time() - started
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    model.eval()
    return {
        "model": model,
        "config": dict(config),
        "n_params": n_params,
        "history": history,
        "best_epoch": best["epoch"],
        "best_val_loss": best["val_loss"],
        "final_val_loss": history[-1]["val_loss"] if history else None,
        "epochs_run": len(history),
        "train_seconds": round(train_seconds, 3),
        "hit_time_cap": bool(max_seconds is not None and train_seconds >= max_seconds),
        "sampler": config.get("sampler"),
        "steps": config.get("steps"),
        "asinh": config.get("asinh"),
    }


def main(argv=None) -> int:
    global SEED
    parser = argparse.ArgumentParser()
    parser.add_argument("--configs", default=",".join(ksim.CONFIGS))
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-epochs", type=int, default=MAX_EPOCHS)
    parser.add_argument("--max-hours-per-config", type=float, default=MAX_HOURS_PER_CONFIG)
    parser.add_argument("--limit-steps", type=int, default=None)
    parser.add_argument("--out", default=str(OUT_JSON))
    parser.add_argument("--artifact-dir", default=str(ARTIFACTS))
    parser.add_argument("--resume", action="store_true", help="reuse configs already recorded in --out")
    parser.add_argument("--sample-gpu", action="store_true", default=True)
    parser.add_argument("--no-sample-gpu", dest="sample_gpu", action="store_false")
    args = parser.parse_args(argv)

    SEED = int(args.seed)

    torch.set_num_threads(TORCH_THREADS)
    requested = args.device
    cpu_fallback = False
    if requested.startswith("cuda") and not torch.cuda.is_available():
        requested = "cpu"
        cpu_fallback = True
    device = torch.device(requested)

    load_started = time.time()
    normaliser = ksim.load_normalisation(NORM_JSON)
    train_data = load_split("train")
    val_data = load_split("val")
    load_seconds = round(time.time() - load_started, 3)

    names = [item.strip() for item in args.configs.split(",") if item.strip()]
    for name in names:
        if name not in ksim.CONFIGS:
            raise SystemExit("unknown config %r; known: %s" % (name, sorted(ksim.CONFIGS)))
    # F1/F2 and F3/F4 share the velocity field: train once per group.
    done_groups: dict[tuple[str, str], dict] = {}
    payload = {
        "schema": "t7b_s9_training/v1",
        "task": "T7b S9: KSIM training (PREREG_G2 v1.2 section 3.3)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "seed": SEED,
            "batch": BATCH,
            "optimizer": "Adam",
            "lr": LR,
            "lr_schedule": "CosineAnnealingLR over the epoch budget",
            "max_epochs": args.max_epochs,
            "max_hours_per_config": args.max_hours_per_config,
            "early_stopping": "val loss, patience %d" % PATIENCE,
            "cnf_loss": "mean negative log-likelihood of the standardised (optionally asinh) target",
            "cfm_loss": "linear-path conditional flow-matching MSE between the velocity field and x1 - x0",
            "limit_steps": args.limit_steps,
            "torch_num_threads": TORCH_THREADS,
            "dataloader_workers": 0,
            "gpu_sample_seconds": GPU_SAMPLE_S,
        },
        "data": {
            "normalisation_json": str(NORM_JSON.relative_to(ROOT)),
            "normalisation_sha256": sha256_file(NORM_JSON),
            "arrays_dir": str(DERIVED.relative_to(ROOT)),
            "n_train": int(train_data[0].shape[0]),
            "n_val": int(val_data[0].shape[0]),
            "load_seconds": load_seconds,
        },
        "gpu": gpu_info(),
        "requested_device": requested,
        "device_used": str(device),
        "cpu_fallback": cpu_fallback,
        "git": git_state(),
        "configs": {},
        "shared_training": [],
        "gpu_trace": [],
        "notes": [
            "PREREG_G2 v1.2 section 3.3 fixes the optimiser, lr, batch size, epoch budget and early stopping; it does not name the cNF/CFM losses, so the standard losses are used and recorded here.",
            "No DataLoader is used: the standardised arrays are moved to the device once and minibatches are index copies, so num_workers is irrelevant.",
            "GpuSampler samples nvidia-smi every 30 s; per-config GPU utilisation is derived from the samples inside that config's window.",
        ],
    }
    resumed: dict[str, dict] = {}
    if args.resume:
        out_path = Path(args.out)
        if out_path.is_file():
            try:
                previous = json.loads(out_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                previous = {}
            for previous_name, record in (previous.get("configs") or {}).items():
                if record.get("epochs_run") and (record.get("checkpoint") or {}).get("path"):
                    resumed[previous_name] = record
            payload["configs"].update(resumed)
            payload["shared_training"] = list(previous.get("shared_training") or [])
            print("[train] resume: %d configuration(s) already recorded (%s)"
                  % (len(resumed), ", ".join(sorted(resumed))), flush=True)

    sampler = GpuSampler() if args.sample_gpu else None
    if sampler is not None:
        sampler.start()
    run_started = time.time()
    try:
        for name in names:
            if name in resumed:
                print("[train] %s already trained; reusing %s"
                      % (name, resumed[name]["checkpoint"]["path"]), flush=True)
                continue
            config = {**ksim.CONFIGS[name], "name": name}
            family = config["family"]
            group = None
            if family == "cfm":
                for pair in ksim.CFM_SHARED_TRAINING:
                    if name in pair:
                        group = pair
                        break
            if group is not None and group in done_groups:
                trained = done_groups[group]
                model = trained["model"]
                config_model = ksim.build_model(
                    name, normaliser, config={**config, "name": name}
                )
                config_model.load_state_dict(model.state_dict())
                result = dict(trained["result"])
                result.update({"model": config_model, "config": dict(config)})
                result["shared_group"] = list(group)
                result["shared_with"] = [item for item in group if item != name]
                result["reused_training"] = True
                result["sampler"] = config.get("sampler")
                result["steps"] = config.get("steps")
            else:
                result = train_one(
                    name,
                    config,
                    normaliser,
                    device,
                    train_data,
                    val_data,
                    max_epochs=args.max_epochs,
                    limit_steps=args.limit_steps,
                    max_seconds=(
                        args.max_hours_per_config * 3600.0
                        if args.max_hours_per_config
                        else None
                    ),
                )
                result["shared_group"] = list(group) if group is not None else None
                result["shared_with"] = (
                    [item for item in group if item != name] if group is not None else []
                )
                result["reused_training"] = False
                if group is not None:
                    done_groups[group] = {"model": result["model"], "result": {k: v for k, v in result.items() if k != "model"}}
            artifacts = Path(args.artifact_dir).resolve() / name
            checkpoint = artifacts / "model.pt"
            ksim.save_checkpoint(
                checkpoint,
                result["model"].cpu(),
                training={
                    "name": name,
                    "seed": SEED,
                    "best_epoch": result["best_epoch"],
                    "best_val_loss": result["best_val_loss"],
                    "epochs_run": result["epochs_run"],
                    "family": family,
                    "shared_group": result["shared_group"],
                    "git": payload["git"],
                },
            )
            record = {
                "family": family,
                "config": result["config"],
                "n_params": int(result["n_params"]),
                "seed": SEED,
                "device": str(device),
                "epochs_run": int(result["epochs_run"]),
                "best_epoch": int(result["best_epoch"]),
                "best_val_loss": float(result["best_val_loss"]),
                "final_val_loss": float(result["final_val_loss"]) if result["final_val_loss"] is not None else None,
                "stopped_early": bool(result["epochs_run"] < args.max_epochs),
                "history": result["history"],
                "train_seconds": float(result["train_seconds"]),
                "hit_time_cap": bool(result.get("hit_time_cap")),
                "shared_group": result["shared_group"],
                "shared_with": result["shared_with"],
                "reused_training": bool(result["reused_training"]),
                "sampler": result.get("sampler"),
                "steps": result.get("steps"),
                "asinh": result.get("asinh"),
                "checkpoint": {
                    "path": str(checkpoint.relative_to(ROOT)) if checkpoint.is_relative_to(ROOT) else str(checkpoint),
                    "size_bytes": int(checkpoint.stat().st_size),
                    "sha256": sha256_file(checkpoint),
                },
            }
            payload["configs"][name] = record
            if result["shared_group"] is not None and not result["reused_training"]:
                payload["shared_training"].append(
                    {
                        "group": result["shared_group"],
                        "trained_config": name,
                        "train_seconds": record["train_seconds"],
                        "epochs_run": record["epochs_run"],
                        "best_epoch": record["best_epoch"],
                    }
                )
            print(
                "[train] saved %s (epochs %d, best %d, val %.6g, %.1f s)"
                % (name, record["epochs_run"], record["best_epoch"], record["best_val_loss"], record["train_seconds"]),
                flush=True,
            )
            # Write after every configuration so an interrupted multi-hour run still
            # leaves a usable JSON next to the checkpoints.
            _partial = Path(args.out)
            _partial.parent.mkdir(parents=True, exist_ok=True)
            _partial.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    finally:
        trace = sampler.stop() if sampler is not None else []
        payload["gpu_trace"] = trace
    payload["timing_seconds"] = {
        "data_load": load_seconds,
        "train_total": round(time.time() - run_started, 3),
        "total": round(time.time() - run_started + load_seconds, 3),
    }
    utils = [item["util_pct"] for item in payload["gpu_trace"] if item.get("util_pct") is not None]
    payload["gpu_summary"] = {
        "n_samples": len(utils),
        "mean_util_pct": float(np.mean(utils)) if utils else None,
        "median_util_pct": float(np.median(utils)) if utils else None,
        "max_memory_used_mib": max(
            [item["memory_used_mib"] for item in payload["gpu_trace"]
             if isinstance(item.get("memory_used_mib"), (int, float))],
            default=None,
        ),
    }
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "out": str(out_path),
                "train_total_s": payload["timing_seconds"]["train_total"],
                "gpu_median_util_pct": payload["gpu_summary"]["median_util_pct"],
                "configs": len(payload["configs"]),
            },
            ensure_ascii=False,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())