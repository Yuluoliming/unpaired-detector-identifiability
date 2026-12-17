#!/usr/bin/env python
"""T7b S12: retrain the selected KSim configuration with the confirmation seeds.

PREREG_G2 v1.2 section 6.2: the selected K_sim is retrained with seeds 20261107 and
20261108; each retrain is exported, checked for torch/ORT consistency, evaluated on
the B' val split (plus the four cross-process sets for C5) and its C6 throughput is
measured with the v1.2 protocol.  The three seed verdicts must agree.

Everything is driven through the same scripts and entry points as S9/S10/S11 so the
artefacts stay comparable.  Subcommands:
  run     --seed 20261107 --config N3   (train -> export -> val/crossproc eval)
  speed   --seed 20261107 --config N3   (C6 protocol, writes S12_speed_seed<seed>.json)
  assemble --config N3                   (aggregate S12_seed_stability.json)
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
PYTHON = REPO / ".venv" / "Scripts" / "python.exe"

TRAIN = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code") / "t7b_s9_train.py"
EXPORT = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code") / "t7b_s10_export.py"
EVAL = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code") / "t7b_s11_eval.py"
CHECK = REPO / "bench" / "c6_speed.py"

SPEED_PROTOCOL = {
    "cpu": "ort CPUExecutionProvider, intra/inter threads 0 (default)",
    "gpu": "onnxruntime CUDA EP and torch CUDA, the faster one is used",
    "gate": "separate process, 10 s mean CPU load < 20% and no other compute process",
    "warmup": 3,
    "duration_s": 60,
    "window_s": 30,
    "statistic": "median throughput of the batches completed in the last 30 s",
    "prereg": "PREREG_G2 v1.2 section 4.2 C6",
}

DATASETS = ("val", "12354", "12355", "12356", "12357")


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _checkpoint_root(seed: int) -> str:
    return f"artifacts/ksim_seed{seed}"


def _run(cmd: list[str], label: str) -> int:
    print(f"[s12] {label}: {' '.join(str(c) for c in cmd)}", flush=True)
    started = time.perf_counter()
    proc = subprocess.run([str(c) for c in cmd], cwd=str(ROOT))
    elapsed = time.perf_counter() - started
    print(f"[s12] {label}: rc={proc.returncode} in {elapsed:.1f} s", flush=True)
    return proc.returncode


def cmd_run(args: argparse.Namespace) -> int:
    seed = int(args.seed)
    config = args.config
    root = _checkpoint_root(seed)
    tmp = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7b_s12_seed")
    tmp.mkdir(parents=True, exist_ok=True)
    rc = 0
    if not args.skip_train:
        rc = _run(
            [
                PYTHON, TRAIN,
                "--configs", config,
                "--seed", str(seed),
                "--out", str(tmp / f"train_{config}_{seed}.json"),
                "--artifact-dir", root,
            ],
            f"train {config} seed {seed}",
        )
        if rc != 0:
            return rc
    if not args.skip_export:
        rc = _run(
            [
                PYTHON, EXPORT,
                "--configs", config,
                "--checkpoint-dir", root,
                "--out", str(tmp / f"export_{config}_{seed}.json"),
            ],
            f"export {config} seed {seed}",
        )
        if rc != 0:
            return rc
    if not args.skip_eval:
        rc = _run(
            [
                PYTHON, EVAL,
                "--models", config,
                "--checkpoint-root", root,
                "--datasets", ",".join(DATASETS),
                "--variant", "bprime",
                "--out-dir", f"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S12_eval_seed{seed}",
                "--aggregate", str(tmp / f"matrix_{config}_{seed}.json"),
                "--jobs", "1",
            ],
            f"eval Bprime {config} seed {seed}",
        )
        if rc != 0:
            return rc
        _run(
            [
                PYTHON, EVAL,
                "--models", config,
                "--checkpoint-root", root,
                "--datasets", "val",
                "--variant", "aprime_c1",
                "--out-dir", f"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S12_eval_seed{seed}_aprime",
                "--aggregate", str(tmp / f"matrix_aprime_{config}_{seed}.json"),
                "--jobs", "1",
            ],
            f"eval Aprime C1 {config} seed {seed}",
        )
    print(f"[s12] run done for {config} seed {seed}", flush=True)
    return 0


def _spec(seed: int, config: str) -> dict:
    root = _checkpoint_root(seed)
    return {
        "schema": "t7b_c6_spec/v1",
        "models": {
            config: {
                "name": config,
                "onnx": f"{root}/{config}/model.onnx",
                "torch_class": (
                    "otus_fastsim.models.ksim:KsimCNF"
                    if config.startswith("N")
                    else "otus_fastsim.models.ksim:KsimCFM"
                ),
                "torch_loader": "from_checkpoint",
                "torch_args": [f"{root}/{config}/model.pt"],
            }
        },
    }


def _status_mark(text: str) -> None:
    status = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "T7b_STATUS.md"
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with status.open("a", encoding="utf-8") as handle:
        handle.write(f"- {stamp} {text}\n")


def cmd_speed(args: argparse.Namespace) -> int:
    seed = int(args.seed)
    config = args.config
    tmp = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7b_s12_seed")
    tmp.mkdir(parents=True, exist_ok=True)
    spec_path = tmp / f"spec_{config}_{seed}.json"
    spec_path.write_text(json.dumps(_spec(seed, config), indent=2), encoding="utf-8")
    devices: dict[str, object] = {}
    blocked = False
    for device in ("cpu", "gpu"):
        record = {"attempts": [], "result": None}
        for attempt in range(1, 13):
            check_path = tmp / f"check_{config}_{seed}_{device}_{attempt}.json"
            check = _run(
                [PYTHON, CHECK, "check", "--out", str(check_path)],
                f"idle check {config} seed {seed} {device} attempt {attempt}",
            )
            passed = False
            if check_path.is_file():
                payload = json.loads(check_path.read_text(encoding="utf-8"))
                passed = bool(payload.get("passed"))
            record["attempts"].append({"attempt": attempt, "check_rc": check, "passed": passed})
            if not passed:
                print("[s12] idle check failed, retrying in 300 s", flush=True)
                time.sleep(300)
                continue
            stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
            _status_mark(f"测速中，开始 {stamp}")
            run_path = tmp / f"run_{config}_{seed}_{device}.json"
            rc = _run(
                [
                    PYTHON, CHECK, "run",
                    "--spec-file", str(spec_path),
                    "--device", device,
                    "--out", str(run_path),
                ],
                f"speed {config} seed {seed} {device}",
            )
            _status_mark(f"测速结束 {datetime.now().strftime('%Y-%m-%d %H:%M')}")
            if rc == 0 and run_path.is_file():
                record["result"] = json.loads(run_path.read_text(encoding="utf-8"))
                break
            record["attempts"][-1]["run_rc"] = rc
        if record["result"] is None:
            blocked = True
        devices[device] = record
    payload = {
        "schema": "t7b_s12_speed/v1",
        "task": f"T7b S12: C6 throughput for {config} retrained with seed {seed}",
        "created_utc": _now(),
        "seed": seed,
        "config": config,
        "checkpoint_root": _checkpoint_root(seed),
        "protocol": SPEED_PROTOCOL,
        "spec": str(spec_path.relative_to(ROOT)).replace("\\", "/"),
        "devices": devices,
        "blocked": blocked,
    }
    out_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / f"S12_speed_seed{seed}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[s12] speed written to {out_path} (blocked={blocked})", flush=True)
    return 0


def cmd_assemble(args: argparse.Namespace) -> int:
    config = args.config
    seeds = [int(item) for item in args.seeds.split(",") if item.strip()]
    rows = []
    for seed in seeds:
        out_dir = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / f"S12_eval_seed{seed}"
        row = {
            "seed": seed,
            "config": config,
            "eval_dir": str(out_dir.relative_to(ROOT)).replace("\\", "/"),
            "datasets": {},
        }
        for dataset in DATASETS:
            path = out_dir / f"{config}__{dataset}.json"
            if not path.is_file():
                row["datasets"][dataset] = {"missing": True}
                continue
            obj = json.loads(path.read_text(encoding="utf-8"))
            cut = next(iter(obj["evaluations"]))
            ev = obj["evaluations"][cut]
            metrics = ev.get("evaluation") or {}
            summary = {name: (metrics.get(name) or {}).get("summary") for name in ("C1", "C2", "C3", "C4")}
            row["datasets"][dataset] = {
                "path": str(path.relative_to(ROOT)).replace("\\", "/"),
                "git_commit": (obj.get("git") or {}).get("commit"),
                "git_dirty": (obj.get("git") or {}).get("dirty"),
                "n_rows": ev.get("n_rows"),
                "n_a": ev.get("n_a"),
                "n_b": ev.get("n_b"),
                "C1": summary["C1"],
                "C2": summary["C2"],
                "C3": summary["C3"],
                "C4": summary["C4"],
            }
        speed_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / f"S12_speed_seed{seed}.json"
        if speed_path.is_file():
            speed = json.loads(speed_path.read_text(encoding="utf-8"))
            row["speed"] = {
                "path": str(speed_path.relative_to(ROOT)).replace("\\", "/"),
                "blocked": speed.get("blocked"),
            }
        else:
            row["speed"] = {"missing": True}
        rows.append(row)
    payload = {
        "schema": "t7b_s12_seed_stability/v1",
        "task": "T7b S12: second-layer seed stability for the selected K_sim",
        "created_utc": _now(),
        "config": config,
        "seeds": seeds,
        "rows": rows,
        "notes": [
            "Verdicts per seed are filled by the g2_eval decision run over the same baselines; PREREG_G2 v1.2 section 6.2 requires the three verdicts to agree.",
        ],
    }
    out_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b" / "S12_seed_stability.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[s12] assembled {out_path}", flush=True)
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--seed", type=int, required=True)
    run.add_argument("--config", required=True)
    run.add_argument("--skip-train", action="store_true")
    run.add_argument("--skip-export", action="store_true")
    run.add_argument("--skip-eval", action="store_true")
    speed = sub.add_parser("speed")
    speed.add_argument("--seed", type=int, required=True)
    speed.add_argument("--config", required=True)
    assemble = sub.add_parser("assemble")
    assemble.add_argument("--config", required=True)
    assemble.add_argument("--seeds", default="20261107,20261108")
    args = parser.parse_args(argv)
    if args.command == "run":
        return cmd_run(args)
    if args.command == "speed":
        return cmd_speed(args)
    return cmd_assemble(args)


if __name__ == "__main__":
    raise SystemExit(main())
