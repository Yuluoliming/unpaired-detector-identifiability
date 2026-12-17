#!/usr/bin/env python
"""T7b S7b driver: re-measure the four baselines with the PREREG_G2 v1.2 C6 protocol.

For each (model, device) pair:
  * run repo/bench/c6_speed.py check in its own process (10 s idle gate);
  * when the gate passes, write the shared STATUS marker (T8a reads it), immediately
    run repo/bench/c6_speed.py run in its own process, then clear the marker;
  * when the gate fails, wait 5 min and retry, up to 12 attempts (PREREG 4.2 C6 step 5).

The aggregation lands in verify/T7b/S7b_baseline_speed_v12.json.  The old S6
numbers and the two S6-era probes are copied in for comparison only.

Usage (workspace root):
    repo\.venv\Scripts\python.exe code\t7b_s7b_speed.py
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
PY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\.venv") / "Scripts" / "python.exe"
BENCH = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "c6_speed.py"
STATUS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "T7b_STATUS.md"
TMP = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7b_s7b_speed")
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b"

MODELS = ("B0", "B0phi", "B0e", "B5")
DEVICES = ("cpu", "gpu")
MAX_ATTEMPTS = 12
RETRY_SLEEP_S = 300


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


def append_status(text: str) -> None:
    STATUS.parent.mkdir(parents=True, exist_ok=True)
    with STATUS.open("a", encoding="utf-8") as handle:
        handle.write(text + "\n")


def _run(command, timeout: int):
    return subprocess.run(
        command, cwd=str(ROOT), capture_output=True, text=True, timeout=timeout
    )


def _read(path: Path, fallback: dict) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return dict(fallback)


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(MODELS))
    parser.add_argument("--devices", default=",".join(DEVICES))
    parser.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S7b_baseline_speed_v12.json")
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--retry-sleep", type=float, default=RETRY_SLEEP_S)
    args = parser.parse_args(argv)

    models = [item.strip() for item in args.models.split(",") if item.strip()]
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    TMP.mkdir(parents=True, exist_ok=True)
    VERIFY.mkdir(parents=True, exist_ok=True)

    payload = {
        "schema": "t7b_s7b_baseline_speed/v1",
        "task": "T7b S7b: baseline C6 speed re-measured under the PREREG_G2 v1.2 protocol",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "source": "docs/PREREG_G2.md v1.2 section 4.2 C6",
            "idle_check": "separate process; 10 s CPU busy mean < 20 %; no other compute process",
            "measurement": "separate process; 3 warm-up batches; batch 10^6; 60 s continuous; "
            "C6 = median throughput of batches completed in the last 30 s",
            "retry": "5 min between attempts, at most 12",
            "gpu": "onnxruntime CUDA and torch CUDA both attempted, faster one used",
        },
        "models": {},
        "attempts": [],
    }
    started = time.time()
    failures = 0
    for model in models:
        for device in devices:
            key = model + "__" + device
            check_path = TMP / ("check_" + key + ".json")
            run_path = TMP / ("run_" + key + ".json")
            record = {"model": model, "device": device, "attempts": [], "result": None}
            got = False
            for attempt in range(1, args.max_attempts + 1):
                check_proc = _run(
                    [str(PY), str(BENCH), "check", "--out", str(check_path)], timeout=180
                )
                check = _read(
                    check_path,
                    {
                        "passed": False,
                        "error": (check_proc.stderr or check_proc.stdout or "")[-2000:],
                    },
                )
                record["attempts"].append(
                    {
                        "attempt": attempt,
                        "at": _now(),
                        "check": check,
                        "check_returncode": check_proc.returncode,
                    }
                )
                payload["attempts"].append(
                    {"key": key, "attempt": attempt, "passed": check.get("passed")}
                )
                print(
                    "[s7b] %s attempt %d: passed=%s mean_busy=%s other=%s"
                    % (
                        key,
                        attempt,
                        check.get("passed"),
                        check.get("mean_busy_pct"),
                        [item.get("name") for item in check.get("other_compute_processes", [])],
                    ),
                    flush=True,
                )
                if not check.get("passed"):
                    if attempt < args.max_attempts:
                        time.sleep(args.retry_sleep)
                    continue

                append_status("- %s 测速中，开始 %s" % (_now(), _now()))
                try:
                    bench_proc = _run(
                        [
                            str(PY),
                            str(BENCH),
                            "run",
                            "--model",
                            model,
                            "--device",
                            device,
                            "--out",
                            str(run_path),
                        ],
                        timeout=3600,
                    )
                    bench_error = (bench_proc.stderr or "")[-4000:]
                finally:
                    append_status("- %s 测速结束 %s" % (_now(), _now()))
                result = _read(
                    run_path,
                    {"status": "error", "error": bench_error or "no output file"},
                )
                record["result"] = result
                got = result.get("status") == "ok"
                print(
                    "[s7b] %s -> status=%s c6=%s first=%s backend=%s"
                    % (
                        key,
                        result.get("status"),
                        result.get("c6_mu_per_s"),
                        result.get("first_batch_mu_per_s"),
                        result.get("chosen_backend"),
                    ),
                    flush=True,
                )
                break
            if not got:
                failures += 1
                record["status"] = "BLOCKED"
            payload["models"].setdefault(model, {})[device] = record

    payload["elapsed_s"] = round(time.time() - started, 3)
    payload["blocked"] = [
        key
        for model, entry in payload["models"].items()
        for key, item in [(model + "__" + device, record)
                          for device, record in entry.items()]
        if item.get("status") == "BLOCKED"
    ]
    payload["git"] = _git_state()
    payload["summary"] = {
        model: {
            device: {
                key: record["result"].get(key)
                for key in ("status", "c6_mu_per_s", "first_batch_mu_per_s", "chosen_backend")
            }
            for device, record in entry.items()
        }
        for model, entry in payload["models"].items()
    }
    payload["comparison_old"] = _old_numbers()
    out_path = ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[s7b] written %s (failures=%d, elapsed=%.1f s)" % (out_path, failures, payload["elapsed_s"]))
    return 0 if failures == 0 else 5


def _git_state() -> dict:
    def run(args):
        done = subprocess.run(
            ["git", "-C", str(ROOT / "repo"), *args], capture_output=True, text=True
        )
        return (done.stdout or "").strip()

    return {
        "commit": run(["rev-parse", "HEAD"]),
        "dirty": bool(run(["status", "--porcelain"])),
    }


def _old_numbers() -> dict:
    result = {"s6_speed_json": None, "probes": {}}
    s6 = VERIFY / "S6_baselines_speed.json"
    if s6.is_file():
        try:
            data = json.loads(s6.read_text(encoding="utf-8"))
            result["s6_speed_json"] = {
                "path": str(s6.relative_to(ROOT)),
                "models": {
                    name: {
                        "cpu_mu_per_s": entry.get("cpu_mu_per_s"),
                        "gpu_mu_per_s": entry.get("gpu_mu_per_s"),
                        "gpu_backend": entry.get("gpu_backend"),
                    }
                    for name, entry in (data.get("models") or {}).items()
                },
                "protocol": data.get("protocol"),
                "idle_check": {
                    "mean_busy_pct": (data.get("idle_check") or {}).get("mean_busy_pct"),
                    "max_busy_pct": (data.get("idle_check") or {}).get("max_busy_pct"),
                },
            }
        except Exception as exc:
            result["s6_speed_json"] = {"error": str(exc)}
    for name in ("speed_b0_idle", "speed_b0_noidle"):
        path = ROOT / "tmp" / (name + ".json")
        if path.is_file():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                result["probes"][name] = {
                    "path": str(path.relative_to(ROOT)),
                    "mu_per_s": data.get("mu_per_s") or data.get("c6_mu_per_s"),
                    "protocol": data.get("protocol"),
                }
            except Exception as exc:
                result["probes"][name] = {"error": str(exc)}
    return result


if __name__ == "__main__":
    raise SystemExit(main())
