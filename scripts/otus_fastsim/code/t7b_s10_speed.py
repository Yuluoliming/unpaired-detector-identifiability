#!/usr/bin/env python
"""T7b S10 speed driver: C6 throughput for the twelve KSIM configurations.

Same protocol as code/t7b_s7b_speed.py (PREREG_G2 v1.2 section 4.2 C6): for each
(model, device) pair run the idle check in its own process, and when it passes
write the shared STATUS marker, immediately run the throughput measurement in a
second process (3 warm-ups, batch 10^6, 60 s continuous, median of the batches
completed in the last 30 s), then clear the marker.  A failing gate retries after
5 minutes, up to 12 times.

The results are merged into verify/T7b/S10_export_speed.json as the "speed"
block; the export/consistency block written by code/t7b_s10_export.py is kept.

Usage (workspace root):
    repo\.venv\Scripts\python.exe code\t7b_s10_speed.py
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
PY = REPO / ".venv" / "Scripts" / "python.exe"
BENCH = REPO / "bench" / "c6_speed.py"
STATUS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\docs\otus_fastsim\docs") / "T7b_STATUS.md"
TMP = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7b_s10_speed")
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7b"
OUT_JSON = VERIFY / "S10_export_speed.json"
SPEC_JSON = TMP / "ksim_spec.json"

if str(REPO / "src") not in sys.path:
    sys.path.insert(0, str(REPO / "src"))

from otus_fastsim.models import ksim  # noqa: E402

NAMES = tuple(ksim.CONFIGS)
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


def build_spec() -> dict:
    models = []
    for name in NAMES:
        config = ksim.CONFIGS[name]
        class_name = "KsimCNF" if config["family"] == "cnf" else "KsimCFM"
        models.append(
            {
                "name": name,
                "onnx": "artifacts/ksim/%s/model.onnx" % name,
                "torch": {
                    "class": "otus_fastsim.models.ksim:%s" % class_name,
                    "loader": "from_checkpoint",
                    "args": ["artifacts/ksim/%s/model.pt" % name],
                },
            }
        )
    return {"models": models}


def _git_state() -> dict:
    def run(args):
        done = subprocess.run(
            ["git", "-C", str(REPO), *args], capture_output=True, text=True
        )
        return (done.stdout or "").strip()

    return {
        "commit": run(["rev-parse", "HEAD"]),
        "dirty": bool(run(["status", "--porcelain"])),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", default=",".join(NAMES))
    parser.add_argument("--devices", default=",".join(DEVICES))
    parser.add_argument("--max-attempts", type=int, default=MAX_ATTEMPTS)
    parser.add_argument("--retry-sleep", type=float, default=RETRY_SLEEP_S)
    parser.add_argument("--out", default=str(OUT_JSON))
    args = parser.parse_args(argv)

    models = [item.strip() for item in args.models.split(",") if item.strip()]
    devices = [item.strip() for item in args.devices.split(",") if item.strip()]
    TMP.mkdir(parents=True, exist_ok=True)
    VERIFY.mkdir(parents=True, exist_ok=True)
    spec = build_spec()
    missing = [item["name"] for item in spec["models"] if not (REPO / item["onnx"]).is_file()]
    if missing:
        raise SystemExit("missing ONNX models (run code/t7b_s10_export.py first): %s" % missing)
    SPEC_JSON.write_text(json.dumps(spec, indent=2), encoding="utf-8")

    out_path = Path(args.out)
    existing = {}
    if out_path.is_file():
        try:
            existing = json.loads(out_path.read_text(encoding="utf-8"))
        except Exception:
            existing = {}
    speed = {
        "schema": "t7b_s10_speed/v1",
        "task": "T7b S10: KSIM C6 throughput under the PREREG_G2 v1.2 protocol",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "protocol": {
            "source": "docs/PREREG_G2.md v1.2 section 4.2 C6",
            "idle_check": "separate process; 10 s CPU busy mean < 20 %; no other compute process",
            "measurement": "separate process; 3 warm-up batches; batch 10^6; 60 s continuous; "
            "C6 = median throughput of batches completed in the last 30 s",
            "retry": "5 min between attempts, at most 12",
            "gpu": "onnxruntime CUDA and torch CUDA both attempted, faster one used",
        },
        "spec_file": str(SPEC_JSON.relative_to(ROOT)),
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
                speed["attempts"].append(
                    {"key": key, "attempt": attempt, "passed": check.get("passed")}
                )
                print(
                    "[s10] %s attempt %d: passed=%s mean_busy=%s other=%s"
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
                            "--spec-file",
                            str(SPEC_JSON),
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
                    "[s10] %s -> status=%s c6=%s first=%s backend=%s"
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
            speed["models"].setdefault(model, {})[device] = record

    speed["elapsed_s"] = round(time.time() - started, 3)
    speed["blocked"] = [
        key
        for model, entry in speed["models"].items()
        for key, item in [(model + "__" + device, record) for device, record in entry.items()]
        if item.get("status") == "BLOCKED"
    ]
    speed["git"] = _git_state()
    speed["summary"] = {
        model: {
            device: {
                key: record["result"].get(key)
                for key in ("status", "c6_mu_per_s", "first_batch_mu_per_s", "chosen_backend")
            }
            for device, record in entry.items()
        }
        for model, entry in speed["models"].items()
    }
    existing["speed"] = speed
    existing.setdefault("schema", "t7b_s10_export_speed/v1")
    out_path.write_text(json.dumps(existing, indent=2, ensure_ascii=False), encoding="utf-8")
    print("[s10] written %s (failures=%d, elapsed=%.1f s)" % (out_path, failures, speed["elapsed_s"]))
    return 0 if failures == 0 else 5


if __name__ == "__main__":
    raise SystemExit(main())
