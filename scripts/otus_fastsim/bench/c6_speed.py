#!/usr/bin/env python
"""T7b C6 speed measurement, PREREG_G2 v1.2 section 4.2.

Two subcommands, deliberately executed as two separate processes:

  check --out FILE
      Machine-idle gate: sample the system CPU busy fraction for 10 s
      (GetSystemTimes, 1 s intervals) and scan the process table for other
      compute processes (python / Rscript / Matlab / Julia / SQL Server), not
      counting this process and its ancestors.  Pass when the mean busy
      fraction is < 20 % and no other compute process exists.  Exit 0 on pass,
      2 otherwise.  The evidence (samples, processes, power scheme, GPU
      snapshot) is written to FILE.

  run --model NAME --device cpu|gpu --out FILE [--spec-file FILE]
      Warm up 3 batches of 10^6 muons, then infer continuously for 60 s.
      C6 = median throughput of the batches completed in the last 30 s
      (v1.2 steady-state protocol; the start-up value is recorded but is only
      informational).  CPU: onnxruntime CPUExecutionProvider with the default
      intra/inter-op thread counts.  GPU: onnxruntime CUDA and torch CUDA are
      both attempted with device-resident inputs; the faster one becomes the
      C6 value.  The load trace, power scheme, first measured batch and both
      GPU attempts are recorded.  Exit 0 when a value was obtained, 4 if not.

Model specifications live in BASELINE_MODELS (the four v2 baselines) and can
be extended or overridden with --spec-file (JSON: {"models": [spec, ...]}).
Each spec is {"name", "onnx", "torch": {"class": "module:Attr", "loader":
"from_artifacts", "args": [...]}}; torch args are resolved against the repo
root.
"""
from __future__ import annotations

import argparse
import ctypes
import importlib
import json
import os
import statistics
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKSPACE = REPO_ROOT.parent
SRC = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

BATCH = 1_000_000
WARMUP = 3
DURATION_S = 60.0
WINDOW_S = 30.0
SEED = 20261106
IDLE_SECONDS = 10.0
IDLE_INTERVAL_S = 1.0
IDLE_THRESHOLD_PCT = 20.0
CPU_MIN = 1e5
GPU_MIN = 1e6

COMPUTE_NAMES = {
    "python.exe",
    "pythonw.exe",
    "py.exe",
    "rscript.exe",
    "matlab.exe",
    "julia.exe",
    "sqlservr.exe",
}

BASELINE_MODELS = (
    {
        "name": "B0",
        "onnx": "artifacts/b0_gauss_io_v2.onnx",
        "torch": {
            "class": "otus_fastsim.models.b0_gauss:B0Gauss",
            "loader": "from_params_json",
            "args": ["artifacts/b0_gauss_params_v2.json"],
        },
    },
    {
        "name": "B0phi",
        "onnx": "artifacts/b0phi_gauss_io_v2.onnx",
        "torch": {
            "class": "otus_fastsim.models.b0phi_gauss:B0phiGauss",
            "loader": "from_params_json",
            "args": ["artifacts/b0phi_params_v2.json"],
        },
    },
    {
        "name": "B0e",
        "onnx": "artifacts/b0e_empirical_io_v2.onnx",
        "torch": {
            "class": "otus_fastsim.models.b0e_empirical:B0eEmpirical",
            "loader": "from_artifacts",
            "args": [
                "artifacts/b0e_quantiles_v2.npz",
                "artifacts/b0e_quantiles_v2.json",
            ],
        },
    },
    {
        "name": "B5",
        "onnx": "artifacts/b5_refine_io_v2.onnx",
        "torch": {
            "class": "otus_fastsim.models.b5_refine:B5Refine",
            "loader": "from_artifacts",
            "args": [
                "artifacts/b5_refine_v2.pt",
                "artifacts/b0e_quantiles_v2.npz",
                "artifacts/b0e_quantiles_v2.json",
            ],
        },
    },
)


class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _ft_to_int(ft):
    return (ft.dwHighDateTime << 32) + ft.dwLowDateTime


def _system_times():
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    )
    return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)


def _busy_fraction(prev, cur):
    idle_prev, kern_prev, user_prev = prev
    idle_cur, kern_cur, user_cur = cur
    total = (kern_cur - kern_prev) + (user_cur - user_prev)
    if total <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (idle_cur - idle_prev) / total))


class LoadSampler(threading.Thread):
    """Record the system-wide CPU busy fraction every second."""

    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        prev = _system_times()
        t0 = time.time()
        while not self._stop_event.wait(self.interval):
            cur = _system_times()
            busy = _busy_fraction(prev, cur)
            prev = cur
            self.samples.append(
                {"t": round(time.time() - t0, 3), "busy_pct": round(100.0 * busy, 3)}
            )

    def stop(self):
        self._stop_event.set()
        self.join(timeout=5.0)
        return self.samples


class GpuSampler(threading.Thread):
    """Record nvidia-smi utilisation every few seconds."""

    def __init__(self, interval: float = 5.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        t0 = time.time()
        while not self._stop_event.wait(self.interval):
            self.samples.append({"t": round(time.time() - t0, 3), "util_pct": _gpu_util()})

    def stop(self):
        self._stop_event.set()
        self.join(timeout=10.0)
        return self.samples


def _ps(command: str, timeout: int = 120) -> str:
    try:
        done = subprocess.run(
            ["powershell", "-NoProfile", "-Command", command],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return (done.stdout or "").strip()
    except Exception as exc:
        return "<error: %s>" % exc


def _power_mode() -> str:
    text = _ps("powercfg /getactivescheme")
    if text.startswith("Power Scheme GUID:"):
        return text.split(":", 1)[1].strip()
    return text


def _gpu_util():
    text = _ps("nvidia-smi --query-gpu=utilization.gpu --format=csv,noheader,nounits")
    try:
        return float(text.splitlines()[0].strip())
    except Exception:
        return None


def _gpu_snapshot() -> dict:
    text = _ps(
        "nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu "
        "--format=csv,noheader"
    )
    return {"nvidia_smi": text.splitlines() if text else []}


def _process_table():
    command = (
        "Get-CimInstance Win32_Process | ForEach-Object { "
        "\"$($_.ProcessId)|$($_.ParentProcessId)|$($_.Name)|$($_.CommandLine)\" }"
    )
    text = _ps(command)
    rows = []
    for line in text.splitlines():
        parts = line.split("|", 3)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        rows.append(
            {
                "pid": pid,
                "ppid": ppid,
                "name": parts[2],
                "cmd": parts[3] if len(parts) > 3 else "",
            }
        )
    return rows


def _ancestors(pid: int, table) -> set:
    by_pid = {row["pid"]: row for row in table}
    seen = set()
    current = pid
    while current in by_pid and current not in seen:
        seen.add(current)
        current = by_pid[current]["ppid"]
    return seen


def _other_compute(table, own):
    return [
        {"pid": row["pid"], "name": row["name"], "cmd": row["cmd"]}
        for row in table
        if row["pid"] not in own and row["name"].lower() in COMPUTE_NAMES
    ]


def _environment() -> dict:
    import onnxruntime as ort

    payload = {
        "python": sys.version.split()[0],
        "onnxruntime": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "cpu_count": os.cpu_count(),
    }
    try:
        from importlib.metadata import version

        payload["torch"] = version("torch")
        payload["zuko"] = version("zuko")
    except Exception:
        pass
    payload["gpu"] = _gpu_snapshot()
    return payload


def _git_state() -> dict:
    def run(args):
        done = subprocess.run(
            ["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True
        )
        return (done.stdout or "").strip()

    return {
        "commit": run(["rev-parse", "HEAD"]),
        "dirty": bool(run(["status", "--porcelain"])),
    }


def make_inputs(n: int, rng) -> dict:
    q = np.where(rng.random(n) < 0.5, -1, 1).astype(np.int8)
    pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    return {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}


def run_measurement(call, *, batch, warmup, duration, window, sample_gpu=False) -> dict:
    """Warm up, then run the callable continuously for the given duration."""
    load = LoadSampler()
    gpu = GpuSampler() if sample_gpu else None
    load.start()
    if gpu is not None:
        gpu.start()
    try:
        warmup_s = []
        for _ in range(warmup):
            t0 = time.perf_counter()
            call()
            warmup_s.append(time.perf_counter() - t0)
        t_start = time.perf_counter()
        batches = []
        while True:
            t0 = time.perf_counter()
            call()
            t1 = time.perf_counter()
            batches.append((t0 - t_start, t1 - t0))
            if t1 - t_start >= duration:
                break
        total_s = batches[-1][0] + batches[-1][1]
    finally:
        load_samples = load.stop()
        gpu_samples = gpu.stop() if gpu is not None else []
    cutoff = total_s - window
    window_batches = [item for item in batches if item[0] + item[1] >= cutoff]
    window_mu = [batch / dt for _, dt in window_batches]
    all_mu = [batch / dt for _, dt in batches]
    busy = [sample["busy_pct"] for sample in load_samples]
    return {
        "warmup": warmup,
        "warmup_s": [round(value, 6) for value in warmup_s],
        "batch": batch,
        "duration_target_s": duration,
        "window_s": window,
        "total_s": round(total_s, 6),
        "n_batches": len(batches),
        "n_batches_in_window": len(window_batches),
        "window_start_s": round(cutoff, 6),
        "first_batch_mu_per_s": float(batch / batches[0][1]),
        "first_batch_s": round(batches[0][1], 6),
        "c6_mu_per_s": float(statistics.median(window_mu)),
        "full_median_mu_per_s": float(statistics.median(all_mu)),
        "window_mu_per_s": [round(value, 3) for value in window_mu],
        "min_batch_mu_per_s": float(min(all_mu)),
        "max_batch_mu_per_s": float(max(all_mu)),
        "load": {
            "samples_busy_pct": busy,
            "mean_busy_pct": float(np.mean(busy)) if busy else None,
            "max_busy_pct": float(np.max(busy)) if busy else None,
        },
        "gpu_util": {
            "samples": gpu_samples,
            "mean_util_pct": (
                float(np.mean([s["util_pct"] for s in gpu_samples if s["util_pct"] is not None]))
                if gpu_samples
                else None
            ),
        },
    }


def load_model_specs(path):
    specs = {model["name"]: dict(model) for model in BASELINE_MODELS}
    if path:
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        entries = payload.get("models", payload) if isinstance(payload, dict) else payload
        for entry in entries:
            specs[entry["name"]] = dict(entry)
    return specs


def _ort_dll_shim() -> dict:
    import torch

    lib = Path(torch.__file__).resolve().parent / "lib"
    info = {"torch_lib": str(lib), "exists": lib.is_dir()}
    if lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    return info


def _load_torch_model(spec):
    module_name, attr = spec["torch"]["class"].split(":", 1)
    cls = getattr(importlib.import_module(module_name), attr)
    loader = spec["torch"]["loader"]
    args = [str(REPO_ROOT / item) for item in spec["torch"].get("args", [])]
    return getattr(cls, loader)(*args)


def measure_ort_cpu(onnx_path, feed, *, batch, warmup, duration, window) -> dict:
    try:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = 0
        options.inter_op_num_threads = 0
        session = ort.InferenceSession(
            str(onnx_path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        input_names = [item.name for item in session.get_inputs()]
        output_names = [item.name for item in session.get_outputs()]
        ort_feed = {name: feed[name] for name in input_names}

        def call():
            session.run(output_names, ort_feed)

        result = run_measurement(
            call, batch=batch, warmup=warmup, duration=duration, window=window
        )
        result.update(
            {
                "status": "ok",
                "backend": "onnxruntime",
                "providers": session.get_providers(),
                "intra_op_num_threads": options.intra_op_num_threads,
                "input_names": input_names,
            }
        )
        return result
    except Exception as exc:
        return {"status": "error", "backend": "onnxruntime", "error": "%s: %s" % (type(exc).__name__, exc)}


def measure_ort_cuda(onnx_path, feed, *, batch, warmup, duration, window) -> dict:
    try:
        import onnxruntime as ort

        shim = _ort_dll_shim()
        options = ort.SessionOptions()
        options.intra_op_num_threads = 0
        options.inter_op_num_threads = 0
        session = ort.InferenceSession(
            str(onnx_path),
            sess_options=options,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        providers = session.get_providers()
        if "CUDAExecutionProvider" not in providers:
            return {
                "status": "error",
                "backend": "onnxruntime_cuda",
                "error": "CUDAExecutionProvider not active: %s" % (providers,),
                "dll_shim": shim,
            }
        input_names = [item.name for item in session.get_inputs()]
        outputs = session.get_outputs()
        device_inputs = {
            name: ort.OrtValue.ortvalue_from_numpy(
                np.ascontiguousarray(feed[name]), "cuda", 0
            )
            for name in input_names
        }

        def call():
            binding = session.io_binding()
            for name in input_names:
                binding.bind_ortvalue_input(name, device_inputs[name])
            for out in outputs:
                binding.bind_output(out.name, "cuda", 0)
            session.run_with_iobinding(binding)

        result = run_measurement(
            call, batch=batch, warmup=warmup, duration=duration, window=window, sample_gpu=True
        )
        result.update(
            {
                "status": "ok",
                "backend": "onnxruntime_cuda",
                "providers": providers,
                "dll_shim": shim,
                "inputs_resident_on_device": True,
            }
        )
        return result
    except Exception as exc:
        return {
            "status": "error",
            "backend": "onnxruntime_cuda",
            "error": "%s: %s" % (type(exc).__name__, exc),
        }


def measure_torch_cuda(spec, feed, *, batch, warmup, duration, window) -> dict:
    try:
        import torch

        shim = _ort_dll_shim()
        model = _load_torch_model(spec).to("cuda").eval()
        tensors = {key: torch.from_numpy(value).to("cuda") for key, value in feed.items()}
        q, pt, eta, phi, z = tensors["q"], tensors["pt"], tensors["eta"], tensors["phi"], tensors["z"]

        def call():
            with torch.no_grad():
                model(q, pt, eta, phi, z)
            torch.cuda.synchronize()

        result = run_measurement(
            call, batch=batch, warmup=warmup, duration=duration, window=window, sample_gpu=True
        )
        result.update(
            {
                "status": "ok",
                "backend": "torch_cuda",
                "device": torch.cuda.get_device_name(0),
                "dll_shim": shim,
                "inputs_resident_on_device": True,
            }
        )
        return result
    except Exception as exc:
        return {"status": "error", "backend": "torch_cuda", "error": "%s: %s" % (type(exc).__name__, exc)}


def cmd_check(args) -> int:
    samples = []
    prev = _system_times()
    t0 = time.perf_counter()
    while time.perf_counter() - t0 < args.seconds:
        time.sleep(IDLE_INTERVAL_S)
        cur = _system_times()
        samples.append(round(100.0 * _busy_fraction(prev, cur), 3))
        prev = cur
    mean = float(np.mean(samples)) if samples else None
    table = _process_table()
    own = _ancestors(os.getpid(), table)
    others = _other_compute(table, own)
    power = _power_mode()
    snapshot = _gpu_snapshot()
    passed = bool(mean is not None and mean < args.threshold and not others)
    payload = {
        "schema": "t7b_c6_idle_check/v1",
        "task": "T7b C6 idle check (PREREG_G2 v1.2 section 4.2 C6 step 1)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "pid": os.getpid(),
        "window_s": args.seconds,
        "interval_s": IDLE_INTERVAL_S,
        "samples_busy_pct": samples,
        "mean_busy_pct": mean,
        "max_busy_pct": float(np.max(samples)) if samples else None,
        "threshold_mean_pct": args.threshold,
        "other_compute_processes": others,
        "power_mode": power,
        "gpu": snapshot,
        "passed": passed,
    }
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        json.dumps(
            {
                "passed": passed,
                "mean_busy_pct": mean,
                "other_compute": [item["name"] for item in others],
                "power_mode": power,
            },
            ensure_ascii=False,
        )
    )
    return 0 if passed else 2


def cmd_run(args) -> int:
    specs = load_model_specs(args.spec_file)
    if args.model not in specs:
        raise SystemExit("unknown model %r; known: %s" % (args.model, sorted(specs)))
    spec = specs[args.model]
    onnx_path = REPO_ROOT / spec["onnx"]
    if not onnx_path.is_file():
        raise SystemExit("missing ONNX model: %s" % onnx_path)
    power_before = _power_mode()
    feed = make_inputs(args.batch, np.random.default_rng(SEED))
    payload = {
        "schema": "t7b_c6_speed/v1",
        "task": "T7b C6 speed (PREREG_G2 v1.2 section 4.2 C6)",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "model": args.model,
        "device": args.device,
        "spec": {"onnx": spec["onnx"], "torch": spec.get("torch")},
        "protocol": {
            "batch": args.batch,
            "warmup": args.warmup,
            "duration_s": args.duration,
            "window_s": args.window,
            "statistic": "median throughput of batches completed in the last window seconds",
            "cpu": "onnxruntime CPUExecutionProvider, intra/inter-op default (0)",
            "gpu": "onnxruntime CUDA and torch CUDA both attempted, faster one used; inputs device-resident",
            "seed": SEED,
            "inputs": "q uniform {-1,+1}; pT log-uniform [3.5,200); eta uniform [-2.4,2.4); phi uniform [-pi,pi); z standard normal",
        },
        "environment": _environment(),
        "git": _git_state(),
        "power_mode_before": power_before,
        "gpu_snapshot_before": _gpu_snapshot(),
    }
    attempts = {}
    if args.device == "cpu":
        attempts["ort_cpu"] = measure_ort_cpu(
            onnx_path, feed, batch=args.batch, warmup=args.warmup,
            duration=args.duration, window=args.window,
        )
    else:
        attempts["ort_cuda"] = measure_ort_cuda(
            onnx_path, feed, batch=args.batch, warmup=args.warmup,
            duration=args.duration, window=args.window,
        )
        attempts["torch_cuda"] = measure_torch_cuda(
            spec, feed, batch=args.batch, warmup=args.warmup,
            duration=args.duration, window=args.window,
        )
    candidates = {
        name: item["c6_mu_per_s"]
        for name, item in attempts.items()
        if item.get("status") == "ok"
    }
    chosen_name = max(candidates, key=candidates.get) if candidates else None
    payload["chosen_backend"] = chosen_name
    if chosen_name is not None:
        chosen = attempts[chosen_name]
        payload.update(
            {
                "status": "ok",
                "c6_mu_per_s": chosen["c6_mu_per_s"],
                "first_batch_mu_per_s": chosen["first_batch_mu_per_s"],
                "n_batches_in_window": chosen["n_batches_in_window"],
                "load": chosen["load"],
                "gpu_util": chosen.get("gpu_util"),
                "thresholds": {"cpu_min": CPU_MIN, "gpu_min": GPU_MIN},
                "passes_threshold": bool(
                    chosen["c6_mu_per_s"] >= (CPU_MIN if args.device == "cpu" else GPU_MIN)
                ),
            }
        )
    else:
        payload["status"] = "error"
        payload["error"] = "no backend produced a measurement"
    payload["attempts"] = attempts
    payload["power_mode_after"] = _power_mode()
    table = _process_table()
    own = _ancestors(os.getpid(), table)
    payload["other_compute_processes_after"] = _other_compute(table, own)

    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    summary = {
        "model": args.model,
        "device": args.device,
        "status": payload["status"],
        "chosen_backend": payload.get("chosen_backend"),
        "c6_mu_per_s": payload.get("c6_mu_per_s"),
        "first_batch_mu_per_s": payload.get("first_batch_mu_per_s"),
        "passes_threshold": payload.get("passes_threshold"),
    }
    print(json.dumps(summary, ensure_ascii=False))
    return 0 if payload["status"] == "ok" else 4


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    check = sub.add_parser("check", help="10 s machine-idle gate")
    check.add_argument("--out", required=True)
    check.add_argument("--seconds", type=float, default=IDLE_SECONDS)
    check.add_argument("--threshold", type=float, default=IDLE_THRESHOLD_PCT)
    check.set_defaults(func=cmd_check)

    run = sub.add_parser("run", help="C6 steady-state throughput measurement")
    run.add_argument("--model", required=True)
    run.add_argument("--device", choices=("cpu", "gpu"), required=True)
    run.add_argument("--out", required=True)
    run.add_argument("--spec-file", default=None)
    run.add_argument("--batch", type=int, default=BATCH)
    run.add_argument("--warmup", type=int, default=WARMUP)
    run.add_argument("--duration", type=float, default=DURATION_S)
    run.add_argument("--window", type=float, default=WINDOW_S)
    run.set_defaults(func=cmd_run)

    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
