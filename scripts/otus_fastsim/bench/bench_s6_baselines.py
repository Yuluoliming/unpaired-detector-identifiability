#!/usr/bin/env python
"""T7b S6: C6 speed benchmark for the four baselines on an otherwise idle machine.

PREREG_G2 v1.1 section 4.2 C6: ONNX, batch 10^6, CPU with onnxruntime default
threads, GPU with onnxruntime CUDA or torch CUDA (both attempted, the faster one
is used), units muons/s.

The benchmark refuses to measure when the machine is not idle (mean system busy
over the idle window >= 20 %); it still writes a BLOCKED record so the caller can
retry later.  The load trace is recorded before, during and after the benchmark.

Writes: verify/T7b/S6_baselines_speed.json (workspace root).
"""
from __future__ import annotations

import argparse
import ctypes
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
REPEAT = 5
SEED = 20261106
IDLE_SECONDS = 10.0
IDLE_INTERVAL_S = 1.0
IDLE_THRESHOLD_PCT = 20.0
C6_CPU_MIN = 1e5
C6_GPU_MIN = 1e6
AGREEMENT_ROWS = 1024

MODELS = (
    {
        "name": "B0",
        "onnx": "artifacts/b0_gauss_io_v2.onnx",
        "torch_class": ("otus_fastsim.models.b0_gauss", "B0Gauss"),
        "loader": ("from_params_json", ("artifacts/b0_gauss_params_v2.json",)),
    },
    {
        "name": "B0phi",
        "onnx": "artifacts/b0phi_gauss_io_v2.onnx",
        "torch_class": ("otus_fastsim.models.b0phi_gauss", "B0phiGauss"),
        "loader": ("from_params_json", ("artifacts/b0phi_params_v2.json",)),
    },
    {
        "name": "B0e",
        "onnx": "artifacts/b0e_empirical_io_v2.onnx",
        "torch_class": ("otus_fastsim.models.b0e_empirical", "B0eEmpirical"),
        "loader": (
            "from_artifacts",
            ("artifacts/b0e_quantiles_v2.npz", "artifacts/b0e_quantiles_v2.json"),
        ),
    },
    {
        "name": "B5",
        "onnx": "artifacts/b5_refine_io_v2.onnx",
        "torch_class": ("otus_fastsim.models.b5_refine", "B5Refine"),
        "loader": (
            "from_artifacts",
            ("artifacts/b5_refine_v2.pt", "artifacts/b0e_quantiles_v2.npz", "artifacts/b0e_quantiles_v2.json"),
        ),
    },
)

class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]

def _ft_to_int(ft: _FILETIME) -> int:
    return (ft.dwHighDateTime << 32) + ft.dwLowDateTime

def _system_times() -> tuple[int, int, int]:
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    )
    return _ft_to_int(idle), _ft_to_int(kernel), _ft_to_int(user)

def _busy_fraction(prev: tuple[int, int, int], cur: tuple[int, int, int]) -> float:
    idle_prev, kern_prev, user_prev = prev
    idle_cur, kern_cur, user_cur = cur
    total = (kern_cur - kern_prev) + (user_cur - user_prev)
    if total <= 0:
        return 0.0
    return max(0.0, min(1.0, 1.0 - (idle_cur - idle_prev) / total))

class LoadSampler(threading.Thread):
    """Continuously records the system-wide busy percentage."""

    def __init__(self, interval: float = 1.0) -> None:
        super().__init__(daemon=True)
        self.interval = interval
        self.samples: list[dict] = []
        self._stop_event = threading.Event()

    def run(self) -> None:
        prev = _system_times()
        t0 = time.time()
        while not self._stop_event.wait(self.interval):
            cur = _system_times()
            busy = _busy_fraction(prev, cur)
            prev = cur
            self.samples.append({"t": round(time.time() - t0, 3), "busy_pct": round(100.0 * busy, 3)})

    def stop(self) -> list[dict]:
        self._stop_event.set()
        self.join(timeout=5.0)
        return self.samples

def _ps(cmd: str) -> str:
    try:
        out = subprocess.run(
            ["powershell", "-NoProfile", "-Command", cmd],
            capture_output=True,
            text=True,
            timeout=60,
        )
        return (out.stdout or "").strip()
    except Exception as exc:  # noqa: BLE001
        return f"<error: {exc}>"

def _python_processes() -> list[str]:
    text = _ps(
        "Get-CimInstance Win32_Process -Filter \"Name='python.exe'\" | "
        "Select-Object -ExpandProperty CommandLine"
    )
    return [line.strip() for line in text.splitlines() if line.strip()]

def _gpu_info() -> dict:
    text = _ps("nvidia-smi --query-gpu=name,driver_version,memory.total,utilization.gpu --format=csv,noheader")
    return {"nvidia_smi": text.splitlines() if text else []}

def _git_state() -> dict:
    def run(args: list[str]) -> str:
        out = subprocess.run(["git", "-C", str(REPO_ROOT), *args], capture_output=True, text=True)
        return (out.stdout or "").strip()

    return {"commit": run(["rev-parse", "HEAD"]), "dirty": bool(run(["status", "--porcelain"]))}

def make_inputs(n: int, rng: np.random.Generator) -> dict[str, np.ndarray]:
    q = np.where(rng.random(n) < 0.5, -1, 1).astype(np.int8)
    pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), n)).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, n).astype(np.float32)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    return {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}

def _timings(fn, warmup: int, repeat: int) -> dict:
    for _ in range(warmup):
        fn()
    runs = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        runs.append(time.perf_counter() - t0)
    median = statistics.median(runs)
    return {
        "warmup": warmup,
        "repeat": repeat,
        "runs_s": [round(r, 6) for r in runs],
        "median_s": median,
        "min_s": min(runs),
        "mu_per_s": BATCH / median,
    }

def measure_ort_cpu(onnx_path: Path, feed: dict[str, np.ndarray]) -> dict:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 0
    opts.inter_op_num_threads = 0
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    input_names = [i.name for i in sess.get_inputs()]
    ort_feed = {name: feed[name] for name in input_names}
    out_names = [o.name for o in sess.get_outputs()]

    def call() -> None:
        sess.run(out_names, ort_feed)

    result = _timings(call, WARMUP, REPEAT)
    result["status"] = "ok"
    result["providers"] = sess.get_providers()
    result["input_names"] = input_names
    return result

def measure_ort_cuda(onnx_path: Path, feed: dict[str, np.ndarray]) -> dict:
    import onnxruntime as ort

    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 0
        opts.inter_op_num_threads = 0
        sess = ort.InferenceSession(
            str(onnx_path), sess_options=opts, providers=["CUDAExecutionProvider", "CPUExecutionProvider"]
        )
        providers = sess.get_providers()
        if "CUDAExecutionProvider" not in providers:
            return {"status": "error", "error": f"CUDAExecutionProvider not active: {providers}"}
        input_names = [i.name for i in sess.get_inputs()]
        outputs = sess.get_outputs()
        # Device-side inputs are materialised once, outside the timed region.
        device_inputs = {
            name: ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(feed[name]), "cuda", 0)
            for name in input_names
        }

        def call() -> None:
            binding = sess.io_binding()
            for name in input_names:
                binding.bind_ortvalue_input(name, device_inputs[name])
            for out in outputs:
                binding.bind_output(out.name, "cuda", 0)
            sess.run_with_iobinding(binding)

        result = _timings(call, WARMUP, REPEAT)
        result["status"] = "ok"
        result["providers"] = providers
        result["inputs_resident_on_device"] = True
        return result
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

def _load_torch_model(spec: dict):
    import importlib

    module_name, attr = spec["torch_class"]
    cls = getattr(importlib.import_module(module_name), attr)
    method, args = spec["loader"]
    resolved = [str(REPO_ROOT / a) for a in args]
    return getattr(cls, method)(*resolved)

def measure_torch_cuda(spec: dict, feed: dict[str, np.ndarray]) -> dict:
    import torch

    try:
        model = _load_torch_model(spec).to("cuda").eval()
        tensors = {k: torch.from_numpy(v).to("cuda") for k, v in feed.items()}
        q, pt, eta, phi, z = tensors["q"], tensors["pt"], tensors["eta"], tensors["phi"], tensors["z"]

        def call() -> None:
            with torch.no_grad():
                model(q, pt, eta, phi, z)

        def timed() -> None:
            torch.cuda.synchronize()
            call()
            torch.cuda.synchronize()

        for _ in range(WARMUP):
            timed()
        runs = []
        for _ in range(REPEAT):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            call()
            torch.cuda.synchronize()
            runs.append(time.perf_counter() - t0)
        median = statistics.median(runs)
        return {
            "status": "ok",
            "warmup": WARMUP,
            "repeat": REPEAT,
            "runs_s": [round(r, 6) for r in runs],
            "median_s": median,
            "min_s": min(runs),
            "mu_per_s": BATCH / median,
            "device": torch.cuda.get_device_name(0),
        }
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

def output_agreement(spec: dict, onnx_path: Path, feed_small: dict[str, np.ndarray]) -> dict:
    import onnxruntime as ort
    import torch

    try:
        sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        input_names = [i.name for i in sess.get_inputs()]
        out_names = [o.name for o in sess.get_outputs()]
        ort_out = sess.run(out_names, {name: feed_small[name] for name in input_names})
        model = _load_torch_model(spec).eval()
        tensors = {k: torch.from_numpy(v) for k, v in feed_small.items()}
        with torch.no_grad():
            ref = model(tensors["q"], tensors["pt"], tensors["eta"], tensors["phi"], tensors["z"])
        diffs = {}
        for name, arr in zip(out_names, ort_out):
            if arr.dtype.kind in "fc":
                torch_val = ref[name].detach().cpu().numpy().astype(np.float64)
                diffs[name] = float(np.max(np.abs(torch_val - arr.astype(np.float64))))
        return {"n_rows": AGREEMENT_ROWS, "max_abs_diff": diffs}
    except Exception as exc:  # noqa: BLE001
        return {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

def sha256_file(path: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()

def environment() -> dict:
    import onnxruntime as ort
    import torch

    return {
        "python": sys.version.split()[0],
        "torch": torch.__version__,
        "torch_cuda_available": torch.cuda.is_available(),
        "onnxruntime": ort.__version__,
        "onnxruntime_providers": ort.get_available_providers(),
        "cpu": os.environ.get("PROCESSOR_IDENTIFIER", ""),
        "cpu_count": os.cpu_count(),
        "gpu": _gpu_info(),
    }

def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7b/S6_baselines_speed.json")
    parser.add_argument("--skip-idle-check", action="store_true", help="diagnostics only; do not use for the recorded C6 number")
    parser.add_argument("--models", default="B0,B0phi,B0e,B5")
    args = parser.parse_args(argv)

    out_path = WORKSPACE / args.out
    selected = {m.strip() for m in args.models.split(",") if m.strip()}

    def write(payload: dict) -> None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    sampler = LoadSampler()
    sampler.start()
    time.sleep(1.0)  # let the first interval fill
    idle_samples = []
    try:
        if not args.skip_idle_check:
            t_start = time.time()
            prev = _system_times()
            time.sleep(IDLE_INTERVAL_S)
            while time.time() - t_start < IDLE_SECONDS:
                cur = _system_times()
                idle_samples.append(round(100.0 * _busy_fraction(prev, cur), 3))
                prev = cur
                time.sleep(IDLE_INTERVAL_S)
        mean_idle = float(np.mean(idle_samples)) if idle_samples else None
        idle_passed = bool(mean_idle is not None and mean_idle < IDLE_THRESHOLD_PCT) or args.skip_idle_check
        base = {
            "schema": "t7b_s6_speed/v1",
            "task": "T7b S6 C6 speed for the four baselines (PREREG_G2 v1.1 section 4.2 C6)",
            "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "protocol": {
                "batch": BATCH,
                "warmup": WARMUP,
                "repeat": REPEAT,
                "statistic": "median over repeats",
                "cpu": "onnxruntime CPUExecutionProvider, intra_op_num_threads = 0 (default)",
                "gpu": "onnxruntime CUDAExecutionProvider or torch CUDA; both attempted, faster one used",
                "seed": SEED,
                "inputs": "q uniform {-1,+1}; pT log-uniform [3.5, 200); eta uniform [-2.4, 2.4); phi uniform [-pi, pi); z standard normal; generated once per run",
            },
            "environment": environment(),
            "git": _git_state(),
            "idle_check": {
                "window_s": IDLE_SECONDS,
                "interval_s": IDLE_INTERVAL_S,
                "samples_busy_pct": idle_samples,
                "mean_busy_pct": mean_idle,
                "max_busy_pct": float(np.max(idle_samples)) if idle_samples else None,
                "threshold_mean_pct": IDLE_THRESHOLD_PCT,
                "passed": idle_passed,
                "other_python_processes": [p for p in _python_processes() if "bench_s6" not in p],
            },
        }
        if not idle_passed:
            base["status"] = "BLOCKED"
            base["blocked_reason"] = (
                f"machine not idle: mean busy {mean_idle:.2f} % over {IDLE_SECONDS:.0f} s "
                f"(threshold < {IDLE_THRESHOLD_PCT:.0f} %)"
            )
            base["notes"] = ["C6 not measured; PREREG_G2 section 4.2 C6 requires an otherwise idle machine (T7b R12)."]
            sampler.stop()
            base["load_trace"] = sampler.samples
            write(base)
            print(json.dumps({"status": "BLOCKED", "mean_idle_pct": mean_idle}, indent=2))
            return 3

        rng = np.random.default_rng(SEED)
        feed = make_inputs(BATCH, rng)
        rng_small = np.random.default_rng(SEED + 1)
        feed_small = make_inputs(AGREEMENT_ROWS, rng_small)

        models_out = {}
        for spec in MODELS:
            if spec["name"] not in selected:
                continue
            name = spec["name"]
            onnx_path = REPO_ROOT / spec["onnx"]
            print(f"[c6] {name} ORT CPU ...", flush=True)
            ort_cpu = measure_ort_cpu(onnx_path, feed)
            print(f"[c6] {name} ORT CUDA ...", flush=True)
            ort_cuda = measure_ort_cuda(onnx_path, feed)
            print(f"[c6] {name} torch CUDA ...", flush=True)
            torch_cuda = measure_torch_cuda(spec, feed)
            print(f"[c6] {name} agreement ...", flush=True)
            agreement = output_agreement(spec, onnx_path, feed_small)
            candidates = {}
            if ort_cuda.get("status") == "ok":
                candidates["ort_cuda"] = ort_cuda["mu_per_s"]
            if torch_cuda.get("status") == "ok":
                candidates["torch_cuda"] = torch_cuda["mu_per_s"]
            gpu_backend = max(candidates, key=candidates.get) if candidates else None
            gpu_mu = candidates[gpu_backend] if gpu_backend else None
            cpu_mu = ort_cpu["mu_per_s"] if ort_cpu.get("status") == "ok" else None
            c6 = {
                "cpu_mu_per_s": cpu_mu,
                "gpu_mu_per_s": gpu_mu,
                "gpu_backend": gpu_backend,
                "cpu_min": C6_CPU_MIN,
                "gpu_min": C6_GPU_MIN,
                "cpu_pass": bool(cpu_mu is not None and cpu_mu >= C6_CPU_MIN),
                "gpu_pass": bool(gpu_mu is not None and gpu_mu >= C6_GPU_MIN),
            }
            c6["verdict"] = "pass" if (c6["cpu_pass"] and c6["gpu_pass"]) else "fail"
            models_out[name] = {
                "onnx": {
                    "path": spec["onnx"],
                    "size_bytes": onnx_path.stat().st_size,
                    "sha256": sha256_file(onnx_path),
                },
                "ort_cpu": ort_cpu,
                "ort_cuda": ort_cuda,
                "torch_cuda": torch_cuda,
                "output_agreement": agreement,
                "c6": c6,
            }
            print(
                f"[c6] {name} CPU {cpu_mu:.4g} GPU {gpu_mu:.4g} ({gpu_backend}) verdict {c6['verdict']}",
                flush=True,
            )

        load_trace = sampler.stop()
        base["status"] = "ok"
        base["models"] = models_out
        base["load_trace"] = load_trace
        base["load_trace_note"] = (
            "Load sampled every 1 s from before the idle check to the end of the benchmark; "
            "values during the benchmark include the benchmark itself."
        )
        base["c6_verdict"] = {
            "all_pass": all(m["c6"]["verdict"] == "pass" for m in models_out.values()),
            "cpu_min_mu_per_s": C6_CPU_MIN,
            "gpu_min_mu_per_s": C6_GPU_MIN,
        }
        base["notes"] = [
            "C6 protocol follows PREREG_G2 v1.1 section 4.2 C6; the GPU number is the faster of the ORT CUDA and torch CUDA attempts.",
            "The machine idle check is part of T7b R12 and is recorded in idle_check.",
        ]
        write(base)
        print(json.dumps({"out": str(out_path), "all_pass": base["c6_verdict"]["all_pass"]}, indent=2))
        return 0
    except Exception:
        try:
            samples = sampler.stop()
        except Exception:  # noqa: BLE001
            samples = []
        raise


if __name__ == "__main__":
    raise SystemExit(main())