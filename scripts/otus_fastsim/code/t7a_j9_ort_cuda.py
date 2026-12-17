#!/usr/bin/env python
"""T7a J9: onnxruntime CUDA throughput for the four PREREG baselines.

The installed onnxruntime-gpu build hides its CUDA provider until the CUDA/cuDNN
DLLs that ship with torch are on the DLL search path, so this script adds
<venv>/Lib/site-packages/torch/lib before creating the session.

Measured quantity: muons/s at a fixed batch, inputs kept resident on the device
(io_binding), median over --repeats timed runs after --warmup untimed runs.
Every model is independent; a model whose CUDA graph fails is reported with its
error string instead of being silently dropped.

Example (from the workspace root):
  repo\\.venv\\Scripts\\python.exe code\\t7a_j9_ort_cuda.py \\
      --config repo/bench/baselines_config_v1.json --batch 1000000 \\
      --out verify/T7a/J9_ort_cuda.json
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
SEED = 20261106


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _add_torch_cuda_dlls() -> dict:
    import torch

    lib = Path(torch.__file__).resolve().parent / "lib"
    info = {"torch_lib": str(lib), "exists": lib.is_dir(), "added": False, "error": None}
    if lib.is_dir():
        try:
            os.add_dll_directory(str(lib))
            info["added"] = True
        except Exception as exc:  # pragma: no cover - platform specific
            info["error"] = repr(exc)
    return info


def _inputs(batch: int, rng) -> dict:
    import numpy as np

    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=batch).astype(np.int8)
    pt = np.exp(rng.uniform(np.log(3.5), np.log(200.0), size=batch)).astype(np.float32)
    eta = rng.uniform(-2.4, 2.4, size=batch).astype(np.float32)
    phi = rng.uniform(-3.141592653589793, 3.141592653589793, size=batch).astype(np.float32)
    z = rng.standard_normal((batch, 3)).astype(np.float32)
    return {"q": q, "pt": pt, "eta": eta, "phi": phi, "z": z}


def _bench(session, feeds, *, warmup: int, repeats: int) -> dict:
    import numpy as np

    input_names = [i.name for i in session.get_inputs()]
    binding = session.io_binding()
    for name in input_names:
        arr = feeds[name]
        binding.bind_input(
            name,
            device_type="cuda",
            device_id=0,
            element_type=np.float32 if arr.dtype == np.float32 else np.int8,
            shape=list(arr.shape),
            buffer_ptr=arr.ctypes.data,
        )
    out_arrays = {}
    for out in session.get_outputs():
        dtype = np.float32 if "float" in out.type else np.int8
        arr = np.empty(tuple(int(d) for d in out.shape), dtype=dtype)
        out_arrays[out.name] = arr
        binding.bind_output(
            out.name,
            device_type="cuda",
            device_id=0,
            element_type=dtype,
            shape=list(arr.shape),
            buffer_ptr=arr.ctypes.data,
        )
    for _ in range(warmup):
        session.run_with_iobinding(binding)
    times = []
    for _ in range(repeats):
        started = time.perf_counter()
        session.run_with_iobinding(binding)
        times.append(time.perf_counter() - started)
    return {
        "warmup": warmup,
        "repeats": repeats,
        "runs_s": times,
        "median_s": statistics.median(times),
        "min_s": min(times),
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/bench/baselines_config_v1.json")
    ap.add_argument("--batch", type=int, default=1000000)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--out", default="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T7a/J9_ort_cuda.json")
    args = ap.parse_args(argv)

    import numpy as np
    import onnxruntime as ort

    dll = _add_torch_cuda_dlls()
    providers = ort.get_available_providers()

    cfg = json.loads((ROOT / args.config).read_text(encoding="utf-8"))
    models = cfg["models"] if isinstance(cfg, dict) and "models" in cfg else cfg
    rng = np.random.default_rng(SEED)
    feeds_np = _inputs(args.batch, rng)

    results = []
    for entry in models:
        label = entry.get("label") or entry.get("name")
        path = entry.get("onnx") or entry.get("path")
        record = {
            "model": label,
            "onnx": path,
            "batch": args.batch,
            "providers_requested": ["CUDAExecutionProvider", "CPUExecutionProvider"],
            "status": "fail",
            "error": None,
            "timing": None,
            "muons_per_s_median": None,
            "fallback_providers_used": None,
        }
        try:
            sess = ort.InferenceSession(
                str((REPO / path).resolve()),
                providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
            )
            used = sess.get_providers()
            record["fallback_providers_used"] = used
            if "CUDAExecutionProvider" not in used:
                raise RuntimeError("CUDAExecutionProvider not active; got %r" % (used,))
            feeds = {}
            for name in [i.name for i in sess.get_inputs()]:
                key = "z" if name == "z" else name
                if key not in feeds_np:
                    raise KeyError("unknown model input %r" % name)
                tensor = feeds_np[key]
                if tensor.dtype == np.int8:
                    tensor = tensor.astype(np.float32)
                feeds[name] = tensor
            timing = _bench(sess, feeds, warmup=args.warmup, repeats=args.repeats)
            record["status"] = "success"
            record["timing"] = timing
            record["muons_per_s_median"] = args.batch / timing["median_s"]
        except Exception as exc:
            record["error"] = "%s: %s" % (type(exc).__name__, str(exc)[:600])
        results.append(record)
        print(
            "%-6s %s %s"
            % (
                record["model"],
                record["status"],
                ("%.3e mu/s" % record["muons_per_s_median"])
                if record["muons_per_s_median"]
                else record["error"],
            ),
            flush=True,
        )

    payload = {
        "task": "T7a J9 onnxruntime CUDA throughput (PREREG_G2 4.2 C6, GPU leg)",
        "created_utc": _now(),
        "config": args.config,
        "seed": SEED,
        "batch": args.batch,
        "warmup": args.warmup,
        "repeats": args.repeats,
        "dll_setup": dll,
        "onnxruntime": ort.__version__,
        "available_providers": providers,
        "device": (ort.get_device() if hasattr(ort, "get_device") else None),
        "timing_definition": "session.run_with_iobinding, inputs and outputs resident on device 0; H2D/D2H excluded; median over repeats",
        "results": results,
    }
    target = (ROOT / args.out).resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote %s" % target)
    return 0


if __name__ == "__main__":
    sys.exit(main())
