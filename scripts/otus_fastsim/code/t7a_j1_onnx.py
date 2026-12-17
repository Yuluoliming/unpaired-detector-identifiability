#!/usr/bin/env python
"""T7a J1: ONNX export feasibility for the untrained cNF / CFM graphs.

Scope (task book sec. J1, docs/PREREG_G2.md:45-77):

* N1 / N8 cNF built with zuko.flows.NSF (univariate rational-quadratic splines, 8 bins,
  bound 5.0 -> linear outside [-5, 5]), 3 output dims, 5 context dims
  c = (q, 1/pT, eta, sin(phi), cos(phi)).
  N1: 4 transforms, MLP width 128, no pre-transform.
  N8: 8 transforms, MLP width 256, r_k pre-transform r_k' = asinh(r_k / s) with
  s = train-set global sigma68 of r_k (placeholder value, see SIGMA68_RK).
* F1 CFM velocity field: 4 hidden layers, width 256, input (r_t, t, c) = 9 dims,
  untrained; the two PREREG samplers are unrolled into a single static graph:
  Euler 32 steps and midpoint 16 steps.
* No network is trained (task rule R2). Weights are the zuko/torch default random
  initialisation with seed 20261106; only export / parity / timing are measured.

Each (structure, exporter) job runs in its own subprocess so that a crash in one
exporter cannot corrupt the others; the driver collects one partial JSON per job
into verify/T7a/J1_onnx_feasibility.json.

Run:
    repo\.venv\Scripts\python.exe code\t7a_j1_onnx.py            # driver
    repo\.venv\Scripts\python.exe code\t7a_j1_onnx.py --one N1 legacy --out part.json
"""

from __future__ import annotations

import argparse
import ctypes
import datetime as _dt
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPO = ROOT / "repo"
ART = REPO / "artifacts" / "t7a_j1"
PARTS = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\t7a_j1_parts")
VERIFY = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify") / "T7a"

SEED = 20261106
OPSET_TARGET = 21
PARITY_N = 1024
BENCH_N = 10 ** 6
CPU_REPEATS = 3
GPU_REPEATS = 5
# Hard per-job cap enforced by the driver (lead instruction, 2026-11-06): a single
# structure x exporter job that exceeds this is killed and recorded as fail/timeout.
JOB_TIMEOUT_S = int(os.environ.get("J1_JOB_TIMEOUT_S", "1200"))

# Train-set global sigma68 of r_k, used only as the N8 asinh placeholder scale.
# Source: verify/T6/verify_b0_params.json:137 (overall_r_k.computed.sigma68,
# split=train, N=11210417) and docs/PLAN_v1.3.md:152 (0.017350 for pass_dxy==1).
SIGMA68_RK = 0.017350205315906222
SIGMA68_SOURCE = (
    "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T6/verify_b0_params.json:137 overall_r_k.computed.sigma68 "
    "(split=train, N=11210417); docs/PLAN_v1.3.md:152 sigma68=0.017350 (caliber B)"
)

CNF_TABLE = {
    # name: (transforms, mlp width, r_k pre-transform)
    "N1": (4, 128, "none"),
    "N8": (8, 256, "asinh"),
    # Task J1 item 5 fallback: identical to N8, but the inverse of the asinh
    # pre-transform (sinh) is written with basic operators because
    # torch 2.11.0's legacy exporter has no symbolic for aten::sinh.
    "N8_basicops": (8, 256, "asinh_basicops"),
}
CFM_TABLE = {
    # name: (hidden layers, width, sampler, steps)
    "F1_euler32": (4, 256, "euler", 32),
    "F1_midpoint16": (4, 256, "midpoint", 16),
}
JOBS = [
    ("N1", "legacy"),
    ("N1", "dynamo"),
    ("N8", "legacy"),
    ("N8", "dynamo"),
    ("N8_basicops", "legacy"),
    ("N8_basicops", "dynamo"),
    ("F1_euler32", "legacy"),
    ("F1_euler32", "dynamo"),
    ("F1_midpoint16", "legacy"),
    ("F1_midpoint16", "dynamo"),
]


# --------------------------------------------------------------------------- #
# environment
# --------------------------------------------------------------------------- #
def ort_dll_shim() -> dict:
    """Make the CUDA DLLs shipped inside torch visible before onnxruntime loads.

    onnxruntime-gpu 1.23.2 needs cudart64_12 / cublas64_12 / cudnn64_9 ... which are
    not on PATH on this machine; torch 2.11.0+cu128 ships them in torch/lib.
    """
    import torch

    lib = Path(torch.__file__).resolve().parent / "lib"
    info = {"torch_lib": str(lib), "exists": lib.is_dir()}
    if lib.is_dir():
        os.add_dll_directory(str(lib))
        os.environ["PATH"] = str(lib) + os.pathsep + os.environ.get("PATH", "")
    return info


def _pkg_version(mod: str) -> str | None:
    try:
        from importlib.metadata import version

        return version(mod)
    except Exception:
        return None


def versions() -> dict:
    return {
        "python": sys.version.split()[0],
        "torch": _pkg_version("torch"),
        "zuko": _pkg_version("zuko"),
        "onnx": _pkg_version("onnx"),
        "onnxruntime": _pkg_version("onnxruntime"),
        "onnxruntime-gpu": _pkg_version("onnxruntime-gpu"),
        "onnxscript": _pkg_version("onnxscript"),
        "onnx_ir": _pkg_version("onnx-ir"),
        "numpy": _pkg_version("numpy"),
        "scipy": _pkg_version("scipy"),
    }


def host_info() -> dict:
    import torch

    info = {
        "platform": platform.platform(),
        "cpu_count_logical": os.cpu_count(),
        "torch_num_threads": torch.get_num_threads(),
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_cuda_version": torch.version.cuda,
    }
    if torch.cuda.is_available():
        info["gpu_name"] = torch.cuda.get_device_name(0)
        info["gpu_capability"] = ".".join(map(str, torch.cuda.get_device_capability(0)))
        info["gpu_total_mem_gib"] = round(
            torch.cuda.get_device_properties(0).total_memory / 2 ** 30, 3
        )
    return info


# --------------------------------------------------------------------------- #
# machine-load instrumentation (lead instruction: disclose co-running load)
# --------------------------------------------------------------------------- #
class _FILETIME(ctypes.Structure):
    _fields_ = [("dwLowDateTime", ctypes.c_uint32), ("dwHighDateTime", ctypes.c_uint32)]


def _ft_ticks(ft) -> int:
    return (int(ft.dwHighDateTime) << 32) | int(ft.dwLowDateTime)


def system_cpu_times() -> dict | None:
    """Machine-wide idle/kernel/user 100 ns counters (Windows GetSystemTimes); None elsewhere."""
    if sys.platform != "win32":
        return None
    idle, kernel, user = _FILETIME(), _FILETIME(), _FILETIME()
    ok = ctypes.windll.kernel32.GetSystemTimes(
        ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user)
    )
    if not ok:
        return None
    return {"idle": _ft_ticks(idle), "kernel": _ft_ticks(kernel), "user": _ft_ticks(user)}


def load_snapshot() -> dict:
    return {
        "system_cpu_counters": system_cpu_times(),
        "process_cpu_s": time.process_time(),
        "wall_s": time.perf_counter(),
    }


def load_delta(before: dict, after: dict) -> dict:
    wall = after["wall_s"] - before["wall_s"]
    proc = after["process_cpu_s"] - before["process_cpu_s"]
    out = {
        "wall_s": round(wall, 6),
        "process_cpu_s": round(proc, 6),
        "process_cpu_pct_of_one_core": round(100.0 * proc / wall, 2) if wall > 0 else None,
        "cpu_count_logical": os.cpu_count(),
    }
    s0, s1 = before.get("system_cpu_counters"), after.get("system_cpu_counters")
    if s0 and s1:
        d_total = (s1["kernel"] - s0["kernel"]) + (s1["user"] - s0["user"])
        d_idle = s1["idle"] - s0["idle"]
        if d_total > 0:
            out["machine_busy_pct"] = round(100.0 * (1.0 - d_idle / d_total), 2)
            out["machine_idle_pct"] = round(100.0 * d_idle / d_total, 2)
    out["source"] = (
        "Windows GetSystemTimes + time.process_time sampled over exactly the timed bench; "
        "machine_busy_pct includes this process and any co-running workload"
    )
    return out


def load_probe(seconds: float = 0.5) -> dict:
    """Short machine-load sample (used to record the ambient load when a job starts)."""
    before = load_snapshot()
    time.sleep(seconds)
    return load_delta(before, load_snapshot())


def timed_bench(fn, *args, **kwargs):
    """_safe() around one benchmark, plus a load sample over exactly that bench."""
    before = load_snapshot()
    res = _safe(fn, *args, **kwargs)
    after = load_snapshot()
    if isinstance(res, dict):
        res["load_during_bench"] = load_delta(before, after)
    return res


# --------------------------------------------------------------------------- #
# models (no training)
# --------------------------------------------------------------------------- #
def build_model(name: str):
    import torch
    import torch.nn as nn
    import zuko

    torch.manual_seed(SEED)

    class CNFWrapper(nn.Module):
        """zuko NSF, sampled through the inverse transform: z -> r (standardised)."""

        def __init__(self, transforms: int, width: int, pre: str):
            super().__init__()
            self.flow = zuko.flows.NSF(
                3,
                context=5,
                bins=8,
                slope=1e-3,
                transforms=transforms,
                hidden_features=(width, width, width),
                randperm=True,
            )
            self.pre = pre
            self.s = SIGMA68_RK

        def forward(self, c, z):
            r = self.flow.transform(c).inv(z)
            if self.pre == "asinh":
                r = torch.cat([torch.sinh(r[..., :1]) * self.s, r[..., 1:]], dim=-1)
            elif self.pre == "asinh_basicops":
                # sinh(x) = (exp(x) - exp(-x)) / 2 with operators the legacy exporter supports
                x = r[..., :1]
                sinh_x = 0.5 * (torch.exp(x) - torch.exp(-x))
                r = torch.cat([sinh_x * self.s, r[..., 1:]], dim=-1)
            return r

    class CFMFlow(nn.Module):
        """Untrained F1 velocity field with the PREREG sampler unrolled in the graph."""

        def __init__(self, hidden: int, width: int, sampler: str, steps: int):
            super().__init__()
            layers = [nn.Linear(9, width), nn.SiLU()]
            for _ in range(hidden - 1):
                layers += [nn.Linear(width, width), nn.SiLU()]
            layers += [nn.Linear(width, 3)]
            self.v = nn.Sequential(*layers)
            self.sampler = sampler
            self.steps = steps

        def _velocity(self, r, t, c):
            return self.v(torch.cat([r, t, c], dim=-1))

        @staticmethod
        def _tvec(r, t):
            # r.new_full((batch, 1), t) lowers to ConstantOfShape, which
            # onnxruntime 1.23.2 CUDAExecutionProvider mis-sizes (a 305 GB allocation
            # request even at batch 8; see tmp/t7a_j1_probe_f1_cuda.py). The arithmetic
            # form is numerically identical and leaves no Shape/ConstantOfShape in the graph.
            return r[..., :1] * 0.0 + t

        def forward(self, c, z):
            r = z
            n = self.steps
            h = 1.0 / n
            for i in range(n):
                t = i * h
                tt = self._tvec(r, t)
                if self.sampler == "euler":
                    r = r + h * self._velocity(r, tt, c)
                else:
                    k1 = self._velocity(r, tt, c)
                    k2 = self._velocity(r + 0.5 * h * k1, self._tvec(r, t + 0.5 * h), c)
                    r = r + h * k2
            return r

    if name in CNF_TABLE:
        transforms, width, pre = CNF_TABLE[name]
        model = CNFWrapper(transforms, width, pre)
        spec = {
            "family": "cNF",
            "zuko_class": "zuko.flows.NSF",
            "features": 3,
            "context": 5,
            "bins": 8,
            "spline_bound": 5.0,
            "slope": 1e-3,
            "transforms": transforms,
            "mlp_hidden_layers": 3,
            "mlp_width": width,
            "randperm": True,
            "rk_pre_transform": pre,
            "rk_pre_transform_scale_s": SIGMA68_RK if pre.startswith("asinh") else None,
            "rk_pre_transform_scale_source": SIGMA68_SOURCE if pre.startswith("asinh") else None,
            "sample_direction": "flow.transform(c).inv(z)  # noise -> data",
        }
        if pre == "asinh_basicops":
            spec["sinh_implementation"] = "0.5 * (torch.exp(x) - torch.exp(-x))"
            spec["fallback_note"] = (
                "Task J1 item 5 fallback: N8 with the asinh pre-transform kept, but the "
                "sampling-direction inverse (sinh) written with exp instead of aten::sinh, "
                "which torch 2.11.0's legacy exporter rejects at every opset (18/20/21). "
                "No other change; not optimised."
            )
        # zuko builds MAF(univariate=partial(MonotonicRQSTransform, slope=1e-3));
        # the spline bound is the MonotonicRQSTransform default 5.0.
        try:
            maf0 = model.flow.transform.transforms[0]
            spec["zuko_built_n_transforms"] = len(model.flow.transform.transforms)
            spec["zuko_univariate_factory"] = repr(maf0.univariate)
            spec["spline_bound_expected"] = 5.0
            spec["spline_bound_source"] = (
                "zuko/transforms.py:474 bound: float = 5.0 (MonotonicRQSTransform default; "
                "zuko/transforms.py:522 searchsorted = sum(seq < value, dim=-1), no aten::searchsorted)"
            )
        except Exception as exc:  # pragma: no cover - introspection only
            spec["zuko_introspection_error"] = repr(exc)
    elif name in CFM_TABLE:
        hidden, width, sampler, steps = CFM_TABLE[name]
        model = CFMFlow(hidden, width, sampler, steps)
        spec = {
            "family": "CFM",
            "velocity_mlp_hidden_layers": hidden,
            "velocity_mlp_width": width,
            "velocity_mlp_activation": "SiLU",
            "velocity_input_dims": 9,
            "velocity_input": "(r_t, t, c) = 3 + 1 + 5",
            "path": "linear interpolation, r_0 = z ~ N(0, I), r_1 = data",
            "sampler": sampler,
            "steps": steps,
            "velocity_evals": steps if sampler == "euler" else 2 * steps,
            "activation_note": (
                "PREREG_G2.md:68-77 does not fix the activation function; SiLU is "
                "used here (same family convention as B5, PREREG_G2.md:43)"
            ),
            "t_vector_construction": "r[..., :1] * 0.0 + t",
            "t_vector_note": (
                "torch.new_full((batch, 1), t) exports to ConstantOfShape, which "
                "onnxruntime 1.23.2 CUDAExecutionProvider fails on with a ~305 GB allocation "
                "request for this graph (reproduced at batch 8/4096/100000/1e6, "
                "tmp/t7a_j1_probe_f1_cuda.py); the arithmetic form is numerically identical "
                "and runs on both providers, so the measured graphs use it."
            ),
        }
    else:
        raise KeyError(name)

    model.eval()
    n_params = sum(p.numel() for p in model.parameters())
    return model, spec, n_params


def make_inputs(n: int, seed: int, z_scale: float = 1.0):
    import torch

    g = torch.Generator(device="cpu").manual_seed(seed)
    c = torch.randn(n, 5, generator=g)
    z = torch.randn(n, 3, generator=g) * z_scale
    return c, z


# --------------------------------------------------------------------------- #
# export
# --------------------------------------------------------------------------- #
def export_legacy(model, c, z, path: Path) -> dict:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        t0 = time.perf_counter()
        with torch.no_grad():
            torch.onnx.export(
                model,
                (c, z),
                str(path),
                opset_version=OPSET_TARGET,
                dynamo=False,
                input_names=["c", "z"],
                output_names=["r"],
                dynamic_axes={"c": {0: "batch"}, "z": {0: "batch"}, "r": {0: "batch"}},
                do_constant_folding=True,
                export_params=True,
                training=torch.onnx.TrainingMode.EVAL,
            )
        elapsed = time.perf_counter() - t0
    msgs = [f"{w.category.__name__}: {str(w.message)[:600]}" for w in caught]
    return {"export_s": round(elapsed, 3), "warnings": msgs}


def export_dynamo(model, c, z, path: Path) -> dict:
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    dim = torch.export.Dim("batch", min=1)
    attempts = []
    for mode, kwargs in (
        ("dynamic_shapes", {"dynamic_shapes": {"c": {0: dim}, "z": {0: dim}}}),
        ("static", {}),
    ):
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                t0 = time.perf_counter()
                with torch.no_grad():
                    torch.onnx.export(
                        model,
                        (c, z),
                        str(path),
                        opset_version=OPSET_TARGET,
                        dynamo=True,
                        input_names=["c", "z"],
                        output_names=["r"],
                        **kwargs,
                    )
                elapsed = time.perf_counter() - t0
            return {
                "ok_attempt": mode,
                "export_s": round(elapsed, 3),
                "warnings": [f"{w.category.__name__}: {str(w.message)[:600]}" for w in caught],
                "attempts": attempts,
            }
        except Exception as exc:
            attempts.append(
                {
                    "mode": mode,
                    "error_type": f"{type(exc).__module__}.{type(exc).__name__}",
                    "error_message": str(exc)[:4000],
                    "traceback": traceback.format_exc()[-12000:],
                }
            )
    return {"ok_attempt": None, "attempts": attempts}


def onnx_meta(path: Path) -> dict:
    import onnx

    m = onnx.load(str(path), load_external_data=False)
    opset = {o.domain or "ai.onnx": int(o.version) for o in m.opset_import}
    op_types = sorted({n.op_type for n in m.graph.node})
    return {
        "path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "path_abs": str(path),
        "size_bytes": path.stat().st_size,
        "ir_version": int(m.ir_version),
        "opset_import": opset,
        "node_count": len(m.graph.node),
        "initializer_count": len(m.graph.initializer),
        "op_types": op_types,
        "n_op_types": len(op_types),
        "input_names": [i.name for i in m.graph.input],
        "output_names": [o.name for o in m.graph.output],
        "producer": f"{m.producer_name} {m.producer_version}".strip(),
    }


# --------------------------------------------------------------------------- #
# checks and benchmarks
# --------------------------------------------------------------------------- #
def _numpy(t):
    return t.detach().cpu().numpy()


def parity_ort_cpu(path: Path, ref, feeds: dict) -> dict:
    import numpy as np
    import onnxruntime as ort

    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    out = sess.run(None, feeds)[0]
    diff = np.abs(out.astype(np.float64) - ref.astype(np.float64))
    return {
        "backend": "onnxruntime CPUExecutionProvider",
        "providers_used": sess.get_providers(),
        "intra_op_num_threads_option": int(so.intra_op_num_threads),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "n": int(ref.shape[0]),
        "compared": "standardised r (3 dims), torch float32 reference",
        "all_finite": bool(np.isfinite(out).all()),
        "output_shape": list(out.shape),
    }


def bench_ort_cpu(path: Path, feeds: dict, batch: int, repeats: int) -> dict:
    import onnxruntime as ort

    so = ort.SessionOptions()  # defaults: intra_op_num_threads = 0 -> ORT picks
    sess = ort.InferenceSession(str(path), so, providers=["CPUExecutionProvider"])
    sess.run(None, feeds)  # warmup
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    return {
        "backend": "onnxruntime CPUExecutionProvider",
        "provider_used": sess.get_providers()[0],
        "threads": {
            "intra_op_num_threads_option": int(so.intra_op_num_threads),
            "inter_op_num_threads_option": int(so.inter_op_num_threads),
            "note": "0 means ORT default; ORT uses the number of physical cores",
            "cpu_count_logical": os.cpu_count(),
        },
        "batch": batch,
        "repeats": repeats,
        "times_s": [round(t, 6) for t in ts],
        "median_s": round(med, 6),
        "samples_per_s": float(batch / med),
        "mu_per_s": float(batch / med),
    }


def bench_torch_cpu(model, c, z, batch: int, repeats: int) -> dict:
    import torch

    with torch.no_grad():
        model(c, z)  # warmup
        ts = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            model(c, z)
            ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    return {
        "backend": "torch CPU",
        "threads": {"torch_num_threads": torch.get_num_threads(), "cpu_count_logical": os.cpu_count()},
        "batch": batch,
        "repeats": repeats,
        "times_s": [round(t, 6) for t in ts],
        "median_s": round(med, 6),
        "samples_per_s": float(batch / med),
        "mu_per_s": float(batch / med),
    }


def bench_ort_cuda(path: Path, feeds: dict, ref, batch: int, repeats: int) -> dict:
    import numpy as np
    import onnxruntime as ort
    import torch

    so = ort.SessionOptions()
    sess = ort.InferenceSession(str(path), so, providers=["CUDAExecutionProvider", "CPUExecutionProvider"])
    used = sess.get_providers()
    if "CUDAExecutionProvider" not in used:
        raise RuntimeError(f"CUDAExecutionProvider not active, got {used}")
    dev_id = int(sess.get_providers()[0] == "CUDAExecutionProvider") and 0
    io = sess.io_binding()
    for name, arr in feeds.items():
        io.bind_ortvalue_input(name, ort.OrtValue.ortvalue_from_numpy(arr, "cuda", 0))
    out_name = sess.get_outputs()[0].name
    io.bind_output(out_name, "cuda", 0)
    io.synchronize_inputs()
    sess.run_with_iobinding(io)  # warmup
    torch.cuda.synchronize()
    out_dev = io.get_outputs()[0].numpy()
    n = min(len(out_dev), ref.shape[0])
    diff_gpu = float(np.abs(out_dev[:n].astype(np.float64) - ref[:n].astype(np.float64)).max())
    ts = []
    for _ in range(repeats):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        sess.run_with_iobinding(io)
        torch.cuda.synchronize()
        ts.append(time.perf_counter() - t0)
    med = statistics.median(ts)
    return {
        "backend": "onnxruntime CUDAExecutionProvider",
        "providers_used": used,
        "device_id": dev_id,
        "io_binding": True,
        "h2d_in_timing": False,
        "gpu_name": torch.cuda.get_device_name(0),
        "batch": batch,
        "repeats": repeats,
        "times_s": [round(t, 6) for t in ts],
        "median_s": round(med, 6),
        "samples_per_s": float(batch / med),
        "mu_per_s": float(batch / med),
        "gpu_vs_torch_cpu_max_abs_diff": diff_gpu,
    }


def bench_torch_cuda(model, feeds: dict, ref, batch: int, repeats: int) -> dict:
    import copy

    import numpy as np
    import torch

    m = copy.deepcopy(model).cuda().eval()
    c = torch.from_numpy(feeds["c"]).cuda()
    z = torch.from_numpy(feeds["z"]).cuda()
    with torch.no_grad():
        out = m(c, z)
        torch.cuda.synchronize()
        diff = float(np.abs(out.cpu().numpy()[: ref.shape[0]].astype(np.float64) - ref.astype(np.float64)).max())
        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for _ in range(2):
            m(c, z)
        torch.cuda.synchronize()
        ts = []
        for _ in range(repeats):
            ev0.record()
            m(c, z)
            ev1.record()
            torch.cuda.synchronize()
            ts.append(ev0.elapsed_time(ev1) / 1000.0)
    med = statistics.median(ts)
    return {
        "backend": "torch CUDA",
        "gpu_name": torch.cuda.get_device_name(0),
        "h2d_in_timing": False,
        "batch": batch,
        "repeats": repeats,
        "times_s": [round(t, 6) for t in ts],
        "median_s": round(med, 6),
        "samples_per_s": float(batch / med),
        "mu_per_s": float(batch / med),
        "gpu_vs_torch_cpu_max_abs_diff": diff,
    }


def _extract_unsupported_ops(message: str) -> list[str]:
    """Torch's UnsupportedOperatorError names the offending op: "operator 'aten::sinh'"."""
    import re

    return sorted(set(re.findall(r"operator '([^']+)'", message)))


def _safe(fn, *args, **kwargs):
    try:
        return fn(*args, **kwargs)
    except Exception as exc:
        return {"error_type": f"{type(exc).__module__}.{type(exc).__name__}",
                "error_message": str(exc)[:4000],
                "traceback": traceback.format_exc()[-12000:]}


# --------------------------------------------------------------------------- #
# single job
# --------------------------------------------------------------------------- #
def run_job(name: str, exporter: str) -> dict:
    torch = __import__("torch")
    ort_dll_shim()
    import numpy as np
    import onnxruntime as ort

    model, spec, n_params = build_model(name)
    c_small, z_small = make_inputs(4, SEED, z_scale=1.0)
    path = ART / f"{name}_{exporter}.onnx"

    job = {
        "structure": name,
        "exporter": exporter,
        "status": "fail",
        "trained": False,
        "seed": SEED,
        "machine_load_at_job_start": load_probe(0.5),
        "spec": spec,
        "n_parameters": int(n_params),
        "opset_requested": OPSET_TARGET,
        "onnx_path": str(path.relative_to(ROOT)).replace("\\", "/"),
        "ort_available_providers": ort.get_available_providers(),
    }

    # A failed re-export must never be paired with a stale file from an earlier run.
    # Files are never deleted (docs/DATA_RETENTION.md): the old artifact is moved to tmp/j1_parts/stale/.
    if path.exists():
        stale_dir = PARTS / "stale"
        stale_dir.mkdir(parents=True, exist_ok=True)
        stale = stale_dir / f"{name}_{exporter}.onnx"
        shutil.move(str(path), str(stale))
        job["stale_onnx_moved_to"] = stale.relative_to(ROOT).as_posix()

    t_export = time.perf_counter()
    try:
        if exporter == "legacy":
            res = export_legacy(model, c_small, z_small, path)
        else:
            res = export_dynamo(model, c_small, z_small, path)
    except Exception as exc:
        tb = traceback.format_exc()
        job["export"] = {
            "error_type": f"{type(exc).__module__}.{type(exc).__name__}",
            "error_message": str(exc)[:4000],
            "traceback": tb[-12000:],
        }
        job["export_wall_s"] = round(time.perf_counter() - t_export, 3)
        job["error_type"] = job["export"]["error_type"]
        job["error"] = tb[-12000:]
        job["error_stage"] = "torch legacy exporter (torch.onnx.export dynamo=False) raised before writing ONNX"
        job["unsupported_ops"] = _extract_unsupported_ops(str(exc)) or None
        job["unsupported_ops_note"] = (
            "op named by torch.onnx.errors.UnsupportedOperatorError"
            if job["unsupported_ops"] else "no operator name parsed from the exporter error"
        )
        return job
    job["export"] = res
    job["export_wall_s"] = round(time.perf_counter() - t_export, 3)

    if not path.exists():
        job["error"] = (
            res.get("attempts", [{}])[-1].get("traceback")
            if exporter == "dynamo"
            else "export produced no ONNX file"
        )
        job["error_type"] = (
            res.get("attempts", [{}])[-1].get("error_type")
            if exporter == "dynamo"
            else "MissingFile"
        )
        job["unsupported_ops"] = None
        job["unsupported_ops_note"] = (
            "no op-level rejection reached; failure happens before ONNX op conversion"
            if exporter == "dynamo"
            else "export produced no file"
        )
        job["error_stage"] = (
            "torch.onnx.export(dynamo=True) -> torch.export -> run_decompositions, before ONNX op conversion"
            if exporter == "dynamo"
            else "unknown"
        )
        return job

    job["status"] = "success"
    job["onnx"] = _safe(onnx_meta, path)

    # ---- parity on the exported module (small batch) ----
    c_p, z_p = make_inputs(PARITY_N, SEED + 1, z_scale=2.0)
    with torch.no_grad():
        ref = _numpy(model(c_p, z_p))
    feeds = {"c": _numpy(c_p).astype(np.float32), "z": _numpy(z_p).astype(np.float32)}
    job["parity"] = _safe(parity_ort_cpu, path, ref, feeds)
    if "error_type" in job["parity"]:
        job["status"] = "success_but_parity_failed"

    # ---- speed, batch 1e6 ----
    c_b, z_b = make_inputs(BENCH_N, SEED + 2, z_scale=1.0)
    feeds_b = {"c": _numpy(c_b).astype(np.float32), "z": _numpy(z_b).astype(np.float32)}
    with torch.no_grad():
        ref_b = _numpy(model(c_b, z_b))

    speed = {}
    speed["onnxruntime_cpu"] = timed_bench(bench_ort_cpu, path, feeds_b, BENCH_N, CPU_REPEATS)
    speed["torch_cpu"] = timed_bench(bench_torch_cpu, model, c_b, z_b, BENCH_N, CPU_REPEATS)
    speed["onnxruntime_cuda"] = timed_bench(bench_ort_cuda, path, feeds_b, ref_b, BENCH_N, GPU_REPEATS)
    speed["torch_cuda"] = timed_bench(bench_torch_cuda, model, feeds_b, ref_b, BENCH_N, GPU_REPEATS)
    job["speed"] = speed
    job["speed_batch"] = BENCH_N
    # Lead instruction: make explicit which batch was used where (the 1e6 batch is
    # never an export dummy; export always traces 4 rows).
    job["batch_usage"] = {
        "export_dummy_rows": 4,
        "parity_rows": PARITY_N,
        "bench_rows": BENCH_N,
        "note": (
            "export (both exporters) always traced with a 4-row dummy; 1024 rows only for the "
            "torch-vs-onnxruntime parity; 1e6 rows only for the timing benches"
        ),
    }
    job["machine_busy_pct_during_benches"] = {
        k: ((v.get("load_during_bench") or {}).get("machine_busy_pct") if isinstance(v, dict) else None)
        for k, v in speed.items()
    }
    return job


def run_dynamo_repro() -> dict:
    """Minimal proof that the dynamo=True failure is a torch 2.11.0 env bug, not zuko."""
    torch = __import__("torch")
    ort_dll_shim()

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.l = torch.nn.Linear(8, 3)

        def forward(self, c, z):
            return self.l(torch.cat([c, z], dim=-1))

    out = {"trained": False, "purpose": "minimal nn.Linear model, dynamo=True export"}
    c, z = make_inputs(4, SEED)
    try:
        with torch.no_grad():
            torch.onnx.export(Tiny().eval(), (c, z), str(PARTS / "_repro_tiny.onnx"),
                              opset_version=OPSET_TARGET, dynamo=True,
                              input_names=["c", "z"], output_names=["r"])
        out["status"] = "success"
    except Exception as exc:
        out["status"] = "fail"
        out["error_type"] = f"{type(exc).__module__}.{type(exc).__name__}"
        out["error_message"] = str(exc)[:4000]
        out["traceback"] = traceback.format_exc()[-14000:]
    return out


# --------------------------------------------------------------------------- #
# driver
# --------------------------------------------------------------------------- #
def _py() -> str:
    return str(REPO / ".venv" / "Scripts" / "python.exe")


def run_driver(only: list[str] | None = None) -> int:
    ART.mkdir(parents=True, exist_ok=True)
    PARTS.mkdir(parents=True, exist_ok=True)
    VERIFY.mkdir(parents=True, exist_ok=True)
    script = str(Path(__file__).resolve())

    repro_part = PARTS / "_dynamo_env_repro.json"
    jobs = [j for j in JOBS if (not only or f"{j[0]}:{j[1]}" in only)]

    todo = [("repro", repro_part)]
    for name, exporter in jobs:
        todo.append((f"{name}:{exporter}", PARTS / f"{name}_{exporter}.json"))

    for tag, part in todo:
        log = PARTS / (part.stem + ".log")
        if tag == "repro":
            cmd = [_py(), script, "--repro-dynamo", "--out", str(part)]
        else:
            name, exporter = tag.split(":")
            cmd = [_py(), script, "--one", name, exporter, "--out", str(part)]
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        t0 = time.perf_counter()
        timed_out = False
        with open(log, "w", encoding="utf-8") as fh:
            try:
                proc = subprocess.run(
                    cmd, cwd=str(ROOT), stdout=fh, stderr=subprocess.STDOUT, env=env,
                    timeout=JOB_TIMEOUT_S,
                )
                rc = proc.returncode
            except subprocess.TimeoutExpired:
                timed_out = True
                rc = "timeout"
        elapsed = time.perf_counter() - t0
        print(f"[driver] {tag:28s} exit={rc} {elapsed:7.1f}s -> {part}", flush=True)
        if timed_out:
            name_, exporter_ = (tag.split(":") if ":" in tag else (tag, "repro"))
            part.write_text(json.dumps({
                "structure": name_,
                "exporter": exporter_,
                "status": "fail",
                "error_type": "JobTimeout",
                "error": (
                    f"hard timeout: job exceeded J1_JOB_TIMEOUT_S={JOB_TIMEOUT_S} s and was killed; "
                    f"log {log.relative_to(ROOT).as_posix()}"
                ),
                "job_timeout_s": JOB_TIMEOUT_S,
                "job_wall_s": round(elapsed, 1),
            }, indent=2), encoding="utf-8")
        elif rc != 0 and not part.exists():
            part.write_text(json.dumps({
                "structure": tag.split(":")[0] if ":" in tag else tag,
                "exporter": tag.split(":")[1] if ":" in tag else "repro",
                "status": "fail",
                "error_type": "SubprocessExit",
                "error": f"exit code {proc.returncode}; see {log}",
            }, indent=2), encoding="utf-8")

    if os.environ.get("J1_SKIP_ASSEMBLE") != "1":
        assemble(jobs, repro_part)
    else:
        print("[driver] J1_SKIP_ASSEMBLE=1: verify JSON not rewritten by this subset run", flush=True)
    return 0


def findings(summary: list[dict]) -> list[str]:
    """Short number-bearing statements derived only from the measured rows (no speculation)."""

    def span(rows, key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return (min(vals), max(vals)) if vals else None

    out = []
    for exporter in ("legacy", "dynamo"):
        rows = [r for r in summary if r["exporter"] == exporter]
        ok = [r for r in rows if r["status"] == "success"]
        out.append(f"{exporter}: {len(ok)}/{len(rows)} structures exported successfully")
        ops = sorted({json.dumps(r["opset"], sort_keys=True) for r in ok if r.get("opset")})
        if ops:
            out.append(f"{exporter}: opset_import in the written files = {', '.join(ops)}")
        errs = sorted({str(r.get("error_type")) for r in rows if r.get("error_type")})
        if errs:
            out.append(f"{exporter}: failure types = {errs}")
        diff = span(ok, "max_abs_diff_cpu")
        if diff:
            out.append(
                f"{exporter}: torch-vs-onnxruntime CPU max |delta| on standardised r = "
                f"{diff[0]:.3e} .. {diff[1]:.3e} (batch 1024, float32)"
            )
        for key, label in (
            ("mu_per_s_ort_cpu", "onnxruntime CPU"),
            ("mu_per_s_torch_cpu", "torch CPU"),
            ("mu_per_s_ort_cuda", "onnxruntime CUDA"),
            ("mu_per_s_torch_cuda", "torch CUDA"),
        ):
            rng = span(ok, key)
            if rng:
                out.append(
                    f"{exporter}: {label} throughput (median) = {rng[0]:.3e} .. {rng[1]:.3e} mu/s (batch 1e6)"
                )
    n8 = [r for r in summary if r["structure"] == "N8" and r["exporter"] == "legacy"]
    n8b = [r for r in summary if r["structure"] == "N8_basicops" and r["exporter"] == "legacy"
           and r["status"] == "success"]
    if n8 and n8[0].get("status") == "fail" and n8b and isinstance(n8b[0].get("max_abs_diff_cpu"), (int, float)):
        out.append(
            f"N8: legacy export fails with {n8[0].get('error_type')} on {n8[0].get('unsupported_ops')}; "
            f"N8_basicops (same architecture/size, exp-based sinh) exports successfully and reaches "
            f"CPU parity max |delta| {n8b[0]['max_abs_diff_cpu']:.2e}"
        )
    succ = [r for r in summary if r["exporter"] == "legacy" and r["status"] == "success"]
    ok_gpu = [r for r in succ if isinstance(r.get("mu_per_s_ort_cuda"), (int, float))]
    bad_gpu = [r for r in succ if r.get("mu_per_s_ort_cuda") is None]
    if succ:
        out.append(
            f"onnxruntime CUDAExecutionProvider executed {len(ok_gpu)}/{len(succ)} exported graphs"
            + (f" ({', '.join(r['structure'] for r in ok_gpu)})" if ok_gpu else "")
            + (f"; it failed on {', '.join(r['structure'] for r in bad_gpu)} with the Expand/allocation "
               f"error recorded in those blocks" if bad_gpu else "")
        )
    busy = [
        r["machine_busy_pct_ort_cpu"]
        for r in summary
        if isinstance(r.get("machine_busy_pct_ort_cpu"), (int, float))
    ]
    if busy:
        out.append(
            f"load: machine busy {min(busy):.1f}% .. {max(busy):.1f}% during the onnxruntime CPU "
            f"benches (other workloads were co-running; see speed[*].load_during_bench); the listed "
            f"mu/s are therefore load-limited, not clean-machine ceilings"
        )
    return out


def assemble(jobs, repro_part: Path) -> None:
    import torch

    sys.path.insert(0, str(Path(__file__).resolve().parent))
    env = ort_dll_shim()
    import onnxruntime as ort

    blocks = {}
    for name, exporter in jobs:
        part = PARTS / f"{name}_{exporter}.json"
        if part.exists():
            blocks.setdefault(name, {})[exporter] = json.loads(part.read_text(encoding="utf-8"))
        else:
            blocks.setdefault(name, {})[exporter] = {"status": "fail", "error": "missing part file"}

    # Every block carries the full J1 field set, even when the exporter failed early.
    for name, by_exp in blocks.items():
        for exporter, blk in by_exp.items():
            ok = blk.get("status") == "success"
            for key in ("onnx", "parity", "speed", "export"):
                if key not in blk:
                    blk[key] = None
            blk["onnx_file_exists"] = bool(
                blk.get("onnx_path") and (ROOT / blk["onnx_path"]).exists()
            )
            if "unsupported_ops" not in blk:
                blk["unsupported_ops"] = [] if ok else None
                blk["unsupported_ops_note"] = (
                    "export succeeded; every emitted operator is supported by onnxruntime 1.23.2 "
                    "(CPUExecutionProvider parity run below)"
                    if ok
                    else "not reached: the export failed before ONNX operator conversion"
                )

    summary = []
    for name in blocks:
        for exporter, blk in blocks[name].items():
            parity = blk.get("parity") or {}
            sp = blk.get("speed") or {}
            row = {
                "structure": name,
                "exporter": exporter,
                "status": blk.get("status"),
                "max_abs_diff_cpu": parity.get("max_abs_diff") if isinstance(parity, dict) else None,
                "mu_per_s_ort_cpu": (sp.get("onnxruntime_cpu") or {}).get("mu_per_s"),
                "mu_per_s_torch_cpu": (sp.get("torch_cpu") or {}).get("mu_per_s"),
                "mu_per_s_ort_cuda": (sp.get("onnxruntime_cuda") or {}).get("mu_per_s"),
                "mu_per_s_torch_cuda": (sp.get("torch_cuda") or {}).get("mu_per_s"),
                "onnx_size_bytes": (blk.get("onnx") or {}).get("size_bytes"),
                "opset": (blk.get("onnx") or {}).get("opset_import"),
                "ir_version": (blk.get("onnx") or {}).get("ir_version"),
                "node_count": (blk.get("onnx") or {}).get("node_count"),
                "n_op_types": (blk.get("onnx") or {}).get("n_op_types"),
                "n_parameters": blk.get("n_parameters"),
                "error_type": blk.get("error_type"),
                "unsupported_ops": blk.get("unsupported_ops"),
                "gpu_vs_torch_cpu_max_abs_diff": (sp.get("onnxruntime_cuda") or {}).get(
                    "gpu_vs_torch_cpu_max_abs_diff"
                ),
                "machine_busy_pct_ort_cpu": ((sp.get("onnxruntime_cpu") or {}).get(
                    "load_during_bench") or {}).get("machine_busy_pct") if isinstance(sp, dict) else None,
            }
            for tag, pairs in (
                ("cpu", {"onnxruntime_cpu": row["mu_per_s_ort_cpu"],
                         "torch_cpu": row["mu_per_s_torch_cpu"]}),
                ("gpu", {"onnxruntime_cuda": row["mu_per_s_ort_cuda"],
                         "torch_cuda": row["mu_per_s_torch_cuda"]}),
            ):
                ok = {k: v for k, v in pairs.items() if isinstance(v, (int, float))}
                row[f"mu_per_s_{tag}_best"] = max(ok.values()) if ok else None
                row[f"{tag}_backend_best"] = max(ok, key=ok.get) if ok else None
            summary.append(row)

    doc = {
        "task": "T7a/J1",
        "title": "ONNX export feasibility of the untrained cNF / CFM graphs",
        "generated_utc": _dt.datetime.now(_dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "workspace": str(ROOT),
        "script": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus_fastsim/code/t7a_j1_onnx.py",
        "command": "C:\\Users\\AhrixMarin\\Desktop\\otus_program\\.venv\\Scripts\\python.exe code\\t7a_j1_onnx.py",
        "trained": False,
        "training_note": (
            "No network was trained (task rule R2). Weights are the random initialisation "
            "produced under torch.manual_seed(20261106); only export, parity and timing are measured."
        ),
        "seed": SEED,
        "opset_requested": OPSET_TARGET,
        "host": host_info(),
        "versions": versions(),
        "onnxruntime": {
            "available_providers": ort.get_available_providers(),
            "dll_shim": env,
            "dll_shim_note": (
                "onnxruntime-gpu 1.23.2 exposes CUDAExecutionProvider only after torch/lib "
                "(cudart64_12, cublas64_12, cudnn64_9, ...) is added to the DLL search path; "
                "without the shim onnxruntime reports only CPUExecutionProvider (and Azure)."
            ),
        },
        "onnxruntime_cuda_usage": {
            "cuda_graphs_ok": sorted(
                f"{n}:{e}" for n, by_exp in blocks.items() for e, b in by_exp.items()
                if b.get("status") == "success"
                and isinstance(((b.get("speed") or {}).get("onnxruntime_cuda") or {}).get("mu_per_s"), (int, float))
            ),
            "cuda_graphs_failed": sorted(
                f"{n}:{e}" for n, by_exp in blocks.items() for e, b in by_exp.items()
                if b.get("status") == "success"
                and ((b.get("speed") or {}).get("onnxruntime_cuda") or {}).get("error_type")
            ),
            "note": (
                "CUDAExecutionProvider loaded and executed the two F1 (CFM) graphs; on both cNF graphs "
                "the session ran but execution failed inside an Expand node with a bogus broadcast shape "
                "(LeftShape/RightShape and/or ~305 GB allocation), full errors in structures[*].legacy.speed."
                "onnxruntime_cuda.error_message. torch CUDA executed every exported graph, so the GPU "
                "column falls back to torch CUDA where ORT CUDA failed."
            ),
        },
        "prereg_refs": {
            "cnf": "docs/PREREG_G2.md:53-66",
            "cfm": "docs/PREREG_G2.md:68-77",
            "speed_unit": "docs/PREREG_G2.md:101 (mu/s = muons per second, batch 1e6)",
        },
        "benchmark_protocol": {
            "batch": BENCH_N,
            "cpu_repeats": CPU_REPEATS,
            "gpu_repeats": GPU_REPEATS,
            "reducer": "median",
            "cpu_onnxruntime_threads": "default (SessionOptions.intra_op_num_threads = 0)",
            "gpu_timing": "inputs resident on device (io_binding for ORT, .cuda() for torch); H2D/D2H excluded",
            "parity": f"batch {PARITY_N}, z scaled by 2.0 to also hit the |z|>5 linear spline tail",
            "export_dummy_rows": 4,
            "load_instrumentation": (
                "each timed bench records speed[*].load_during_bench: machine_busy_pct from "
                "Windows GetSystemTimes sampled over exactly that bench, plus this process's "
                "CPU seconds / wall seconds. Benches ran while other workloads were active on "
                "the same machine, so absolute mu/s are load-limited."
            ),
        },
        "job_timeout_s": JOB_TIMEOUT_S,
        "co_running_load_note": os.environ.get("J1_LOAD_NOTE", ""),
        "structures": blocks,
        "summary": summary,
        "findings": findings(summary),
        "dynamo_env_bug_repro": json.loads(repro_part.read_text(encoding="utf-8")) if repro_part.exists() else None,
        "notes": [
            "torch 2.11.0 legacy exporter (dynamo=False) prints 'Exporting to ONNX opset version 21 "
            "is not supported ... The highest opset version supported is 20', but the written file "
            "records opset 21 (structures[*].*.onnx.opset_import); both facts are reported as measured.",
            "dynamo=True fails before ONNX operator conversion in torch 2.11.0's "
            "_prepare_exported_program_for_export -> run_decompositions step "
            "(AttributeError: 'LeafSpec' object has no attribute 'type'); a minimal nn.Linear model "
            "fails identically, see dynamo_env_bug_repro.",
            "zuko 1.6.0 RQS locates the spline bin with sum(seq < value[..., None], dim=-1) "
            "(zuko/transforms.py:521-523), not aten::searchsorted, so the 'avoid searchsorted' "
            "rewrite of task item 5 was not needed.",
            "N8's aten::sinh has no symbolic in torch 2.11.0's legacy exporter at opset 18, 20 or 21 "
            "(probe: tmp/t7a_j1_probe_sinh.py, UnsupportedOperatorError). N8_basicops keeps the asinh "
            "pre-transform and writes the sampling-direction sinh as 0.5*(exp(x)-exp(-x)), which is "
            "the task item 5 basic-operator fallback applied to the operator that actually failed.",
            "F1 speed graphs use r[..., :1] * 0.0 + t instead of torch.new_full((batch,1), t): the "
            "latter exports ConstantOfShape, which onnxruntime 1.23.2 CUDAExecutionProvider failed on "
            "with a ~305 GB allocation request at every batch size tested (tmp/t7a_j1_probe_f1_cuda.py).",
        ],
    }
    out = VERIFY / "J1_onnx_feasibility.json"
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[driver] wrote {out} ({out.stat().st_size} bytes)")
    for row in summary:
        print(f"  {row['structure']:16s} {row['exporter']:7s} {str(row['status']):12s} "
              f"diff={row['max_abs_diff_cpu']} opset={row['opset']} "
              f"cpu={row['mu_per_s_ort_cpu']} gpu={row['mu_per_s_ort_cuda']}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--one", nargs=2, metavar=("STRUCT", "EXPORTER"))
    ap.add_argument("--repro-dynamo", action="store_true")
    ap.add_argument("--out")
    ap.add_argument("--only", nargs="*", default=None, help="driver subset, e.g. N1:legacy")
    ap.add_argument("--assemble", action="store_true", help="re-assemble verify JSON from existing parts")
    args = ap.parse_args()

    if args.assemble:
        PARTS.mkdir(parents=True, exist_ok=True)
        assemble(JOBS, PARTS / "_dynamo_env_repro.json")
        return 0

    PARTS.mkdir(parents=True, exist_ok=True)
    if args.repro_dynamo:
        res = run_dynamo_repro()
        Path(args.out).write_text(json.dumps(res, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[repro] status={res['status']} -> {args.out}")
        return 0

    if args.one:
        name, exporter = args.one
        job = run_job(name, exporter)
        Path(args.out).write_text(json.dumps(job, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[job] {name} {exporter} status={job['status']} -> {args.out}")
        return 0

    return run_driver(args.only)


if __name__ == "__main__":
    sys.exit(main())
