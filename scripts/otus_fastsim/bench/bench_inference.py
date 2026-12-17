# -*- coding: utf-8 -*-
"""Inference benchmark for the io_v1 models (T5 stub_gauss, T6 b0_gauss).

Inputs are gen-level quantities (gen_pt, gen_eta, gen_phi, gen_charge).  The
stub benchmark uses the dataset test split; the B0 benchmark uses the val split
so that the test split is never read (T6 rule R3).  If the dataset is missing or
holds too few rows, inputs fall back to uniform sampling over the D4 grid and
the note in the JSON records the switch.

Backends: onnxruntime CPU (default intra-op threads and one thread), torch CPU,
and torch CUDA when a GPU is available.  Every run warms up 3 times and is then
timed 10 times; the median and the minimum wall-clock time are reported.

Usage:
    python bench/bench_inference.py --model-kind b0
    python bench/bench_inference.py [--batches 1000,10000,100000,1000000]
    python bench/bench_inference.py --config bench/baselines_config_v1.json

The --config mode benchmarks every model listed in a bench_baselines/v1 JSON file
(T7a J9): each entry may carry an ONNX artifact and/or a torch class with a loader,
so the same input tensors and the same timing loop cover all four baselines.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import statistics
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")) not in sys.path:
    sys.path.insert(0, str(Path(r"C:\Users\AhrixMarin\Desktop\otus_program\src")))

import otus_fastsim  # noqa: E402
from otus_fastsim import export, paths  # noqa: E402
from otus_fastsim.models.b0_gauss import B0Gauss  # noqa: E402
from otus_fastsim.models.stub_gauss import (  # noqa: E402
    DEFAULT_ETA_EDGES,
    DEFAULT_PT_EDGES,
    StubGauss,
    load_golden_payload,
)

DATASET = "sim12353_muons_v1"
DEFAULT_BATCHES = (1000, 10000, 100000, 1000000)
WARMUP = 3
REPEAT = 10
Z_SEED = 20261106
DEFAULT_PARAMS = Path(r"D:\otus_program_data\otus_fastsim\artifacts") / "b0_gauss_params_v1.json"
B0_MODEL_FILENAME = "b0_gauss_io_v1.onnx"


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def load_split_inputs(
    dataset: str,
    need: int,
    rng: np.random.Generator,
    *,
    split: int = 2,
    split_name: str = "test",
):
    """Return (q, pt, eta, phi, info) from one dataset split, or a D4 fallback."""
    q_parts, pt_parts, eta_parts, phi_parts = [], [], [], []
    got = 0
    available = 0
    try:
        root = paths.dataset_dir(dataset)
        shards = sorted(root.glob("part-*.npz"))
        if not shards:
            raise FileNotFoundError("no part-*.npz under " + str(root))
        for shard in shards:
            with np.load(shard, allow_pickle=False) as z:
                mask = z["split"] == split
                n_split = int(mask.sum())
                available += n_split
                if got >= need:
                    continue
                take = min(need - got, n_split)
                idx = np.flatnonzero(mask)[:take]
                q_parts.append(z["gen_charge"][idx].astype(np.int8))
                pt_parts.append(z["gen_pt"][idx].astype(np.float32))
                eta_parts.append(z["gen_eta"][idx].astype(np.float32))
                phi_parts.append(z["gen_phi"][idx].astype(np.float32))
                got += take
    except Exception as exc:  # noqa: BLE001 - the fallback is the point
        return _fallback_inputs(need, rng, "dataset unavailable: %s: %s" % (type(exc).__name__, exc))
    if got < need:
        return _fallback_inputs(
            need, rng, "dataset holds %d %s rows, %d requested" % (available, split_name, need)
        )
    info = {
        "kind": "dataset",
        "dataset": dataset,
        "dataset_dir": str(paths.dataset_dir(dataset)),
        "split": split_name,
        "split_index": int(split),
        "rows_used": int(need),
        "rows_available": int(available),
        "columns": ["gen_charge", "gen_pt", "gen_eta", "gen_phi"],
        "shards": len(shards),
    }
    return (
        np.concatenate(q_parts),
        np.concatenate(pt_parts),
        np.concatenate(eta_parts),
        np.concatenate(phi_parts),
        info,
    )


def _fallback_inputs(need: int, rng: np.random.Generator, reason: str):
    eta_edges = np.asarray(DEFAULT_ETA_EDGES, dtype=np.float64)
    pt_edges = np.asarray(DEFAULT_PT_EDGES, dtype=np.float64)
    cell = rng.integers(0, (len(eta_edges) - 1) * (len(pt_edges) - 1), size=need)
    ie = cell // (len(pt_edges) - 1)
    ip = cell % (len(pt_edges) - 1)
    eta = -rng.uniform(eta_edges[ie], eta_edges[ie + 1])
    pt = rng.uniform(pt_edges[ip], pt_edges[ip + 1])
    phi = rng.uniform(-np.pi, np.pi, size=need)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=need)
    info = {
        "kind": "d4_grid_uniform",
        "reason": reason,
        "grid": {
            "eta_edges": [float(v) for v in eta_edges],
            "pt_edges": [float(v) for v in pt_edges],
        },
        "split": None,
        "rows_used": int(need),
    }
    return q.astype(np.int8), pt.astype(np.float32), eta.astype(np.float32), phi.astype(np.float32), info


def _timed(fn, warmup: int, repeat: int, sync=None) -> dict:
    for _ in range(warmup):
        fn()
    if sync is not None:
        sync()
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        if sync is not None:
            sync()
        times.append(time.perf_counter() - t0)
    times.sort()
    return {
        "warmup": warmup,
        "repeat": repeat,
        "median_s": float(statistics.median(times)),
        "min_s": float(times[0]),
        "runs_s": [float(t) for t in times],
    }


def bench_ort(model_path: Path, q, pt, eta, phi, z, batches, warmup, repeat, *, label=None):
    import onnxruntime as ort

    results = []
    for thread_label, threads in (("default", 0), ("single_thread", 1)):
        opts = ort.SessionOptions()
        if threads:
            opts.intra_op_num_threads = threads
            opts.inter_op_num_threads = threads
        sess = ort.InferenceSession(str(model_path), sess_options=opts, providers=["CPUExecutionProvider"])
        for n in batches:
            feed = {
                "q": np.ascontiguousarray(q[:n]),
                "pt": np.ascontiguousarray(pt[:n]),
                "eta": np.ascontiguousarray(eta[:n]),
                "phi": np.ascontiguousarray(phi[:n]),
                "z": np.ascontiguousarray(z[:n]),
            }
            out_names = [o.name for o in sess.get_outputs()]
            timed = _timed(lambda: sess.run(out_names, feed), warmup, repeat)
            record = {
                "backend": "onnxruntime",
                "device": "cpu",
                "thread_mode": thread_label,
                "intra_op_num_threads": threads or "default",
                "batch": int(n),
                **timed,
                "muons_per_s_median": float(n / timed["median_s"]),
                "muons_per_s_min": float(n / timed["min_s"]),
            }
            if label is not None:
                record["model"] = label
            results.append(record)
    return results


def bench_torch(
    model_path: Path,
    golden_path: Path,
    q,
    pt,
    eta,
    phi,
    z,
    batches,
    warmup,
    repeat,
    *,
    model_kind: str = "stub",
    params_path: Path | None = None,
    label=None,
):
    if model_kind == "b0":
        model = B0Gauss.from_params_json(params_path)
    else:
        model = StubGauss(golden_path)
    return _bench_torch_module(model, q, pt, eta, phi, z, batches, warmup, repeat, label=label)


def _bench_torch_module(model, q, pt, eta, phi, z, batches, warmup, repeat, *, label=None):
    import torch

    model.eval()
    results = []
    for device in ("cpu", "cuda"):
        if device == "cuda" and not torch.cuda.is_available():
            continue
        dev = torch.device(device)
        model.to(dev)
        sync = torch.cuda.synchronize if device == "cuda" else None
        for n in batches:
            tensors = {
                "q": torch.from_numpy(np.ascontiguousarray(q[:n])).to(dev),
                "pt": torch.from_numpy(np.ascontiguousarray(pt[:n])).to(dev),
                "eta": torch.from_numpy(np.ascontiguousarray(eta[:n])).to(dev),
                "phi": torch.from_numpy(np.ascontiguousarray(phi[:n])).to(dev),
                "z": torch.from_numpy(np.ascontiguousarray(z[:n])).to(dev),
            }
            with torch.no_grad():
                timed = _timed(lambda: model(**tensors), warmup, repeat, sync=sync)
            record = {
                "backend": "torch",
                "device": device,
                "thread_mode": "torch_default",
                "torch_num_threads": int(torch.get_num_threads()),
                "batch": int(n),
                **timed,
                "muons_per_s_median": float(n / timed["median_s"]),
                "muons_per_s_min": float(n / timed["min_s"]),
            }
            if label is not None:
                record["model"] = label
            results.append(record)
    return results


def _repo_path(value) -> Path:
    """Resolve a config path against the repository root unless it is absolute."""
    candidate = Path(str(value))
    return candidate if candidate.is_absolute() else REPO_ROOT / candidate


def _kwarg(value):
    """Resolve path-like string kwargs against the repository root."""
    if isinstance(value, str) and value.endswith((".json", ".pt", ".pth", ".onnx", ".npz", ".npy")):
        return _repo_path(value)
    return value


def _load_torch_model(spec: dict):
    """Build a torch model from one benchmark config entry.

    Keys: torch_class ("module:Attr"), torch_kwargs (constructor kwargs; path-like
    strings resolve against the repo root), torch_loader
    ({"method": ..., "args": [...]}) for classmethod constructors.
    """
    dotted = spec.get("torch_class") or spec.get("class")
    if not dotted:
        return None
    module_name, _, attr = str(dotted).partition(":")
    if not attr:
        module_name, _, attr = str(dotted).rpartition(".")
    module = __import__(module_name, fromlist=[attr])
    obj = getattr(module, attr)
    kwargs = {key: _kwarg(value) for key, value in (spec.get("torch_kwargs") or {}).items()}
    loader = spec.get("torch_loader")
    if loader:
        args = [_kwarg(value) for value in (loader.get("args") or [])]
        return getattr(obj, str(loader["method"]))(*args, **kwargs)
    return obj(**kwargs)


def _environment() -> dict:
    import onnxruntime as ort
    import torch

    providers = []
    try:
        providers = ort.get_available_providers()
    except Exception:  # noqa: BLE001
        pass
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "torch": torch.__version__,
        "torch_cuda_available": bool(torch.cuda.is_available()),
        "torch_num_threads": int(torch.get_num_threads()),
        "torch_num_interop_threads": int(torch.get_num_interop_threads()),
        "onnxruntime": ort.__version__,
        "onnxruntime_providers": providers,
        "numpy": np.__version__,
        "cpu_count": int(__import__("os").cpu_count() or 0),
        "device": "NVIDIA GeForce RTX 4080 Laptop GPU" if torch.cuda.is_available() else "cpu",
    }


def run_config(config_path: Path, args) -> int:
    """Benchmark every model listed in a bench_baselines/v1 JSON config."""
    cfg_path = Path(config_path)
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    schema = cfg.get("schema")
    if schema not in (None, "bench_baselines/v1"):
        raise SystemExit("unexpected config schema: %r" % schema)
    dataset = str(cfg.get("dataset", DATASET))
    split = int(cfg.get("split", 1))
    split_name = str(cfg.get("split_name", "val"))
    batches = [int(b) for b in cfg.get("batches", list(DEFAULT_BATCHES))]
    if not batches or min(batches) <= 0:
        raise SystemExit("batch sizes must be positive")
    need = max(batches)

    rng = np.random.default_rng(Z_SEED)
    q, pt, eta, phi, input_info = load_split_inputs(dataset, need, rng, split=split, split_name=split_name)
    z = rng.standard_normal((need, 3)).astype(np.float32)

    results = []
    model_entries = []
    for spec in cfg.get("models") or []:
        label = str(spec.get("name") or spec.get("label") or "").strip()
        if not label:
            raise SystemExit("model entry without a name")
        entry = {"name": label}
        onnx = spec.get("onnx")
        if onnx:
            onnx_path = _repo_path(onnx)
            if not onnx_path.is_file():
                raise SystemExit("missing onnx model: " + str(onnx_path))
            entry["onnx"] = {
                "path": str(onnx_path),
                "sha256": paths.sha256_file(onnx_path),
                "size_bytes": onnx_path.stat().st_size,
            }
            results += bench_ort(
                onnx_path, q, pt, eta, phi, z, batches, args.warmup, args.repeat, label=label
            )
        model = _load_torch_model(spec)
        if model is not None:
            entry["torch"] = {
                "class": spec.get("torch_class") or spec.get("class"),
                "n_params": int(sum(p.numel() for p in model.parameters())),
            }
            results += _bench_torch_module(
                model, q, pt, eta, phi, z, batches, args.warmup, args.repeat, label=label
            )
        params = spec.get("params") or []
        if isinstance(params, (str, Path)):
            params = [params]
        if params:
            entry["params"] = [
                {
                    "path": str(_repo_path(value)),
                    "sha256": paths.sha256_file(_repo_path(value)) if _repo_path(value).is_file() else None,
                }
                for value in params
            ]
        if len(entry) == 1:
            raise SystemExit("model %r has neither onnx nor torch_class" % label)
        model_entries.append(entry)

    hardware_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "hardware.json"
    payload = {
        "benchmark": "baselines io_v1 inference",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": export.git_commit(),
        "package_version": otus_fastsim.__version__,
        "schema_version": "io_v1",
        "config": {"path": str(cfg_path), "sha256": paths.sha256_file(cfg_path)},
        "dataset": input_info,
        "models": model_entries,
        "noise": {"distribution": "standard normal", "seed": Z_SEED, "shape": [int(need), 3]},
        "timing": {"warmup": args.warmup, "repeat": args.repeat, "unit": "seconds, wall clock"},
        "environment": _environment(),
        "hardware_json": {
            "path": "bench/hardware.json",
            "exists": hardware_path.is_file(),
            "sha256": _sha256_bytes(hardware_path.read_bytes()) if hardware_path.is_file() else None,
        },
        "results": results,
        "notes": [
            "Timing covers one forward pass on preallocated device/host tensors.",
            "The installed onnxruntime build is CPU only; GPU timing comes from torch CUDA.",
            "ONNX timing uses the default intra-op thread count and a single-thread variant; "
            "PREREG_G2 C6 uses the default-thread number.",
        ],
    }
    out = Path(args.out) if args.out else Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "results_baselines_v1.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote " + str(out))
    top = max(batches)
    for entry in model_entries:
        best = {}
        for record in results:
            if record.get("model") != entry["name"] or record["batch"] != top:
                continue
            key = (record["backend"], record["device"])
            rate = record["muons_per_s_median"]
            if key not in best or rate > best[key]:
                best[key] = rate
        print(
            "%-10s %s"
            % (entry["name"], "  ".join("%s/%s %.3e mu/s" % (k[0], k[1], v) for k, v in sorted(best.items())))
        )
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batches", default=",".join(str(b) for b in DEFAULT_BATCHES))
    ap.add_argument("--model-kind", choices=("stub", "b0"), default="stub")
    ap.add_argument("--out", default=None)
    ap.add_argument("--model", default=None)
    ap.add_argument("--params", default=str(DEFAULT_PARAMS))
    ap.add_argument("--dataset", default=DATASET)
    ap.add_argument("--warmup", type=int, default=WARMUP)
    ap.add_argument("--repeat", type=int, default=REPEAT)
    ap.add_argument(
        "--config",
        default=None,
        help="bench_baselines/v1 JSON listing models to benchmark (overrides --model-kind)",
    )
    args = ap.parse_args(argv)

    if args.config:
        return run_config(Path(args.config), args)

    batches = [int(b) for b in args.batches.split(",") if b.strip()]
    if not batches or min(batches) <= 0:
        ap.error("batch sizes must be positive")
    need = max(batches)
    kind = args.model_kind

    golden_payload, golden_source = load_golden_payload(None)
    if kind == "b0":
        params_path = Path(args.params)
        if not params_path.is_file():
            ap.error("B0 parameter table missing: " + str(params_path))
        default_model = export.default_model_path(B0_MODEL_FILENAME)
        out_path = Path(args.out) if args.out else Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "results_b0_gauss.json"
        split, split_name = 1, "val"
    else:
        params_path = None
        default_model = export.default_model_path()
        out_path = Path(args.out) if args.out else Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "results_stub_gauss.json"
        split, split_name = 2, "test"
    model_path = Path(args.model) if args.model else default_model
    if not model_path.is_file():
        print("model missing, exporting: " + str(model_path))
        if kind == "b0":
            export.export_model(
                model=B0Gauss.from_params_json(params_path),
                out=model_path,
                filename=model_path.name,
                selfcheck=False,
            )
        else:
            export.export_model(out=model_path, golden=None, selfcheck=False)
    meta = export.read_metadata(model_path)

    rng = np.random.default_rng(Z_SEED)
    q, pt, eta, phi, input_info = load_split_inputs(
        args.dataset, need, rng, split=split, split_name=split_name
    )
    z = rng.standard_normal((need, 3)).astype(np.float32)

    results = []
    results += bench_ort(model_path, q, pt, eta, phi, z, batches, args.warmup, args.repeat)
    results += bench_torch(
        model_path,
        golden_source.path,
        q,
        pt,
        eta,
        phi,
        z,
        batches,
        args.warmup,
        args.repeat,
        model_kind=kind,
        params_path=params_path,
    )

    hardware_path = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\bench") / "hardware.json"
    payload = {
        "benchmark": ("b0_gauss" if kind == "b0" else "stub_gauss") + " io_v1 inference",
        "created_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "git_commit": export.git_commit(),
        "package_version": otus_fastsim.__version__,
        "schema_version": meta.get("schema_version"),
        "model": {
            "path": str(model_path),
            "model_id": meta.get("model_id"),
            "params_version": meta.get("params_version"),
            "sha256": paths.sha256_file(model_path),
            "size_bytes": model_path.stat().st_size,
            "opset": meta.get("opset"),
        },
        "golden_values": {
            "dataset": golden_source.dataset,
            "sha256": golden_source.sha256,
        },
        "inputs": input_info,
        "noise": {"distribution": "standard normal", "seed": Z_SEED, "shape": [int(need), 3]},
        "timing": {"warmup": args.warmup, "repeat": args.repeat, "unit": "seconds, wall clock"},
        "environment": _environment(),
        "hardware_json": {
            "path": "bench/hardware.json",
            "exists": hardware_path.is_file(),
            "sha256": _sha256_bytes(hardware_path.read_bytes()) if hardware_path.is_file() else None,
        },
        "results": results,
        "notes": [
            "Timing covers one forward pass on preallocated device/host tensors.",
            "The installed onnxruntime build is CPU only; GPU timing comes from torch CUDA.",
        ],
    }
    if params_path is not None:
        payload["params"] = {
            "path": str(params_path),
            "sha256": paths.sha256_file(params_path),
            "size_bytes": params_path.stat().st_size,
        }
        payload["notes"].append(
            "B0 inputs are the val split (split==1) gen_* columns so the test split is never read (T6 R3); "
            "the T5 stub benchmark used the test split, so only the input source differs."
        )
    out = out_path
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print("wrote " + str(out))
    for r in results:
        if r["batch"] == max(batches):
            print(
                "%-12s %-6s %-13s n=%d median %.4f s  %.1f mu/s"
                % (
                    r["backend"],
                    r["device"],
                    r["thread_mode"],
                    r["batch"],
                    r["median_s"],
                    r["muons_per_s_median"],
                )
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
