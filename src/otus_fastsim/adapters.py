"""Uniform model adapters for the G2 evaluation harness (T7a J8).

A model is any io_v1 map from generated muon kinematics plus caller-supplied
standard-normal noise to reconstructed kinematics. The harness owns the noise
draw (fixed seed), so every model is evaluated through exactly one call shape:

    adapter.forward(gen, z) -> {"pt_reco", "eta_reco", "phi_reco", "q_reco", "flags"}

Two backends cover everything planned through T7b/G2:

* onnx  -- an exported io_v1 ONNX graph run through onnxruntime (CPU by default).
* torch -- an in-memory torch.nn.Module with the io_v1 forward signature.

Adapters add no randomness, no calibration and no post-processing. They only batch
large inputs, cast to the dtypes declared by schema/io_v1.yaml and attach
provenance metadata (file sha256, parameter count) for the evaluation JSON.

Spec files (one model per dict, see from_spec):

    {"name": "B0", "backend": "onnx", "path": "artifacts/b0_gauss_io_v1.onnx",
     "params": ["artifacts/b0_gauss_params_v1.json"]}

    {"name": "B5", "backend": "torch",
     "class": "otus_fastsim.models.b5_refine:B5Refine",
     "class_kwargs": {"weights_path": "artifacts/b5_refine_v1.pt"},
     "params": ["artifacts/b5_refine_v1.pt"]}
"""
from __future__ import annotations

import hashlib
import importlib
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence, runtime_checkable

import numpy as np

from . import paths

__all__ = [
    "Adapter",
    "OnnxAdapter",
    "TorchAdapter",
    "GEN_KEYS",
    "OUTPUT_KEYS",
    "sha256_file",
    "from_spec",
    "resolve_path",
]

GEN_KEYS: tuple[str, ...] = ("q", "pt", "eta", "phi")
OUTPUT_KEYS: tuple[str, ...] = ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")

#: Rows per forward pass; large enough to keep onnxruntime busy, small enough that a
#: 1e6-row evaluation peaks well below the 64 GiB the workstation has.
DEFAULT_CHUNK = 262_144


def sha256_file(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resolve_path(path: Path | str | None, root: Path | None = None) -> Path | None:
    """Resolve a spec path against the repository root unless it is absolute."""
    if path is None:
        return None
    candidate = Path(path)
    if candidate.is_absolute():
        return candidate
    if root is None and candidate.parts and candidate.parts[0] == "artifacts":
        return paths.artifacts_root().joinpath(*candidate.parts[1:])
    return Path(root or paths.repo_root()) / candidate


def _cast_gen(gen: Mapping[str, np.ndarray]) -> dict[str, np.ndarray]:
    missing = [key for key in GEN_KEYS if key not in gen]
    if missing:
        raise KeyError(f"generator inputs missing {missing}; got keys {sorted(gen)}")
    out = {"q": np.ascontiguousarray(np.asarray(gen["q"]).astype(np.int8))}
    for key in ("pt", "eta", "phi"):
        out[key] = np.ascontiguousarray(np.asarray(gen[key], dtype=np.float32))
    n = out["pt"].shape[0]
    for key, value in out.items():
        if value.shape != (n,):
            raise ValueError(f"generator input {key!r} has shape {value.shape}, expected ({n},)")
    return out


def _check_z(z: np.ndarray, n: int) -> np.ndarray:
    z = np.ascontiguousarray(np.asarray(z, dtype=np.float32))
    if z.shape != (n, 3):
        raise ValueError(f"z has shape {z.shape}, expected ({n}, 3)")
    return z


def _validate_output(result: Mapping[str, np.ndarray], n: int, name: str) -> dict[str, np.ndarray]:
    missing = [key for key in OUTPUT_KEYS if key not in result]
    if missing:
        raise KeyError(f"model {name!r} did not return {missing}")
    out: dict[str, np.ndarray] = {}
    for key in ("pt_reco", "eta_reco", "phi_reco"):
        out[key] = np.asarray(result[key], dtype=np.float64).reshape(n)
    out["q_reco"] = np.asarray(result["q_reco"]).astype(np.int8).reshape(n)
    out["flags"] = np.asarray(result["flags"]).astype(np.uint8).reshape(n)
    bad = ~np.isfinite(out["pt_reco"]) | ~np.isfinite(out["eta_reco"]) | ~np.isfinite(out["phi_reco"])
    if bad.any():
        raise ValueError(f"model {name!r} returned {int(bad.sum())} non-finite rows")
    return out


@runtime_checkable
class Adapter(Protocol):
    """Minimal model surface the evaluation harness relies on."""

    name: str
    metadata: dict[str, Any]

    def forward(
        self,
        gen: Mapping[str, np.ndarray],
        z: np.ndarray,
        *,
        chunk: int = DEFAULT_CHUNK,
    ) -> dict[str, np.ndarray]:
        ...


class _BaseAdapter:
    """Shared batching; subclasses implement _forward_batch."""

    def __init__(self, name: str, *, metadata: Mapping[str, Any] | None = None, chunk: int = DEFAULT_CHUNK):
        self.name = str(name)
        self.chunk = int(chunk)
        self.metadata: dict[str, Any] = {"name": self.name}
        if metadata:
            self.metadata.update(dict(metadata))

    def _forward_batch(self, gen: Mapping[str, np.ndarray], z: np.ndarray) -> Mapping[str, np.ndarray]:
        raise NotImplementedError

    def forward(
        self,
        gen: Mapping[str, np.ndarray],
        z: np.ndarray,
        *,
        chunk: int | None = None,
    ) -> dict[str, np.ndarray]:
        gen_cast = _cast_gen(gen)
        n = int(gen_cast["pt"].shape[0])
        z_cast = _check_z(z, n)
        step = int(self.chunk if chunk is None else chunk)
        if step <= 0:
            raise ValueError(f"chunk must be positive, got {step}")
        if n == 0:
            return {
                "pt_reco": np.zeros(0), "eta_reco": np.zeros(0), "phi_reco": np.zeros(0),
                "q_reco": np.zeros(0, dtype=np.int8), "flags": np.zeros(0, dtype=np.uint8),
            }
        pieces: dict[str, list[np.ndarray]] = {key: [] for key in OUTPUT_KEYS}
        for start in range(0, n, step):
            stop = min(start + step, n)
            batch_gen = {key: value[start:stop] for key, value in gen_cast.items()}
            produced = self._forward_batch(batch_gen, z_cast[start:stop])
            checked = _validate_output(produced, stop - start, self.name)
            for key in OUTPUT_KEYS:
                pieces[key].append(checked[key])
        return {key: np.concatenate(values) for key, values in pieces.items()}


class TorchAdapter(_BaseAdapter):
    """Wrap an io_v1 torch.nn.Module; runs on CPU unless a device is given."""

    def __init__(
        self,
        name: str,
        model: Any,
        *,
        device: str | None = None,
        metadata: Mapping[str, Any] | None = None,
        chunk: int = DEFAULT_CHUNK,
    ):
        import torch

        self.model = model
        self.device = torch.device(device) if device is not None else None
        if self.device is not None:
            self.model.to(self.device)
        self.model.eval()
        info: dict[str, Any] = {"backend": "torch", "device": str(self.device or "cpu")}
        info["n_params"] = int(sum(p.numel() for p in self.model.parameters()))
        if metadata:
            info.update(dict(metadata))
        super().__init__(name, metadata=info, chunk=chunk)

    def _forward_batch(self, gen: Mapping[str, np.ndarray], z: np.ndarray) -> Mapping[str, np.ndarray]:
        import torch

        args = [
            torch.from_numpy(np.asarray(gen["q"], dtype=np.int8)),
            torch.from_numpy(np.asarray(gen["pt"], dtype=np.float32)),
            torch.from_numpy(np.asarray(gen["eta"], dtype=np.float32)),
            torch.from_numpy(np.asarray(gen["phi"], dtype=np.float32)),
            torch.from_numpy(z),
        ]
        if self.device is not None:
            args = [value.to(self.device) for value in args]
        with torch.no_grad():
            result = self.model(*args)
        return {key: np.asarray(value.detach().cpu()) for key, value in result.items()}


class OnnxAdapter(_BaseAdapter):
    """Wrap an exported io_v1 ONNX graph; CPU execution provider by default."""

    def __init__(
        self,
        name: str,
        path: Path | str,
        *,
        providers: Sequence[str] | None = None,
        metadata: Mapping[str, Any] | None = None,
        chunk: int = DEFAULT_CHUNK,
    ):
        import onnxruntime as ort

        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"ONNX model not found: {self.path}")
        provider_list = list(providers or ["CPUExecutionProvider"])
        self.session = ort.InferenceSession(str(self.path), providers=provider_list)
        self.input_names = [item.name for item in self.session.get_inputs()]
        self.output_names = [item.name for item in self.session.get_outputs()]
        info: dict[str, Any] = {
            "backend": "onnx",
            "path": str(self.path),
            "sha256": sha256_file(self.path),
            "size_bytes": self.path.stat().st_size,
            "providers": list(self.session.get_providers()),
            "inputs": self.input_names,
            "outputs": self.output_names,
        }
        if metadata:
            info.update(dict(metadata))
        super().__init__(name, metadata=info, chunk=chunk)

    def _forward_batch(self, gen: Mapping[str, np.ndarray], z: np.ndarray) -> Mapping[str, np.ndarray]:
        feed = {
            "q": np.asarray(gen["q"], dtype=np.int8),
            "pt": np.asarray(gen["pt"], dtype=np.float32),
            "eta": np.asarray(gen["eta"], dtype=np.float32),
            "phi": np.asarray(gen["phi"], dtype=np.float32),
            "z": z,
        }
        produced = self.session.run(None, feed)
        return dict(zip(self.output_names, produced))


def _import_object(dotted: str) -> Any:
    if ":" in dotted:
        module_name, attr = dotted.split(":", 1)
    elif "." in dotted:
        module_name, attr = dotted.rsplit(".", 1)
    else:
        raise ValueError(f"class reference {dotted!r} must be 'module:attr'")
    module = importlib.import_module(module_name)
    return getattr(module, attr)


def from_spec(spec: Mapping[str, Any], *, root: Path | None = None) -> Adapter:
    """Build one adapter from a JSON-style spec dict.

    Recognised keys: name (required), backend ("onnx" or "torch", required),
    path/providers for onnx, class/class_kwargs/device for torch, params (list of
    files to sha256 into metadata["params"]), metadata (extra free-form keys), chunk.
    """
    name = str(spec.get("name") or "").strip()
    if not name:
        raise ValueError("model spec needs a non-empty 'name'")
    backend = str(spec.get("backend") or "").strip().lower()
    extra = dict(spec.get("metadata") or {})
    params = spec.get("params") or []
    if isinstance(params, (str, Path)):
        params = [params]
    if params:
        entries = []
        for item in params:
            resolved = resolve_path(item, root)
            entries.append({"path": str(item), "sha256": sha256_file(resolved)})
        extra["params"] = entries
    chunk = int(spec.get("chunk", DEFAULT_CHUNK))

    if backend == "onnx":
        path = resolve_path(spec.get("path"), root)
        if path is None:
            raise ValueError(f"onnx spec for {name!r} needs a 'path'")
        return OnnxAdapter(name, path, providers=spec.get("providers"), metadata=extra, chunk=chunk)
    if backend == "torch":
        dotted = spec.get("class")
        if not dotted:
            raise ValueError(f"torch spec for {name!r} needs a 'class'")
        factory = _import_object(str(dotted))
        kwargs = dict(spec.get("class_kwargs") or {})
        resolved_kwargs: dict[str, Any] = {}
        for key, value in kwargs.items():
            if key.endswith("_path") and isinstance(value, str):
                resolved_kwargs[key] = str(resolve_path(value, root))
            else:
                resolved_kwargs[key] = value
        model = factory(**resolved_kwargs)
        return TorchAdapter(name, model, device=spec.get("device"), metadata=extra, chunk=chunk)
    raise ValueError(f"unknown backend {backend!r} for model {name!r}")
