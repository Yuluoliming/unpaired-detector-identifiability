"""Export the placeholder model to ONNX, carrying io_v1 provenance metadata.

The graph takes (q, pt, eta, phi, z) with a dynamic leading batch dimension and
returns (pt_reco, eta_reco, phi_reco, q_reco, flags). Variant selection is a Python
level concern (api.validate_variant); the exported graph is the nominal variant 0.

Torch 2.11 defaults to the dynamo exporter, which needs onnxscript; the legacy
(TorchScript) exporter is requested explicitly because it is the one installed and it
produces a graph onnxruntime 1.23 runs without extra dependencies.
"""
from __future__ import annotations

import dataclasses
import datetime
import json
import subprocess
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch

from . import __version__, paths
from .models.stub_gauss import StubGauss
from .schema import load_schema

__all__ = [
    "DEFAULT_OPSET",
    "INPUT_NAMES",
    "OUTPUT_NAMES",
    "MODEL_FILENAME",
    "ExportResult",
    "default_model_path",
    "artifact_dir",
    "export_model",
    "add_metadata",
    "read_metadata",
    "parity_check",
    "git_commit",
    "main",
]

#: Latest ONNX opset accepted by the installed onnxruntime (1.23 supports 21+); the
#: legacy exporter accepts it as well, and IR 10 is emitted.
DEFAULT_OPSET = 21

INPUT_NAMES: tuple[str, ...] = ("q", "pt", "eta", "phi", "z")
OUTPUT_NAMES: tuple[str, ...] = ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")

MODEL_FILENAME = "stub_gauss_io_v1.onnx"


def artifact_dir(root: Path | None = None) -> Path:
    path = Path(root) / "artifacts" if root else paths.artifacts_root()
    path.mkdir(parents=True, exist_ok=True)
    return path


def default_model_path(filename: str | None = None) -> Path:
    return artifact_dir() / (filename or MODEL_FILENAME)


def git_commit(repository: Path | None = None) -> str:
    """Short HEAD of the repository, or a marker when it is not a git checkout."""
    cwd = Path(repository or paths.repo_root())
    try:
        done = subprocess.run(
            ["git", "rev-parse", "--short=12", "HEAD"],
            cwd=str(cwd),
            capture_output=True,
            text=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return "no-git"
    if done.returncode != 0:
        return "no-git"
    return done.stdout.strip() or "no-git"


def _tensor_inputs(n: int = 8, seed: int = 20261106) -> tuple[torch.Tensor, ...]:
    """Deterministic batch that spans the grid and both out-of-range tails."""
    rng = np.random.default_rng(seed)
    pt = np.exp(rng.uniform(np.log(3.0), np.log(260.0), size=n)).astype(np.float32)
    eta = rng.uniform(-2.55, 2.55, size=n).astype(np.float32)
    phi = rng.uniform(-np.pi, np.pi, size=n).astype(np.float32)
    q = rng.choice(np.array([-1, 1], dtype=np.int8), size=n)
    z = rng.standard_normal((n, 3)).astype(np.float32)
    return tuple(
        torch.as_tensor(value)
        for value in (q, pt, eta, phi, z)
    )


@dataclasses.dataclass(frozen=True)
class ExportResult:
    """Outcome of one export run."""

    path: Path
    opset: int
    sha256: str
    size_bytes: int
    metadata: Mapping[str, str]
    parity: Mapping[str, float]

    def as_json(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "opset": self.opset,
            "sha256": self.sha256,
            "size_bytes": self.size_bytes,
            "metadata": dict(self.metadata),
            "parity": dict(self.parity),
        }


def add_metadata(path: Path, metadata: Mapping[str, Any]) -> dict[str, str]:
    """Attach string metadata to an ONNX model in place; returns the final mapping."""
    import onnx

    model = onnx.load(str(path))
    flat = {str(k): str(v) for k, v in metadata.items()}
    model.metadata_props.clear()
    for key, value in flat.items():
        entry = model.metadata_props.add()
        entry.key = key
        entry.value = value
    onnx.save(model, str(path))
    return flat


def read_metadata(path: Path | None = None) -> dict[str, str]:
    """Metadata map of an exported model."""
    import onnx

    model = onnx.load(str(Path(path or default_model_path())))
    return {item.key: item.value for item in model.metadata_props}


def parity_check(
    model: StubGauss,
    onnx_path: Path,
    *,
    n: int = 7,
    seed: int = 424242,
    tolerance: float = 1e-6,
) -> dict[str, float]:
    """Compare torch against onnxruntime on one fixed batch.

    pT_reco is compared relative (float32 magnitude), the other float outputs absolute,
    int outputs exactly. Raises AssertionError when the tolerance is exceeded.
    """
    import onnxruntime as ort

    inputs = _tensor_inputs(n=n, seed=seed)
    with torch.no_grad():
        reference = model(*inputs)
    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    feed = {name: tensor.numpy() for name, tensor in zip(INPUT_NAMES, inputs)}
    values = session.run(None, feed)
    produced = {o.name: v for o, v in zip(session.get_outputs(), values)}

    diffs: dict[str, float] = {}
    for name in OUTPUT_NAMES:
        expected = reference[name].numpy()
        actual = produced[name]
        if name == "pt_reco":
            scale = np.maximum(np.abs(expected.astype(np.float64)), 1e-12)
            diffs[name] = float(
                np.max(np.abs(actual.astype(np.float64) - expected) / scale)
            )
        elif expected.dtype.kind in "iu":
            diffs[name] = float(np.max(np.abs(actual.astype(np.int64) - expected.astype(np.int64))))
        else:
            diffs[name] = float(np.max(np.abs(actual.astype(np.float64) - expected)))
    worst = max(diffs.values()) if diffs else 0.0
    diffs["max"] = worst
    if worst > tolerance:
        raise AssertionError(f"torch/onnxruntime parity {worst:.3e} exceeds {tolerance:.0e}")
    return diffs


def export_model(
    *,
    model: Any = None,
    out: Path | str | None = None,
    filename: str | None = None,
    golden: Any = None,
    opset: int = DEFAULT_OPSET,
    commit: str | None = None,
    selfcheck: bool = True,
) -> ExportResult:
    """Export a model and attach provenance metadata.

    model: module with the io_v1 forward signature; defaults to StubGauss(golden).
    out: explicit output path; when omitted the artifact lands in artifacts/ under
    filename (default MODEL_FILENAME).
    """
    schema = load_schema()
    if model is None:
        model = StubGauss(golden)
    model.eval()
    target = Path(out) if out is not None else default_model_path(filename)
    target.parent.mkdir(parents=True, exist_ok=True)

    dummy = _tensor_inputs()
    dynamic_axes = {name: {0: "n"} for name in INPUT_NAMES + OUTPUT_NAMES}
    with torch.no_grad():
        torch.onnx.export(
            model,
            dummy,
            str(target),
            input_names=list(INPUT_NAMES),
            output_names=list(OUTPUT_NAMES),
            opset_version=opset,
            dynamic_axes=dynamic_axes,
            do_constant_folding=True,
            dynamo=False,
        )

    metadata = {
        "schema_version": schema.version,
        "model_id": str(getattr(model, "model_id", "unknown")),
        "package_version": __version__,
        "torch_version": torch.__version__,
        "opset": str(opset),
        "batch_dim": "dynamic (n)",
        "graph_inputs": json.dumps(list(INPUT_NAMES)),
        "graph_outputs": json.dumps(list(OUTPUT_NAMES)),
        "exported_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(
            timespec="seconds"
        ),
        "git_commit": commit or git_commit(),
        "invalid_convention": "r_k <= -1 -> pt_reco = 0, flags bit 3",
        "variant_support": "0 only (enforced by otus_fastsim.api.sample)",
    }
    model_metadata = getattr(model, "metadata", None)
    if callable(model_metadata):
        metadata.update(model_metadata())
    metadata = add_metadata(target, metadata)

    parity = parity_check(model, target) if selfcheck else {}
    return ExportResult(
        path=target,
        opset=opset,
        sha256=paths.sha256_file(target),
        size_bytes=target.stat().st_size,
        metadata=metadata,
        parity=parity,
    )


def main(argv: Sequence[str] | None = None) -> int:
    """Command line: export the placeholder model and print a one-line summary."""
    import argparse

    parser = argparse.ArgumentParser(description="Export stub_gauss to ONNX (io_v1)")
    parser.add_argument("--out", default=None, help="output .onnx path")
    parser.add_argument("--golden", default=None, help="golden_values.json path")
    parser.add_argument("--opset", type=int, default=DEFAULT_OPSET)
    parser.add_argument("--no-selfcheck", action="store_true")
    args = parser.parse_args(argv)

    result = export_model(
        out=args.out,
        golden=args.golden,
        opset=args.opset,
        selfcheck=not args.no_selfcheck,
    )
    print(json.dumps(result.as_json(), indent=2))
    return 0


if __name__ == "__main__":  # pragma: no cover - manual entry point
    raise SystemExit(main())
