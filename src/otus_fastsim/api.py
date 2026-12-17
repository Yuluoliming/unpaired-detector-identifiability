"""Public sampling interface: draw noise, run the ONNX graph, return a struct array.

sample(q, pt, eta, phi, n_samples=1, seed=None, variant=0) is the io_v1 entry point.
Input validation rejects malformed rows with otus_fastsim.schema.SchemaError; rows that
are well formed but outside the supported kinematic box still return a result, with the
flags byte set and a warnings.warn notice. Rows whose residual would imply r_k <= -1
are returned with pt_reco = 0 and flags bit 3.
"""
from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from . import validity
from .export import default_model_path
from .schema import Inputs, load_schema

__all__ = [
    "OUTPUT_FIELDS",
    "RESULT_DTYPE",
    "load_session",
    "sample",
    "default_model_path",
]

#: Structured-array fields, in graph output order, with their numpy dtypes.
OUTPUT_FIELDS: tuple[tuple[str, str], ...] = (
    ("pt_reco", "<f4"),
    ("eta_reco", "<f4"),
    ("phi_reco", "<f4"),
    ("q_reco", "<i1"),
    ("flags", "<u1"),
)
RESULT_DTYPE = np.dtype(list(OUTPUT_FIELDS))

_SESSIONS: dict[str, Any] = {}


def load_session(model_path: Path | str | None = None) -> Any:
    """Cached onnxruntime session for one model file (CPU execution provider)."""
    import onnxruntime as ort

    path = Path(model_path) if model_path is not None else default_model_path()
    if not path.is_file():
        raise FileNotFoundError(
            f"ONNX model not found: {path}. Export it first: "
            "python -m otus_fastsim.export"
        )
    key = str(path.resolve())
    if key not in _SESSIONS:
        _SESSIONS[key] = ort.InferenceSession(key, providers=["CPUExecutionProvider"])
    return _SESSIONS[key]


def _validate_n_samples(n_samples: Any) -> int:
    try:
        value = int(n_samples)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"n_samples must be a positive integer, got {n_samples!r}") from exc
    if value < 1:
        raise ValueError(f"n_samples must be >= 1, got {value}")
    return value


def _warn_outside(flags: np.ndarray) -> None:
    """One warning listing how many rows carry each applicability bit."""
    if flags.size == 0:
        return
    counts = {name: int(np.count_nonzero(flags & (1 << bit))) for bit, name in validity.EXPECTED_NAMES.items()}
    if not any(counts.values()):
        return
    total = int(flags.size)
    detail = ", ".join(f"{name}={count}" for name, count in counts.items() if count)
    warnings.warn(
        f"input outside the io_v1 validity box ({total} rows, flags: {detail}); "
        "results are still returned, read the flags field before using them",
        RuntimeWarning,
        stacklevel=3,
    )


def sample(
    q: Sequence[int] | np.ndarray,
    pt: Sequence[float] | np.ndarray,
    eta: Sequence[float] | np.ndarray,
    phi: Sequence[float] | np.ndarray,
    n_samples: int = 1,
    seed: int | None = None,
    variant: int = 0,
    *,
    model_path: Path | str | None = None,
    session: Any | None = None,
) -> np.ndarray:
    """Sample reco kinematics for generated muons.

    Parameters
    ----------
    q, pt, eta, phi :
        One entry per generated muon; see schema/io_v1.yaml for units and bounds.
    n_samples :
        Independent noise draws per muon. The result has shape (n_muons, n_samples).
    seed :
        Seed for the internal standard-normal draw; fixed seed plus fixed inputs gives
        identical output. None draws fresh entropy from the OS.
    variant :
        Model variant selector; only 0 is implemented in io_v1.

    Returns
    -------
    numpy.ndarray
        Structured array of shape (n_muons, n_samples) with the fields pt_reco,
        eta_reco, phi_reco (float32), q_reco (int8) and flags (uint8).
    """
    schema = load_schema()
    schema.validate_variant(variant)
    inputs: Inputs = schema.validate_inputs(q, pt, eta, phi)
    k = _validate_n_samples(n_samples)
    n = len(inputs)

    result = np.zeros((n, k), dtype=RESULT_DTYPE)
    if n == 0 or k == 0:
        return result

    rng = np.random.default_rng(seed)
    z = rng.standard_normal((n * k, 3)).astype(np.float32)
    if session is None:
        session = load_session(model_path)
    feed = {
        "q": np.repeat(inputs.q, k),
        "pt": np.repeat(inputs.pt, k),
        "eta": np.repeat(inputs.eta, k),
        "phi": np.repeat(inputs.phi, k),
        "z": z,
    }
    produced = {
        output.name: value
        for output, value in zip(session.get_outputs(), session.run(None, feed))
    }
    for name, _ in OUTPUT_FIELDS:
        if name not in produced:
            raise RuntimeError(f"ONNX model does not expose the io_v1 output {name!r}")
        result[name] = np.asarray(produced[name]).reshape(n, k)

    _warn_outside(result["flags"])
    return result
