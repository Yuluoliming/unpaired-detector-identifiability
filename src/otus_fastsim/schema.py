"""io_v1 schema: load the contract, validate inputs, validate outputs.

The document in schema/io_v1.yaml (repo root) is the single source of truth for
dtypes, shapes, validity bounds and flag bits. Nothing in this module re-states those
numbers.

Two validation layers exist:

* this module rejects malformed arrays at the Python interface (wrong shape, wrong
  length, non-finite values, illegal charge, non-positive pT);
* the model raises applicability flags (never exceptions) for values that are
  well-formed but outside the supported kinematic box.
"""
from __future__ import annotations

import dataclasses
import functools
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import yaml

__all__ = [
    "SchemaError",
    "FieldSpec",
    "Schema",
    "Inputs",
    "load_schema",
    "default_schema_path",
    "repo_root",
    "fold_phi",
    "TWO_PI",
]

TWO_PI = 2.0 * np.pi


class SchemaError(ValueError):
    """Raised when an array violates the io_v1 contract."""


def repo_root() -> Path:
    """The workspace root, i.e. the parent of the src tree (M4: the schema is under configs/otus_fastsim)."""
    return Path(__file__).resolve().parents[2]


def default_schema_path() -> Path:
    """Schema path, overridable with the OTUS_FASTSIM_SCHEMA environment variable."""
    env = os.environ.get("OTUS_FASTSIM_SCHEMA")
    if env:
        return Path(env)
    return repo_root() / "configs" / "otus_fastsim" / "schema" / "io_v1.yaml"


@dataclasses.dataclass(frozen=True, eq=False)
class FieldSpec:
    """One declared array (input, noise or output)."""

    name: str
    dtype: str
    shape: tuple[Any, ...] = ()
    unit: str | None = None
    description: str = ""
    allowed_values: tuple[int, ...] = ()
    constraint: str | None = None
    domain: str | None = None
    raw: Mapping[str, Any] = dataclasses.field(default_factory=dict)

    @property
    def np_dtype(self) -> np.dtype:
        return np.dtype(self.dtype)


@dataclasses.dataclass(frozen=True)
class Inputs:
    """Validated input arrays, one row per generated muon."""

    q: np.ndarray
    pt: np.ndarray
    eta: np.ndarray
    phi: np.ndarray

    def __len__(self) -> int:
        return int(self.q.shape[0])


def fold_phi(phi: Any, dtype: Any = np.float64) -> np.ndarray:
    """Fold azimuth into (-pi, pi]."""
    arr = np.asarray(phi, dtype=np.float64)
    wrapped = np.mod(arr + np.pi, TWO_PI) - np.pi
    # np.mod maps the closed end to -pi; the declared domain is (-pi, pi].
    wrapped = np.where(wrapped <= -np.pi, np.pi, wrapped)
    return wrapped.astype(dtype, copy=False)


def _field(spec: Mapping[str, Any]) -> FieldSpec:
    known = {
        "name", "dtype", "shape", "unit", "description",
        "allowed_values", "constraint", "domain",
    }
    return FieldSpec(
        name=str(spec["name"]),
        dtype=str(spec["dtype"]),
        shape=tuple(spec.get("shape", ())),
        unit=spec.get("unit"),
        description=str(spec.get("description", "")),
        allowed_values=tuple(spec.get("allowed_values", ())),
        constraint=spec.get("constraint"),
        domain=spec.get("domain"),
        raw={k: v for k, v in spec.items() if k not in known},
    )


@dataclasses.dataclass(frozen=True)
class Schema:
    """Parsed io_v1 document plus the validation helpers that go with it."""

    version: str
    path: Path
    raw: Mapping[str, Any]
    inputs: tuple[FieldSpec, ...]
    noise: tuple[FieldSpec, ...]
    outputs: tuple[FieldSpec, ...]

    # -- declared names -------------------------------------------------
    @property
    def input_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.inputs)

    @property
    def output_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.outputs)

    @property
    def noise_names(self) -> tuple[str, ...]:
        return tuple(f.name for f in self.noise)

    def input_field(self, name: str) -> FieldSpec:
        for f in self.inputs:
            if f.name == name:
                return f
        raise KeyError(f"{name!r} is not a declared input of {self.version}")

    def output_field(self, name: str) -> FieldSpec:
        for f in self.outputs:
            if f.name == name:
                return f
        raise KeyError(f"{name!r} is not a declared output of {self.version}")

    def noise_field(self, name: str = "z") -> FieldSpec:
        for f in self.noise:
            if f.name == name:
                return f
        raise KeyError(f"{name!r} is not a declared noise input of {self.version}")

    # -- residual / validity blocks ------------------------------------
    @property
    def residual(self) -> Mapping[str, Any]:
        return self.raw["residual"]

    @property
    def validity(self) -> Mapping[str, Any]:
        return self.raw["validity"]

    @property
    def variant(self) -> Mapping[str, Any]:
        return self.raw["variant"]

    @property
    def pt_min_gev(self) -> float:
        return float(self.validity["pt_min_gev"])

    @property
    def pt_max_gev(self) -> float:
        return float(self.validity["pt_max_gev"])

    @property
    def abs_eta_max(self) -> float:
        return float(self.validity["abs_eta_max"])

    @property
    def flag_bits(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(self.raw["flags"]["bits"])

    def flag_names(self) -> dict[int, str]:
        return {int(b["bit"]): str(b["name"]) for b in self.flag_bits}

    # -- validation -----------------------------------------------------
    def validate_inputs(
        self,
        q: Any,
        pt: Any,
        eta: Any,
        phi: Any,
    ) -> Inputs:
        """Validate and normalise the four per-muon input arrays.

        Raises
        ------
        SchemaError
            On wrong rank, non-finite values, illegal charge or pT <= 0.
        """
        qa = self._as_array("q", q)
        pt_a = self._as_array("pt", pt)
        eta_a = self._as_array("eta", eta)
        phi_a = self._as_array("phi", phi)

        n = qa.shape[0]
        for name, arr in (("pt", pt_a), ("eta", eta_a), ("phi", phi_a)):
            if arr.shape[0] != n:
                raise SchemaError(
                    f"{name}: length {arr.shape[0]} does not match q length {n}"
                )

        allowed = np.asarray(
            self.input_field("q").allowed_values or (-1, 1), dtype=np.float64
        )
        if not np.all(np.isin(qa, allowed)):
            bad = np.unique(qa[~np.isin(qa, allowed)])
            raise SchemaError(
                f"q: charge must be one of {allowed.tolist()}, got {bad.tolist()}"
            )
        if np.any(pt_a <= 0.0):
            raise SchemaError("pt: transverse momentum must be > 0")
        # phi is folded, not rejected: any finite angle is legal input.
        return Inputs(
            q=qa.astype(np.int8),
            pt=pt_a.astype(np.float32),
            eta=eta_a.astype(np.float32),
            phi=fold_phi(phi_a, dtype=np.float32),
        )

    def validate_z(self, z: Any, n_rows: int) -> np.ndarray:
        """Validate the noise array; returns float32 shaped [n_rows, 3]."""
        spec = self.noise_field("z")
        arr = np.asarray(z)
        if arr.dtype.kind == "O":
            raise SchemaError("z: object arrays are not accepted")
        if arr.dtype.kind not in "fiu":
            raise SchemaError(f"z: unsupported dtype {arr.dtype}")
        arr = arr.astype(np.float64)
        width = int(spec.shape[-1])
        if arr.ndim != 2 or arr.shape[-1] != width:
            raise SchemaError(f"z: expected shape [N, {width}], got {tuple(arr.shape)}")
        if arr.shape[0] != n_rows:
            raise SchemaError(
                f"z: length {arr.shape[0]} does not match the input length {n_rows}"
            )
        if not np.all(np.isfinite(arr)):
            raise SchemaError("z: non-finite value")
        return arr.astype(np.float32)

    def validate_variant(self, variant: Any) -> int:
        """Accept only the variants implemented in this version."""
        try:
            value = int(variant)
        except (TypeError, ValueError) as exc:
            raise SchemaError(f"variant must be an integer, got {variant!r}") from exc
        implemented = tuple(int(v) for v in self.variant.get("implemented", (0,)))
        if value not in implemented:
            raise SchemaError(
                f"variant {value} is reserved but not implemented in {self.version}; "
                f"implemented: {list(implemented)}"
            )
        return value

    def validate_outputs(
        self, outputs: Mapping[str, Any], n_rows: int | None = None
    ) -> None:
        """Validate a mapping of named output arrays against the declaration."""
        missing = [n for n in self.output_names if n not in outputs]
        if missing:
            raise SchemaError(f"missing outputs: {missing}")
        n = n_rows
        for spec in self.outputs:
            arr = np.asarray(outputs[spec.name])
            if arr.ndim != 1:
                raise SchemaError(
                    f"{spec.name}: expected a 1-D array, got shape {arr.shape}"
                )
            if n is None:
                n = arr.shape[0]
            elif arr.shape[0] != n:
                raise SchemaError(
                    f"{spec.name}: length {arr.shape[0]} does not match {n}"
                )
            expected = spec.np_dtype
            if arr.dtype != expected:
                raise SchemaError(
                    f"{spec.name}: dtype {arr.dtype} does not match declared {expected}"
                )
            if expected.kind == "f" and not np.all(np.isfinite(arr)):
                raise SchemaError(f"{spec.name}: non-finite value in output")
        flags = np.asarray(outputs["flags"])
        declared = len(self.flag_bits)
        if flags.size:
            unknown = int(flags.max()) >> declared
            if unknown:
                raise SchemaError(
                    f"flags: value {int(flags.max())} sets bits outside the declared "
                    f"{declared}"
                )

    # -- internals ------------------------------------------------------
    @staticmethod
    def _as_array(name: str, values: Any) -> np.ndarray:
        arr = np.asarray(values)
        if arr.ndim == 0:
            raise SchemaError(f"{name}: expected a 1-D array per muon, got a scalar")
        if arr.ndim != 1:
            raise SchemaError(f"{name}: expected a 1-D array, got shape {arr.shape}")
        if arr.dtype.kind == "O":
            raise SchemaError(f"{name}: object arrays are not accepted")
        if arr.dtype.kind not in "fiu":
            raise SchemaError(f"{name}: unsupported dtype {arr.dtype}")
        if arr.dtype.kind == "f" and not np.all(np.isfinite(arr)):
            raise SchemaError(f"{name}: non-finite value")
        return arr.astype(np.float64)


@functools.lru_cache(maxsize=8)
def _load_cached(path: str) -> Schema:
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"io schema not found: {p}")
    raw = yaml.safe_load(p.read_text(encoding="utf-8"))
    return Schema(
        version=str(raw["schema_version"]),
        path=p,
        raw=raw,
        inputs=tuple(_field(s) for s in raw["inputs"]),
        noise=tuple(_field(s) for s in raw["noise"]),
        outputs=tuple(_field(s) for s in raw["outputs"]),
    )


def load_schema(path: Path | str | None = None) -> Schema:
    """Load and cache the io_v1 document."""
    return _load_cached(str(Path(path) if path is not None else default_schema_path()))
