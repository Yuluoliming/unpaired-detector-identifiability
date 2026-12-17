"""Filesystem anchors: workspace, data root, artifacts, priors, datasets, golden values.

Since M4 (2026-12-08) the former repository and project are split by type inside the workspace otus_program:
the package is src/otus_fastsim, its tests tests/otus_fastsim, its config and schema configs/otus_fastsim, the
former work/ runs studies/otus_fastsim, and the input data (artifacts, priors, datasets, ...) are on D: under
D:/otus_program_data/otus_fastsim.  repo_root() and project_root() are kept for their callers and both return
the workspace.

Resolution order, first hit wins:

* workspace root: env OTUS_PROGRAM_ROOT -> two levels above this package (src/otus_fastsim -> the workspace).
* repository root, project root: env OTUS_FASTSIM_REPO / OTUS_FASTSIM_PROJECT_ROOT -> the workspace root.
* data root: env OTUS_PROGRAM_DATA -> D:/otus_program_data.
* artifacts: env OTUS_FASTSIM_ARTIFACTS -> <data root>/otus_fastsim/artifacts.
* priors: env OTUS_FASTSIM_PRIORS -> <data root>/otus_fastsim/priors.
* datasets root: env OTUS_FASTSIM_DATASETS_ROOT -> key datasets_root in
  configs/otus_fastsim/config/paths.yaml -> <data root>/otus_fastsim/datasets
  when that directory exists -> FileNotFoundError explaining what to set.
"""
from __future__ import annotations

import dataclasses
import hashlib
import os
from pathlib import Path
from typing import Any, Iterable, Sequence

import yaml

__all__ = [
    "PathConfigError",
    "GoldenSource",
    "repo_root",
    "project_root",
    "workspace_root",
    "data_root",
    "artifacts_root",
    "priors_root",
    "config_path",
    "data_config",
    "datasets_root",
    "dataset_dir",
    "golden_values_path",
    "manifest_path",
    "find_golden_values",
    "sha256_file",
    "DEFAULT_GOLDEN_DATASETS",
]

#: Candidate dataset names for golden values, most specific first (v1 wins over v0).
DEFAULT_GOLDEN_DATASETS: tuple[str, ...] = ("sim12353_muons_v1", "sim12353_muons_v0")


class PathConfigError(FileNotFoundError):
    """Raised when a required data location cannot be resolved."""


def workspace_root() -> Path:
    """The workspace otus_program (holds src/, tests/, configs/, studies/)."""
    env = os.environ.get("OTUS_PROGRAM_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return Path(__file__).resolve().parents[2]


def repo_root() -> Path:
    """Former repository root; since M4 the workspace (the repository is split by type inside it)."""
    env = os.environ.get("OTUS_FASTSIM_REPO")
    if env:
        return Path(env).expanduser().resolve()
    return workspace_root()


def project_root() -> Path:
    """Former project root (held work/, verify/, docs/); since M4 the workspace."""
    env = os.environ.get("OTUS_FASTSIM_PROJECT_ROOT")
    if env:
        return Path(env).expanduser().resolve()
    return workspace_root()


def data_root() -> Path:
    """Where the input data live (D:, 2026-12-08 decision)."""
    env = os.environ.get("OTUS_PROGRAM_DATA")
    if env:
        return Path(env).expanduser().resolve()
    return Path(r"D:\otus_program_data")


def artifacts_root() -> Path:
    """The model artifacts (the former repo/artifacts)."""
    env = os.environ.get("OTUS_FASTSIM_ARTIFACTS")
    if env:
        return Path(env).expanduser().resolve()
    return data_root() / "otus_fastsim" / "artifacts"


def priors_root() -> Path:
    """The generator-level prior and FSR samples (the former work/priors)."""
    env = os.environ.get("OTUS_FASTSIM_PRIORS")
    if env:
        return Path(env).expanduser().resolve()
    return data_root() / "otus_fastsim" / "priors"


def config_path() -> Path:
    """Machine-local configuration file (git-ignored, may be absent)."""
    env = os.environ.get("OTUS_FASTSIM_CONFIG")
    if env:
        return Path(env).expanduser().resolve()
    return workspace_root() / "configs" / "otus_fastsim" / "config" / "paths.yaml"


def data_config() -> dict[str, Any]:
    """Parsed config/paths.yaml, or an empty dict when the file does not exist."""
    path = config_path()
    if not path.is_file():
        return {}
    with path.open("r", encoding="utf-8") as handle:
        data = yaml.safe_load(handle) or {}
    if not isinstance(data, dict):
        raise PathConfigError(f"{path}: expected a mapping at the top level")
    return data


def datasets_root() -> Path:
    """Directory that contains the derived dataset directories."""
    env = os.environ.get("OTUS_FASTSIM_DATASETS_ROOT")
    if env:
        root = Path(env).expanduser().resolve()
        if not root.is_dir():
            raise PathConfigError(f"OTUS_FASTSIM_DATASETS_ROOT does not exist: {root}")
        return root
    configured = data_config().get("datasets_root")
    if configured:
        root = Path(str(configured)).expanduser()
        if not root.is_absolute():
            root = workspace_root() / root
        root = root.resolve()
        if not root.is_dir():
            raise PathConfigError(
                f"datasets_root in {config_path()} does not exist: {root}"
            )
        return root
    fallback = data_root() / "otus_fastsim" / "datasets"
    if fallback.is_dir():
        return fallback
    raise PathConfigError(
        "cannot locate the datasets directory; set OTUS_FASTSIM_DATASETS_ROOT or the "
        f"datasets_root key in {config_path()}"
    )


def dataset_dir(name: str) -> Path:
    """Directory of one derived dataset; must exist."""
    path = datasets_root() / name
    if not path.is_dir():
        raise PathConfigError(f"dataset directory not found: {path}")
    return path


def golden_values_path(dataset: str) -> Path:
    """Golden-values JSON of one dataset."""
    return dataset_dir(dataset) / "golden_values.json"


def manifest_path(dataset: str) -> Path:
    """Manifest JSON of one dataset."""
    return dataset_dir(dataset) / "manifest.json"


def sha256_file(path: Path | str, chunk_bytes: int = 1 << 20) -> str:
    """Hex SHA-256 of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_bytes), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclasses.dataclass(frozen=True)
class GoldenSource:
    """Where the placeholder model took its per-cell medians and sigmas from."""

    path: Path
    dataset: str
    sha256: str
    in_repository: bool = False

    def as_metadata(self) -> dict[str, str]:
        return {
            "golden_values_path": str(self.path),
            "golden_values_dataset": self.dataset,
            "golden_values_sha256": self.sha256,
        }


def find_golden_values(
    candidates: Sequence[str] = DEFAULT_GOLDEN_DATASETS,
    *,
    fallback: Iterable[Path] = (),
) -> GoldenSource:
    """First existing golden-values file among the datasets, else the fallbacks.

    The fallbacks are checked-in copies under tests/golden/; they exist so unit tests
    and ONNX export keep working on a machine without the derived dataset.
    """
    try:
        root = datasets_root()
    except PathConfigError:
        root = None
    if root is not None:
        for name in candidates:
            path = root / name / "golden_values.json"
            if path.is_file():
                return GoldenSource(
                    path=path,
                    dataset=name,
                    sha256=sha256_file(path),
                    in_repository=False,
                )
    for candidate in fallback:
        path = Path(candidate)
        if path.is_file():
            return GoldenSource(
                path=path,
                dataset=path.parent.name,
                sha256=sha256_file(path),
                in_repository=True,
            )
    raise PathConfigError(
        "no golden-values file found; looked for "
        f"{list(candidates)} under the datasets root and for {[str(p) for p in fallback]}"
    )
