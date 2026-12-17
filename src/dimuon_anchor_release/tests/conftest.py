"""Shared fixtures and repository paths for the dimuon-anchor tests.

The suite is written for the generated release tree, whose layout is:

    <repo>/src/dimuon_anchor/   package sources
    <repo>/models/              response_v26.pt, response_v26.onnx, meta.json
    <repo>/data/fixture/        committed miniature deposit
    <repo>/scripts/             reproduction stages
    <repo>/tests/               this directory

Tests resolve the repository root from this file, so they can run from any
working directory.  Set DIMUON_ANCHOR_REPO to point the suite at a different
tree, e.g. a source checkout before the release build runs.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

import pytest

_REPO_ENV = os.environ.get("DIMUON_ANCHOR_REPO")
REPO_ROOT = Path(_REPO_ENV).resolve() if _REPO_ENV else Path(__file__).resolve().parents[1]
MODELS = REPO_ROOT / "models"
CKPT = MODELS / "response_v26.pt"
ONNX = MODELS / "response_v26.onnx"
META = MODELS / "meta.json"
SCRIPTS = REPO_ROOT / "scripts"
FIXTURE_DIR = REPO_ROOT / "data" / "fixture"
DATA_DIR = Path(__file__).resolve().parent / "data"

# Test the tree under test, not a possibly stale installed copy.  CI also runs
# pip install -e ".[dev,onnx]", so both routes exercise the same sources.
_SRC = REPO_ROOT / "src"
if (_SRC / "dimuon_anchor").is_dir():
    sys.path.insert(0, str(_SRC))


def require(path: Path | str, what: str) -> Path:
    """Skip the calling test when a required release input is absent."""
    path = Path(path)
    if not path.exists():
        pytest.skip(f"{what} not found: {path}")
    return path


def sha256_file(path: Path | str) -> str:
    """Full SHA-256 hex digest of a file, read in chunks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def repo_env(extra: dict[str, str] | None = None) -> dict[str, str]:
    """Environment for stage subprocesses, with the repository source first."""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_SRC) + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    env.setdefault("DIMUON_ANCHOR_DATA", str(REPO_ROOT / "data" / "zenodo"))
    env.setdefault("DIMUON_ANCHOR_OUT", str(REPO_ROOT / "output"))
    if extra:
        env.update(extra)
    return env


@pytest.fixture(scope="session")
def response():
    """The delivered response model, loaded through the public API."""
    require(CKPT, "delivered response checkpoint")
    from dimuon_anchor.api import load_response

    return load_response(path=CKPT)
