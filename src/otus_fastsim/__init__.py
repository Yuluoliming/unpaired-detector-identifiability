"""otus-fastsim: ONNX-exportable fast simulation of single-muon response.

The package is deliberately thin at import time: torch and onnxruntime are only
imported by the modules that need them (models.stub_gauss, export, api).
"""
from __future__ import annotations

from . import paths, residual, schema, validity
from .schema import Inputs, SchemaError, load_schema

__all__ = [
    "__version__",
    "paths",
    "residual",
    "schema",
    "validity",
    "Inputs",
    "SchemaError",
    "load_schema",
]

__version__ = "0.0.1"
