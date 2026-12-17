# -*- coding: utf-8 -*-
"""The io_v1 schema: declaration, input validation and phi folding."""
from __future__ import annotations

import numpy as np
import pytest

from otus_fastsim.schema import SchemaError, fold_phi, load_schema


@pytest.fixture(scope="module")
def schema():
    return load_schema()


def test_declaration(schema):
    assert schema.version == "io_v1"
    assert schema.input_names == ("q", "pt", "eta", "phi")
    assert schema.output_names == ("pt_reco", "eta_reco", "phi_reco", "q_reco", "flags")
    assert schema.noise_names == ("z",)
    assert schema.pt_min_gev == 3.5
    assert schema.pt_max_gev == 200.0
    assert schema.abs_eta_max == 2.4
    assert schema.input_field("q").np_dtype == np.dtype("int8")
    assert schema.input_field("pt").np_dtype == np.dtype("float32")
    assert schema.output_field("flags").np_dtype == np.dtype("uint8")
    assert schema.flag_names() == {
        0: "pt_below_min", 1: "pt_above_max", 2: "eta_outside", 3: "invalid",
    }


def test_residual_definition_is_declared(schema):
    residual = schema.residual
    assert list(residual["components"]) == ["r_k", "d_eta", "d_phi"]
    assert residual["definition"]["r_k"] == "pt_gen / pt_reco - 1"
    assert residual["definition"]["d_eta"] == "eta_reco - eta_gen"
    assert residual["inverse"]["pt_reco"] == "pt_gen / (1 + r_k)"
    assert residual["invalid_condition"] == "r_k <= -1"
    assert set(schema.variant["implemented"]) == {0}


def test_legal_inputs_are_normalised(schema):
    inputs = schema.validate_inputs(
        np.array([1, -1], dtype=np.int64),
        [5.0, 40.0],
        [0.3, -1.9],
        [0.0, 2.0 * np.pi + 0.5],
    )
    assert inputs.q.dtype == np.int8
    assert inputs.pt.dtype == np.float32
    assert inputs.eta.dtype == np.float32
    assert inputs.phi.dtype == np.float32
    assert len(inputs) == 2
    assert inputs.phi[1] == pytest.approx(0.5, abs=1e-6)


@pytest.mark.parametrize("charge", [0, 2, -2, 7])
def test_illegal_charge_rejected(schema, charge):
    with pytest.raises(SchemaError, match="charge"):
        schema.validate_inputs([charge], [5.0], [0.0], [0.0])


@pytest.mark.parametrize("pt", [0.0, -1.0, -3.5])
def test_nonpositive_pt_rejected(schema, pt):
    with pytest.raises(SchemaError, match="transverse momentum"):
        schema.validate_inputs([1], [pt], [0.0], [0.0])


@pytest.mark.parametrize("field", ["q", "pt", "eta", "phi"])
def test_nan_rejected(schema, field):
    values = {"q": [1], "pt": [5.0], "eta": [0.0], "phi": [0.0]}
    values[field] = [float("nan")]
    with pytest.raises(SchemaError):
        schema.validate_inputs(values["q"], values["pt"], values["eta"], values["phi"])


def test_inf_rejected(schema):
    with pytest.raises(SchemaError):
        schema.validate_inputs([1], [5.0], [float("inf")], [0.0])


def test_length_mismatch_rejected(schema):
    with pytest.raises(SchemaError, match="length"):
        schema.validate_inputs([1, -1], [5.0], [0.0, 0.0], [0.0, 0.0])


def test_scalar_and_2d_rejected(schema):
    with pytest.raises(SchemaError, match="scalar"):
        schema.validate_inputs(1, 5.0, 0.0, 0.0)
    with pytest.raises(SchemaError, match="1-D"):
        schema.validate_inputs([[1]], [[5.0]], [[0.0]], [[0.0]])


def test_object_array_rejected(schema):
    with pytest.raises(SchemaError):
        schema.validate_inputs([1], [5.0], np.array([0.0], dtype=object), [0.0])


@pytest.mark.parametrize(
    "raw, expected",
    [
        (0.0, 0.0),
        (np.pi, np.pi),
        (-np.pi, np.pi),
        (3.0 * np.pi, np.pi),
        (-3.0 * np.pi, np.pi),
        (2.0 * np.pi + 0.5, 0.5),
        (-2.0 * np.pi - 0.5, -0.5),
        (1e-8, 1e-8),
    ],
)
def test_fold_phi(raw, expected):
    assert float(fold_phi(raw)) == pytest.approx(expected, abs=1e-12)


def test_fold_phi_dtype():
    assert fold_phi([0.5], dtype=np.float32).dtype == np.float32


def test_variant_zero_accepted_others_rejected(schema):
    assert schema.validate_variant(0) == 0
    for bad in (1, 2, -1, 2.7, "x"):
        with pytest.raises(SchemaError):
            schema.validate_variant(bad)


def test_z_validation(schema):
    good = schema.validate_z(np.zeros((3, 3)), 3)
    assert good.dtype == np.float32
    with pytest.raises(SchemaError, match="shape"):
        schema.validate_z(np.zeros((3, 2)), 3)
    with pytest.raises(SchemaError, match="length"):
        schema.validate_z(np.zeros((2, 3)), 3)
    with pytest.raises(SchemaError):
        schema.validate_z(np.full((3, 3), np.nan), 3)


def test_output_validation(schema):
    n = 3
    outputs = {
        "pt_reco": np.full(n, 5.0, dtype=np.float32),
        "eta_reco": np.zeros(n, dtype=np.float32),
        "phi_reco": np.zeros(n, dtype=np.float32),
        "q_reco": np.ones(n, dtype=np.int8),
        "flags": np.array([0, 1, 15], dtype=np.uint8),
    }
    schema.validate_outputs(outputs)
    bad = dict(outputs, flags=np.array([16], dtype=np.uint8))
    bad["flags"] = np.array([16, 0, 0], dtype=np.uint8)
    with pytest.raises(SchemaError, match="bits"):
        schema.validate_outputs(bad)
    bad = dict(outputs, pt_reco=outputs["pt_reco"].astype(np.float64))
    with pytest.raises(SchemaError, match="dtype"):
        schema.validate_outputs(bad)
    missing = dict(outputs)
    del missing["flags"]
    with pytest.raises(SchemaError, match="missing"):
        schema.validate_outputs(missing)
