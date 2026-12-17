"""Four-momentum reconstruction round trips (release criterion R10).

The delivered reconstruction path is physics.rebuild_at_mass_4vec(): build the
two muon four-vectors from (pT, eta, phi), boost into the pair rest frame,
rescale the rest-frame momentum to the requested mass and boost back.  A
correct implementation is the identity when the target mass equals the
original pair mass, and for a different target it must reach that mass while
preserving the pair rapidity, the pair azimuth and the rest-frame decay
angles.  All checks use an absolute tolerance of 1e-10 (GeV for momenta), i.e.
double-precision noise for O(10 GeV) four-vectors.
"""
from __future__ import annotations

import numpy as np
import pytest

from dimuon_anchor import physics

TOL = 1e-10

# Fixed detector-level pairs: central/forward, symmetric/asymmetric, edges.
CASES = (
    (8.0, 0.6, 1.1, 5.0, -0.4, 2.2),
    (3.5, 0.0, -2.9, 3.5, 0.0, 0.2),
    (40.0, 2.4, 0.3, 12.0, -2.4, -1.7),
    (25.0, 1.2, 2.8, 25.0, -1.2, -0.4),
)

TARGETS = {
    "jpsi": physics.RESONANCES["jpsi"].mass,
    "psi2s": physics.RESONANCES["psi2s"].mass,
    "ups1s": physics.RESONANCES["ups1s"].mass,
}


def _scalar(value) -> float:
    return float(np.asarray(value).reshape(-1)[0])


def _muon_pair(case):
    pt1, eta1, phi1, pt2, eta2, phi2 = case
    return (
        physics.muons_from_kinematics(pt1, eta1, phi1),
        physics.muons_from_kinematics(pt2, eta2, phi2),
    )


def _observables(mu1, mu2):
    return physics.pair_observables_from_muons(mu1, mu2)


def _dphi(a, b) -> float:
    return _scalar(physics.wrap_phi(np.asarray(a) - np.asarray(b)))


@pytest.mark.parametrize("case", CASES)
def test_identity_roundtrip_preserves_each_four_momentum(case):
    """Rebuilding at the original pair mass must return the same muons."""
    mu1, mu2 = _muon_pair(case)
    target = _scalar(_observables(mu1, mu2)["m"])
    r1, r2 = physics.rebuild_at_mass_4vec(*case, target)
    for original, rebuilt, label in ((mu1, r1, "muon 1"), (mu2, r2, "muon 2")):
        for component in ("px", "py", "pz", "e"):
            delta = abs(_scalar(rebuilt[component]) - _scalar(original[component]))
            assert delta < TOL, f"{label} {component} changed by {delta:.3e}"
    before = _observables(mu1, mu2)
    after = _observables(r1, r2)
    for key in ("m", "pt", "y"):
        delta = abs(_scalar(after[key]) - _scalar(before[key]))
        assert delta < TOL, f"pair {key} changed by {delta:.3e}"
    assert abs(_dphi(after["phi"], before["phi"])) < TOL


@pytest.mark.parametrize("target_name", sorted(TARGETS))
@pytest.mark.parametrize("case", CASES)
def test_target_mass_is_reached_at_fixed_pair_kinematics(case, target_name):
    """The rebuilt pair sits exactly on the requested resonance mass."""
    target = TARGETS[target_name]
    mu1, mu2 = _muon_pair(case)
    before = _observables(mu1, mu2)
    r1, r2 = physics.rebuild_at_mass_4vec(*case, target)
    after = _observables(r1, r2)

    assert abs(_scalar(after["m"]) - target) < TOL
    # rapidity and azimuth are boost invariants of the procedure
    assert abs(_scalar(after["y"]) - _scalar(before["y"])) < TOL
    assert abs(_dphi(after["phi"], before["phi"])) < TOL
    # the rest-frame rescaling is linear, so pT scales by target / original mass
    expected_pt = _scalar(before["pt"]) * target / _scalar(before["m"])
    assert abs(_scalar(after["pt"]) - expected_pt) < 1e-9


@pytest.mark.parametrize("case", CASES)
def test_rest_frame_decay_angles_are_preserved(case):
    """The two-muon rest-frame configuration is untouched by the rescale."""
    mu1, mu2 = _muon_pair(case)
    eta0, phi0 = physics.rest_frame_directions(mu1, mu2)
    r1, r2 = physics.rebuild_at_mass_4vec(*case, TARGETS["psi2s"])
    eta1, phi1 = physics.rest_frame_directions(r1, r2)
    assert abs(_scalar(eta1) - _scalar(eta0)) < TOL
    assert abs(_dphi(phi1, phi0)) < TOL
    # the magnitudes are unchanged too: the pair mass moved, the opening did not
    assert abs(_scalar(eta1) - _scalar(eta0)) <= TOL


@pytest.mark.parametrize("case", CASES)
def test_rotation_about_the_beam_axis(case):
    """A global azimuth rotation rotates the rebuilt pair by the same angle."""
    pt1, eta1, phi1, pt2, eta2, phi2 = case
    shift = 0.9
    target = TARGETS["ups1s"]
    mu1, mu2 = _muon_pair(case)
    before = _observables(mu1, mu2)
    r1, r2 = physics.rebuild_at_mass_4vec(
        pt1, eta1, phi1 + shift, pt2, eta2, phi2 + shift, target
    )
    after = _observables(r1, r2)
    assert abs(_scalar(after["m"]) - target) < TOL
    assert abs(_scalar(after["y"]) - _scalar(before["y"])) < TOL
    assert abs(_scalar(after["pt"]) - _scalar(before["pt"]) * target / _scalar(before["m"])) < 1e-9
    expected_phi = _scalar(physics.wrap_phi(np.asarray(before["phi"]) + shift))
    assert abs(_dphi(after["phi"], expected_phi)) < TOL


def test_vectorized_batch_roundtrip():
    """The same guarantees hold for arrays of pairs (the production path)."""
    rng = np.random.default_rng(20261105)
    n = 128
    pt1 = rng.uniform(3.5, 40.0, n)
    eta1 = rng.uniform(-2.4, 2.4, n)
    phi1 = rng.uniform(-np.pi, np.pi, n)
    pt2 = rng.uniform(3.5, 40.0, n)
    eta2 = rng.uniform(-2.4, 2.4, n)
    phi2 = rng.uniform(-np.pi, np.pi, n)

    mu1 = physics.muons_from_kinematics(pt1, eta1, phi1)
    mu2 = physics.muons_from_kinematics(pt2, eta2, phi2)
    before = _observables(mu1, mu2)

    target = np.full(n, TARGETS["jpsi"])
    r1, r2 = physics.rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, target)
    after = _observables(r1, r2)

    assert np.max(np.abs(np.asarray(after["m"]) - target)) < TOL
    assert np.max(np.abs(np.asarray(after["y"]) - np.asarray(before["y"]))) < TOL
    assert np.max(np.abs(physics.wrap_phi(np.asarray(after["phi"]) - np.asarray(before["phi"])))) < TOL
    expected_pt = np.asarray(before["pt"]) * target / np.asarray(before["m"])
    assert np.max(np.abs(np.asarray(after["pt"]) - expected_pt)) < 1e-9

    # identity when the requested mass is the pair mass itself
    i1, i2 = physics.rebuild_at_mass_4vec(pt1, eta1, phi1, pt2, eta2, phi2, before["m"])
    identical = _observables(i1, i2)
    for key in ("m", "pt", "y"):
        assert np.max(np.abs(np.asarray(identical[key]) - np.asarray(before[key]))) < TOL
