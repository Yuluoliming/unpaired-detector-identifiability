"""Public per-muon interface to the delivered detector response.

This module is the stable, analysis-facing entry point to the anchor-calibrated
detector response R(reco | truth) that ships with the repository.  It loads the
delivered checkpoint and samples reconstructed kinematics for individual muons.

The model is a conditional Gaussian scale mixture over three residuals,

    a = (pT_reco - pT_true) / pT_true
    b = eta_reco - eta_true
    c = wrap(phi_reco - phi_true)

conditioned on x = (log pT_true, eta_true, charge).  Component k has mean
mu_k(x) and covariance L_k(x) L_k(x)^T, with
L_k = diag(sigma_core(x) * r_k) C for a unit-diagonal triangular C and a
per-checkpoint scale ladder r.  The delivered checkpoint has two components and
r = (1.0, 1.5); the geometry and the ladder are read from the checkpoint, not
hard-coded here.

UNITS
-----
Transverse momenta (true and reconstructed) are in GeV.  Azimuthal angles
(true and reconstructed) are in rad, and the reconstructed azimuth is wrapped
to [-pi, pi).  Pseudorapidity, the residual b, the charge, and the scale ladder
are dimensionless; a is a fractional pT residual (dimensionless) and c is a
phi residual in rad.

DOMAIN
------
The response is calibrated, and the paper's closure validated, only for
3.5 <= pT <= 40 GeV and |eta| <= 2.4.  Response.sample emits a DomainWarning
and returns a boolean in_domain mask for entries outside that box; strict=True
raises DomainError instead.  Out-of-domain reco values are still returned, but
only as an explicit extrapolation that the mask marks as unusable.

DETERMINISM
-----------
Sampling uses only the numpy.random.Generator supplied by the caller (or one
built from an integer seed); global random state is never touched.  Identical
inputs and identical generator state produce identical arrays.
"""
from __future__ import annotations

import warnings
from pathlib import Path

import numpy as np
import torch

from .fastsim import DELIVERED, FastSimulator
from .paths import MODELS

__all__ = [
    "BOUNDARY_TOLERANCE",
    "DOMAIN_ABS_ETA",
    "DOMAIN_PT_GEV",
    "DomainError",
    "DomainWarning",
    "Response",
    "load_response",
]

# Inclusive per-muon applicability box.  These are the limits the paper states
# for the calibrated response; the simulator's own per-muon guard is wider
# because it is a sanity check, not the documented applicability of the model.
DOMAIN_PT_GEV = (3.5, 40.0)
DOMAIN_ABS_ETA = 2.4
BOUNDARY_TOLERANCE = 1e-6


class DomainWarning(UserWarning):
    """Kinematics outside the calibrated response domain.

    Emitted by Response.sample when at least one muon has pT outside
    [3.5, 40] GeV or |eta| > 2.4.  The returned in_domain mask is False at
    those entries, so they can be filtered before use.
    """


class DomainError(ValueError):
    """Out-of-domain kinematics were rejected because strict=True.

    Subclasses ValueError so generic validation handlers keep working.
    """


class Response:
    """A loaded detector response.

    Construct one with load_response.  All kinematic inputs and outputs are in
    GeV and rad.  The object holds the checkpoint metadata and the default
    domain behavior; the sampling itself is stateless.

    Attributes
    ----------
    ckpt : pathlib.Path
        Checkpoint file the response was loaded from.
    ckpt_sha256 : str
        SHA-256 of that file, computed at load time.
    device : str
        Torch device the network runs on.
    n_components : int
        Number of mixture components in the checkpoint.
    scale_ladder : tuple of float
        Scale multipliers r_k of the mixture components (dimensionless).
    has_common_mode : bool
        Whether the checkpoint carries a pair-level common-mode head.  The
        per-muon sample is the marginal response and never applies it; the
        delivered checkpoint has no common mode.
    strict : bool
        Default domain behavior used by sample when its strict argument is not
        given.
    """

    def __init__(self, simulator: FastSimulator, strict: bool = False):
        self._sim = simulator
        self.ckpt = Path(simulator.ckpt)
        self.ckpt_sha256 = str(simulator.ckpt_sha256)
        self.device = str(simulator.device)
        self.strict = bool(strict)
        self.n_components = int(simulator.arch["n_components"])
        self.scale_ladder = tuple(
            float(value) for value in simulator.model.scale_ladder.tolist())
        self.has_common_mode = bool(int(simulator.arch.get("common_dim", 0)))

    def sample(self, pt, eta, phi, charge, rng=None, *, strict=None):
        """Draw reconstructed kinematics for individual muons.

        Parameters
        ----------
        pt : array_like
            True transverse momentum, in GeV.
        eta : array_like
            True pseudorapidity (dimensionless).
        phi : array_like
            True azimuthal angle, in rad.
        charge : array_like
            Muon charge; every entry must be +1 or -1.
        rng : numpy.random.Generator or int, optional
            Source of randomness.  Pass a seeded generator (or an integer seed)
            for reproducible output; None builds a fresh unseeded generator.
            Global random state is never used.
        strict : bool, optional
            Override the instance default.  True raises DomainError if any
            muon has pT outside [3.5, 40] GeV or |eta| > 2.4; False emits
            DomainWarning.

        Returns
        -------
        dict of numpy.ndarray
            One-dimensional float arrays of length N (the inputs are broadcast
            against each other and then flattened), except in_domain:

            reco_pt    reconstructed pT, in GeV;
            reco_eta   reconstructed pseudorapidity (dimensionless);
            reco_phi   reconstructed azimuth in rad, wrapped to [-pi, pi);
            in_domain  boolean array, True where the true kinematics are
                       inside the calibrated domain.

        Notes
        -----
        The values are the per-muon response R(reco | truth); pair observables
        and any pair-level common mode are not part of this call.  Entries with
        in_domain == False still carry the model's extrapolation and must be
        removed before the sample is used as a simulation of the detector.
        """
        pt, eta, phi, charge = _broadcast_1d(
            ("pt", "eta", "phi", "charge"), (pt, eta, phi, charge))
        _validate_charge(charge)
        in_domain = _domain_mask(pt, eta)
        strict = self.strict if strict is None else bool(strict)
        _domain_guard(pt, eta, in_domain, strict)

        if pt.size == 0:
            empty = np.empty(0, dtype=np.float64)
            return {"reco_pt": empty.copy(), "reco_eta": empty.copy(),
                    "reco_phi": empty.copy(), "in_domain": in_domain}

        weights, means, cholesky = self._forward(pt, eta, charge)
        rng = _as_rng(rng)
        n = pt.size
        rows = np.arange(n)
        component = _sample_component(rng, weights)
        eps = rng.standard_normal((n, 3))
        residuals = (means[rows, component]
                     + np.einsum("nij,nj->ni", cholesky[rows, component], eps))
        return {
            "reco_pt": pt * (1.0 + residuals[:, 0]),
            "reco_eta": eta + residuals[:, 1],
            "reco_phi": _wrap_phi(phi + residuals[:, 2]),
            "in_domain": in_domain,
        }

    def params(self, pt, eta, charge):
        """Mixture parameters of the response at the given kinematics.

        The parameters describe the conditional density in the residual
        coordinates (a, b, c) defined in the module docstring; they are not
        reconstructed quantities.

        Parameters
        ----------
        pt : array_like
            True transverse momentum, in GeV.
        eta : array_like
            True pseudorapidity (dimensionless).
        charge : array_like
            Muon charge; every entry must be +1 or -1.

        Returns
        -------
        dict of numpy.ndarray
            One entry per row of the (broadcast and flattened) inputs, with
            N the number of muons and K the number of mixture components:

            core_sigma  (N, 3) core width in the (a, b, c) coordinates.
                        Column 0 is dimensionless (fractional pT), column 1 is
                        a pseudorapidity difference (dimensionless), column 2
                        is a phi residual in rad.
            scales      (K,) scale multipliers r_k of the components
                        (dimensionless); the delivered checkpoint has
                        r = (1.0, 1.5).
            weights     (N, K) mixture weights, rows sum to 1.
            means       (N, K, 3) component means in the (a, b, c)
                        coordinates, with the same units per column as
                        core_sigma.
            cholesky    (N, K, 3, 3) lower-triangular factors; component k
                        has covariance L_k @ L_k.T and
                        L_k = diag(core_sigma * r_k) @ C with a unit-diagonal
                        triangular C.

        Notes
        -----
        No domain check is performed here: outside pT [3.5, 40] GeV or
        |eta| > 2.4 the returned parameters are extrapolations.  Use sample
        to obtain the in_domain mask.
        """
        pt, eta, charge = _broadcast_1d(
            ("pt", "eta", "charge"), (pt, eta, charge))
        _validate_charge(charge)

        if pt.size == 0:
            k = self.n_components
            return {
                "core_sigma": np.empty((0, 3), dtype=np.float64),
                "scales": np.asarray(self.scale_ladder, dtype=np.float64),
                "weights": np.empty((0, k), dtype=np.float64),
                "means": np.empty((0, k, 3), dtype=np.float64),
                "cholesky": np.empty((0, k, 3, 3), dtype=np.float64),
            }

        weights, means, cholesky = self._forward(pt, eta, charge)
        log_pt_t, eta_t, charge_t = self._condition(pt, eta, charge)
        with torch.no_grad():
            core = self._sim.model.core_sigma(log_pt_t, eta_t, charge_t)
        return {
            "core_sigma": core.cpu().numpy().astype(np.float64),
            "scales": np.asarray(self.scale_ladder, dtype=np.float64),
            "weights": weights,
            "means": means,
            "cholesky": cholesky,
        }

    # ------------------------------------------------------------------ #
    def _condition(self, pt, eta, charge):
        """Torch inputs: log pT (clamped as in the simulator), eta, charge."""
        log_pt = np.log(np.maximum(pt, 1e-3))
        return (torch.as_tensor(log_pt, dtype=torch.float32, device=self.device),
                torch.as_tensor(eta, dtype=torch.float32, device=self.device),
                torch.as_tensor(charge, dtype=torch.float32, device=self.device))

    def _forward(self, pt, eta, charge):
        """Mixture weights, means, and Cholesky factors as float64 arrays."""
        log_pt_t, eta_t, charge_t = self._condition(pt, eta, charge)
        with torch.no_grad():
            log_weights, means, cholesky = self._sim.model.params(
                log_pt_t, eta_t, charge_t)
            weights = torch.exp(log_weights)
        return (weights.cpu().numpy().astype(np.float64),
                means.cpu().numpy().astype(np.float64),
                cholesky.cpu().numpy().astype(np.float64))


def load_response(path=None, device="cpu", strict=False):
    """Load the delivered detector response.

    Parameters
    ----------
    path : str or pathlib.Path, optional
        Checkpoint file to load.  The default is
        dimuon_anchor.paths.MODELS / "response_v26.pt", which resolves to the
        repository's models directory in a checkout.  No sidecar file, in
        particular no models/meta.json, is required to load the network: its
        geometry is inferred from the checkpoint state dict.
    device : str, optional
        Torch device for the network, "cpu" by default.
    strict : bool, optional
        Default domain behavior of the returned Response (see
        Response.sample): False warns and masks, True raises DomainError.

    Returns
    -------
    Response
        A sampler whose kinematic inputs and outputs are in GeV and rad.

    Raises
    ------
    FileNotFoundError
        If no regular file exists at the resolved path.
    """
    ckpt = MODELS / DELIVERED if path is None else Path(path).expanduser()
    if not ckpt.is_file():
        raise FileNotFoundError(
            f"response checkpoint not found at {ckpt}; the delivered file ships "
            f"as models/{DELIVERED}. Pass path=... to load a checkpoint from "
            f"elsewhere.")
    # The simulator's own guard is deliberately not used: it is a wide sanity
    # bound (pT up to 500 GeV) while this API implements the documented
    # applicability limit of the paper.
    simulator = FastSimulator(ckpt=ckpt, device=device, strict=False)
    return Response(simulator, strict=strict)


# ---------------------------------------------------------------------- #
# helpers
# ---------------------------------------------------------------------- #
def _broadcast_1d(names, arrays):
    """Broadcast arrays, flatten them, and reject non-finite values."""
    values = [np.asarray(value, dtype=np.float64) for value in arrays]
    try:
        values = np.broadcast_arrays(*values)
    except ValueError as exc:
        raise ValueError(
            "kinematic inputs " + ", ".join(names)
            + " cannot be broadcast to a common shape: " + str(exc)) from None
    flat = [value.reshape(-1) for value in values]
    for name, value in zip(names, flat):
        bad = ~np.isfinite(value)
        if bad.any():
            raise ValueError(
                f"{name} contains {int(bad.sum())} non-finite value(s); the "
                f"response is defined only for finite kinematic inputs")
    return flat


def _validate_charge(charge):
    bad = ~np.isclose(np.abs(charge), 1.0, rtol=0.0, atol=1e-6)
    if bad.any():
        raise ValueError(
            "charge must be +1 or -1 for every muon; the response was trained "
            f"and validated only on those values ({int(bad.sum())} entries "
            "differ)")


def _domain_mask(pt, eta):
    """True where the kinematics are inside the calibrated response domain."""
    lo, hi = DOMAIN_PT_GEV
    eps = BOUNDARY_TOLERANCE
    return ((pt >= lo - eps) & (pt <= hi + eps)
            & (np.abs(eta) <= DOMAIN_ABS_ETA + eps))


def _domain_guard(pt, eta, in_domain, strict):
    """Warn about, or (strict) refuse, out-of-domain kinematics."""
    n_bad = int(np.count_nonzero(~in_domain))
    if n_bad == 0:
        return
    lo, hi = DOMAIN_PT_GEV
    eps = BOUNDARY_TOLERANCE
    n_pt = int(np.count_nonzero((pt < lo - eps) | (pt > hi + eps)))
    n_eta = int(np.count_nonzero(np.abs(eta) > DOMAIN_ABS_ETA + eps))
    message = (
        f"{n_bad} of {pt.size} muons ({100.0 * n_bad / pt.size:.2f}%) are "
        f"outside the calibrated response domain "
        f"(pT [{lo:g}, {hi:g}] GeV, |eta| <= {DOMAIN_ABS_ETA:g}): "
        f"{n_pt} with pT outside and {n_eta} with |eta| beyond the bound. "
        "The response is not validated there; in_domain is False at those "
        "entries and any returned reco values are extrapolations."
    )
    if strict:
        raise DomainError(
            message + " strict=True was requested, so nothing was sampled.")
    warnings.warn(message, DomainWarning, stacklevel=3)


def _as_rng(rng):
    if rng is None:
        return np.random.default_rng()
    if isinstance(rng, np.random.Generator):
        return rng
    if isinstance(rng, (int, np.integer)):
        return np.random.default_rng(int(rng))
    raise TypeError(
        "rng must be a numpy.random.Generator, an integer seed, or None; got "
        f"{type(rng).__name__}")


def _sample_component(rng, weights):
    """Draw one mixture component per row by inverse-CDF sampling."""
    cumulative = np.cumsum(weights, axis=1)
    cumulative = cumulative / cumulative[:, -1:]
    draws = rng.random(weights.shape[0])
    component = np.count_nonzero(cumulative <= draws[:, None], axis=1)
    return np.minimum(component, weights.shape[1] - 1)


def _wrap_phi(phi):
    """Wrap an angle in rad to [-pi, pi)."""
    return (phi + np.pi) % (2.0 * np.pi) - np.pi
