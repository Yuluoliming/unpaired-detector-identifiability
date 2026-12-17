"""Fast forward simulator built on the anchor-calibrated neural response.

WHAT THIS IS
------------
Given truth-level muon kinematics it returns reconstructed-level kinematics by
sampling the learned conditional density R(reco | truth). The density was
calibrated on the measured resonance anchors only (see docs/ml/00_program.md),
so this simulator contains **no Monte Carlo and no pairing information**.

WHAT THIS IS NOT
----------------
* It is not a Geant4/Delphes replacement. It reproduces the *momentum response*
  (bias, resolution, tails, correlations) as constrained by resonance anchors.
  It does not model acceptance, isolation, trigger, or energy flow in the
  calorimeter.
* It is a per-muon marginal response. Event-level common-mode field/alignment
  fluctuations are NOT modelled -- a known gap, quantified at ~0.4% of the
  mass-combination variance by the response workstream.

VALIDATION STRATEGY (no truth needed)
-------------------------------------
Two tests that use only real data plus R:

  Test A -- mass-constrained closure.
     Take real reconstructed pairs in a resonance window and rescale both muon
     momenta so their invariant mass equals the PDG value exactly. That is a
     legitimate *truth proxy* because for these events the true mass IS the PDG
     mass; the scaling only removes the detector's own mass shift. Push the
     proxy through R. If R is right, the resulting mass spectrum must reproduce
     the observed one (same width, same tails).

  Test B -- double-application (sqrt-2) test.
     Push the *reconstructed* muons through R again. Independent errors add in
     quadrature, so the observed peak must broaden by about sqrt(2). The ratio
     and, more informatively, the change in *shape* test the tail model.

Both are documented approximations, not proofs: the truth proxy inherits the
observed kinematics, and Test B assumes the two smearing passes are independent.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]

from ml.neural_response import NeuralResponse, dimuon_mass, reco_fourvec  # noqa: E402

M_MU = 0.1056583755


# ---------------------------------------------------------------- deliverable
DELIVERED = "neural_response_v26_meanlim.pt"

# The measured kinematic domain. Outside these bounds the response is an
# extrapolation; inside them it is what the closure validated.
VALIDITY = {
    # per-muon: a loose sanity bound only. The calibration is binned on the MEAN of
    # the two muons, so one muon may exceed 200 GeV while its pair is still in a
    # calibrated cell; applying the cell edge per muon rejects legitimate events
    # (three of them in the J/psi window, the first time this was tried).
    "muon_pt_GeV": (3.5, 500.0),
    "muon_abs_eta": (0.0, 2.4),
    # the actual domain, applied to the pair, because that is how the cells are defined
    "cell_mean_pt_GeV": (3.5, 200.0),
    "cell_mean_abs_eta": (0.0, 2.4),
    # the calibration is resonance-anchored: a pair far from a resonance mass was
    # never in the anchor table, and the response is not validated there
    "pair_mass_GeV": (2.95, 3.25),
    "boundary_tolerance": 1e-6,  # the data is cut exactly at the edge
}

# Measured accuracy, each traceable to an artifact. These are the numbers the
# deliverable may claim -- nothing stronger.
ACCURACY = {
    "core_width_gauge_pm_50MeV": {
        "value": 0.020, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py",
        "meaning": "0 = at the noise floor, 1 = no better than no correction"},
    "mass_ks_gauge": {
        "value": 0.129, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/checkpoint_gauge_compare.json"},
    "mass_w1_gauge": {
        "value": 0.295, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/checkpoint_gauge_compare.json",
        "meaning": "0.295 against 2.038 for the previous checkpoint: the W1 gauge is "
                   "what motivated the change"},
    "core_width_MeV": {
        "value": {"data": 26.7, "simulator": 26.1},
        "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim_selftest.py",
        "meaning": "in a +-50 MeV window; the pair is at the noise floor"},
    "tail_beyond_150MeV_pct": {
        "value": 0.92, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/mass_preservation_compare.json",
        "meaning": "was 5.42% for the previous checkpoint, with a worst case of +7.8 GeV"},
    "peak_position_pp": {
        "value": [0.0006, 0.0018, 0.0075],
        "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_position_v7.json",
        "meaning": "J/psi, psi(2S), Upsilon(1S); percentage points"},
    "closure_pass_count": {
        "value": [28, 36], "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/corrected_split.json",
        "caveat": "not a measurement: it moves between 13 and 30 across legitimate "
                  "analysis choices (results/ml/gate_a_verdict.json)"},
    "out_of_domain": ["trigger efficiency", "combinatoric background",
                      "radiative tail", "event-level common mode above 0.64%"],
}


def sha256_of(path) -> str:
    import hashlib
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class FastSimulator:
    """Sample the learned detector response.

    Use ``FastSimulator.delivered()`` for the guarded, user-facing object;
    the bare constructor is the unguarded one the analysis code uses.
    """

    def __init__(self, ckpt: str | Path | None = None, device: str = "cpu",
                 seed: int = 0, strict: bool = False):
        if ckpt is None:
            ckpt = Path(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\dimuon_anchor\results") / "ml" / DELIVERED
        ckpt = Path(ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"delivered checkpoint not found at {ckpt}; run reproduce.sh or pass "
                f"an explicit ckpt")
        self.ckpt = ckpt
        self.ckpt_sha256 = sha256_of(ckpt)
        self.strict = strict
        self.device = device
        raw = torch.load(ckpt, map_location=device)
        state = raw.get("state_dict", raw) if isinstance(raw, dict) else raw
        # Infer the architecture from the state dict instead of requiring the
        # caller to repeat it: a hard-coded component count silently fails to
        # load any checkpoint trained with a different one.
        k = int(state["head_w.weight"].shape[0])
        hidden = int(state["trunk.0.weight"].shape[0])
        n_layers = sum(1 for key in state if key.startswith("trunk.")
                       and key.endswith(".weight"))
        sig_hi = tuple(float(x) for x in state["sig_hi"].tolist())
        common_dim = int(state["common_max"].numel()) if "common_max" in state else 0
        common_hidden = (int(state["common_net.0.weight"].shape[0])
                         if common_dim > 0 else 32)
        common_max = (tuple(float(x) for x in state["common_max"].tolist())
                      if common_dim > 0 else (0.02, 0.01, 0.01))
        if common_dim == 0 and "common_max" in state:
            # Old zero-common checkpoints may carry an empty buffer from an
            # intermediate build; it carries no weights.
            state = {k: v for k, v in state.items() if k != "common_max"}
        self.model = NeuralResponse(n_components=k, hidden=hidden,
                                    n_layers=n_layers, sig_hi=sig_hi,
                                    common_dim=common_dim,
                                    common_hidden=common_hidden,
                                    common_max=common_max).to(device)
        self.model.load_state_dict(state)
        self.model.eval()
        self.arch = {"n_components": k, "hidden": hidden, "n_layers": n_layers,
                     "sig_hi": list(sig_hi), "common_dim": common_dim}
        self.gen = torch.Generator(device=device).manual_seed(seed)

    @classmethod
    def delivered(cls, device: str = "cpu", seed: int = 0) -> "FastSimulator":
        """The user-facing entry point: the shipped checkpoint, with the domain guard on.

        The analysis code constructs FastSimulator directly and passes strict=False
        semantics implicitly, because the calibration itself spans a wider per-muon
        range than the cell mean. A user calling the delivered simulator should not be
        able to feed it kinematics it was never validated on without noticing.
        """
        return cls(None, device=device, seed=seed, strict=True)

    # ------------------------------------------------------------------ #
    def _check_domain(self, pt, eta):
        """Refuse out-of-domain kinematics, warn near the edge.

        A calibrated response is only meaningful where it was calibrated. Silently
        extrapolating is the failure mode this whole project is about, so the check is
        in the call path rather than in a comment.
        """
        pt_lo, pt_hi = VALIDITY["muon_pt_GeV"]
        e_lo, e_hi = VALIDITY["muon_abs_eta"]
        # a 1e-6 tolerance: the dataset is cut exactly at pT = 3.5 GeV, so a naive
        # strict comparison rejects the boundary events on float rounding
        eps = 1e-6
        bad_pt = (pt < pt_lo - eps) | (pt > pt_hi + eps)
        bad_eta = (np.abs(eta) < e_lo - eps) | (np.abs(eta) > e_hi + eps)
        bad = bad_pt | bad_eta
        frac = float(np.mean(bad)) if bad.size else 0.0
        if frac > 0.0:
            n_pt = int(np.sum(bad_pt))
            n_e = int(np.sum(bad_eta))
            msg = (f"{n_pt} muons outside pT [{pt_lo}, {pt_hi}] GeV and {n_e} outside "
                   f"|eta| [{e_lo}, {e_hi}] ({frac*100:.2f}% of the batch); the "
                   f"response is not calibrated there")
            if self.strict and frac > 0.05:
                raise ValueError(
                    msg + ". More than 5% is out of domain: pass strict=False only if "
                    "you mean to extrapolate.")
            import warnings
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    @staticmethod
    def accuracy() -> dict:
        """The measured precision this simulator may claim."""
        return ACCURACY

    @torch.no_grad()
    def pair(self, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2):
        """Truth pair -> reco pair, enforcing the actual calibration domain.

        The cell is defined by the MEAN of the two muons, so the check is too. Doing it
        per muon instead rejects legitimate high-pT muons whose pair still sits inside a
        calibrated cell (three such events in the J/psi window).
        """
        pt1 = np.asarray(pt1, np.float32); pt2 = np.asarray(pt2, np.float32)
        eta1 = np.asarray(eta1, np.float32); eta2 = np.asarray(eta2, np.float32)
        mean_pt = 0.5 * (pt1 + pt2)
        mean_abseta = 0.5 * (np.abs(eta1) + np.abs(eta2))
        eps = VALIDITY["boundary_tolerance"]
        lo, hi = VALIDITY["cell_mean_pt_GeV"]
        elo, ehi = VALIDITY["cell_mean_abs_eta"]
        bad = ((mean_pt < lo - eps) | (mean_pt > hi + eps)
               | (mean_abseta < elo - eps) | (mean_abseta > ehi + eps))
        frac = float(np.mean(bad)) if bad.size else 0.0
        if frac > 0.0:
            msg = (f"{int(np.sum(bad))} of {bad.size} pairs ({frac*100:.2f}%) fall "
                   f"outside the calibrated cell domain (mean pT [{lo}, {hi}] GeV, "
                   f"mean |eta| [{elo}, {ehi}])")
            if self.strict and frac > 0.05:
                # a few edge events in a real sample are expected; a majority outside
                # the domain means the simulator is being used for the wrong thing
                raise ValueError(
                    msg + ". More than 5% is out of domain: pass strict=False only if "
                    "you mean to extrapolate.")
            if frac > 0.0:
                import warnings
                warnings.warn(msg, RuntimeWarning, stacklevel=2)
        out = self.dimuon(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2)
        lo, hi = VALIDITY["pair_mass_GeV"]
        off = (out["m"] < lo) | (out["m"] > hi)
        if np.any(off):
            import warnings
            warnings.warn(
                f"{int(np.sum(off))} simulated pairs land outside the calibrated mass "
                f"window [{lo}, {hi}] GeV: this is the tail region, which the closure "
                f"did not validate", RuntimeWarning, stacklevel=2)
        return out

    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def _reco_from_abc(self, pt_t, eta_t, phi_t, abc):
        """Convert one muon's residual sample to reco coordinates."""
        a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
        px, py, pz, e = reco_fourvec(pt_t, eta_t, phi_t, a, b, c, M_MU)
        pt_r = torch.hypot(px, py)
        eta_r = torch.asinh(pz / pt_r.clamp_min(1e-9))
        phi_r = torch.atan2(py, px)
        return {"pt": pt_r.cpu().numpy(), "eta": eta_r.cpu().numpy(),
                "phi": phi_r.cpu().numpy()}

    @torch.no_grad()
    def reco_from_truth(self, pt, eta, phi, q):
        """Per-muon response. Inputs are numpy arrays; returns numpy arrays."""
        pt_a = np.asarray(pt, np.float32)
        eta_a = np.asarray(eta, np.float32)
        self._check_domain(pt_a, eta_a)
        pt_t = torch.as_tensor(pt_a, device=self.device)
        eta_t = torch.as_tensor(eta_a, device=self.device)
        phi_t = torch.as_tensor(np.asarray(phi, np.float32), device=self.device)
        q_t = torch.as_tensor(np.asarray(q, np.float32), device=self.device)
        abc, _ = self.model.sample(torch.log(pt_t.clamp_min(1e-3)), eta_t, q_t,
                                   generator=self.gen)
        a, b, c = abc[:, 0], abc[:, 1], abc[:, 2]
        px, py, pz, e = reco_fourvec(pt_t, eta_t, phi_t, a, b, c, M_MU)
        pt_r = torch.hypot(px, py)
        eta_r = torch.asinh(pz / pt_r.clamp_min(1e-9))
        phi_r = torch.atan2(py, px)
        return {"pt": pt_r.cpu().numpy(), "eta": eta_r.cpu().numpy(),
                "phi": phi_r.cpu().numpy(), "q": np.asarray(q)}

    @torch.no_grad()
    def dimuon(self, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2):
        """Full pair simulation -> reco dimuon observables."""
        t0 = time.perf_counter()
        if getattr(self.model, "common_dim", 0) > 0:
            # Pair-level path: one shared common-mode latent for both muons.
            self._check_domain(np.asarray(pt1, np.float32),
                               np.asarray(eta1, np.float32))
            self._check_domain(np.asarray(pt2, np.float32),
                               np.asarray(eta2, np.float32))
            pt1_t = torch.as_tensor(np.asarray(pt1, np.float32), device=self.device)
            eta1_t = torch.as_tensor(np.asarray(eta1, np.float32), device=self.device)
            phi1_t = torch.as_tensor(np.asarray(phi1, np.float32), device=self.device)
            pt2_t = torch.as_tensor(np.asarray(pt2, np.float32), device=self.device)
            eta2_t = torch.as_tensor(np.asarray(eta2, np.float32), device=self.device)
            phi2_t = torch.as_tensor(np.asarray(phi2, np.float32), device=self.device)
            abc1, abc2, _ = self.model.sample_pair(
                torch.log(pt1_t.clamp_min(1e-3)), eta1_t,
                torch.as_tensor(np.asarray(q1, np.float32), device=self.device),
                torch.log(pt2_t.clamp_min(1e-3)), eta2_t,
                torch.as_tensor(np.asarray(q2, np.float32), device=self.device),
                generator=self.gen)
            r1 = self._reco_from_abc(pt1_t, eta1_t, phi1_t, abc1)
            r2 = self._reco_from_abc(pt2_t, eta2_t, phi2_t, abc2)
        else:
            r1 = self.reco_from_truth(pt1, eta1, phi1, q1)
            r2 = self.reco_from_truth(pt2, eta2, phi2, q2)
        px1, py1, pz1, e1 = _fourvec(r1["pt"], r1["eta"], r1["phi"])
        px2, py2, pz2, e2 = _fourvec(r2["pt"], r2["eta"], r2["phi"])
        PX, PY, PZ, E = px1 + px2, py1 + py2, pz1 + pz2, e1 + e2
        m2 = E * E - PX * PX - PY * PY - PZ * PZ
        m = np.sqrt(np.clip(m2, 1e-8, None))
        pt = np.hypot(PX, PY)
        ratio = np.clip(PZ / np.maximum(E, 1e-12), -0.999999999, 0.999999999)
        y = 0.5 * np.log((1.0 + ratio) / (1.0 - ratio))
        out = {"m": m, "pt": pt, "y": y, "phi": np.arctan2(PY, PX),
               "pt1": r1["pt"], "eta1": r1["eta"], "phi1": r1["phi"],
               "pt2": r2["pt"], "eta2": r2["eta"], "phi2": r2["phi"],
               "wall_s": time.perf_counter() - t0, "n": int(np.size(pt1))}
        return out

    def benchmark(self, n: int = 1_000_000) -> dict:
        rng = np.random.default_rng(7)
        pt = rng.uniform(4.0, 40.0, n)
        eta = rng.uniform(-2.4, 2.4, n)
        phi = rng.uniform(-np.pi, np.pi, n)
        q = rng.choice([-1.0, 1.0], n)
        t0 = time.perf_counter()
        self.reco_from_truth(pt, eta, phi, q)
        dt = time.perf_counter() - t0
        return {"n_muons": n, "wall_s": dt, "muons_per_s": n / dt,
                "pairs_per_s": (n / 2) / dt}


def _fourvec(pt, eta, phi, mass=M_MU):
    px = pt * np.cos(phi)
    py = pt * np.sin(phi)
    pz = pt * np.sinh(eta)
    e = np.sqrt(px * px + py * py + pz * pz + mass * mass)
    return px, py, pz, e


def pair_mass(pt1, eta1, phi1, pt2, eta2, phi2):
    px1, py1, pz1, e1 = _fourvec(pt1, eta1, phi1)
    px2, py2, pz2, e2 = _fourvec(pt2, eta2, phi2)
    PX, PY, PZ, E = px1 + px2, py1 + py2, pz1 + pz2, e1 + e2
    return np.sqrt(np.clip(E * E - PX * PX - PY * PY - PZ * PZ, 1e-8, None))


def pair_observables(pt1, eta1, phi1, pt2, eta2, phi2, mass=M_MU):
    """Canonical pair kinematics: dict with m, pt, y, phi.

    ONE implementation, ONE contract. Earlier scripts each defined their own
    `pair_obs` and one of them omitted 'm', which produced a KeyError deep inside
    a fit. Duplicated helpers with drifting contracts are the same failure mode
    as the original tuple/dict/array soup in otus_core.physics.
    """
    px1, py1, pz1, e1 = _fourvec(pt1, eta1, phi1, mass)
    px2, py2, pz2, e2 = _fourvec(pt2, eta2, phi2, mass)
    PX, PY, PZ, E = px1 + px2, py1 + py2, pz1 + pz2, e1 + e2
    r = np.clip(PZ / np.maximum(E, 1e-12), -0.999999999, 0.999999999)
    return {"m": np.sqrt(np.clip(E * E - PX * PX - PY * PY - PZ * PZ, 0.0, None)),
            "pt": np.hypot(PX, PY),
            "y": 0.5 * np.log((1.0 + r) / (1.0 - r)),
            "phi": np.arctan2(PY, PX)}


def scale_to_mass(pt1, eta1, phi1, pt2, eta2, phi2, target_m, iters=40):
    """Rescale both muon momenta so the pair invariant mass equals target_m.

    eta and phi are unchanged, so this is a pure momentum rescaling; the pair
    mass is monotone in the scale factor, hence bisection converges.
    Vectorised over pairs.
    """
    lo = np.full_like(pt1, 0.2)
    hi = np.full_like(pt1, 5.0)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        m = pair_mass(pt1 * mid, eta1, phi1, pt2 * mid, eta2, phi2)
        below = m < target_m
        lo = np.where(below, mid, lo)
        hi = np.where(below, hi, mid)
    s = 0.5 * (lo + hi)
    return pt1 * s, pt2 * s
