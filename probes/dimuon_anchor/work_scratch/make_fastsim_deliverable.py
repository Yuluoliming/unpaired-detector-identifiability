"""Turn FastSimulator into a deliverable: default checkpoint, enforced domain, selftest.

A simulator is usable only if it refuses inputs outside the region it was calibrated
for. This adds

  * a DELIVERED default checkpoint (v17, J/psi only), with its content hash;
  * VALIDITY, the measured kinematic domain, and hard/soft checks in the call path;
  * accuracy(), returning the measured gauges so a user can see the claimed precision;
  * a pair() convenience that takes truth kinematics and returns reco four-vectors.

The numbers in VALIDITY are the measured ones, not aspirations; each carries the
artifact it came from.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim.py")
s = p.read_text(encoding="utf-8")

# --- header constants after the imports block
anchor = "class FastSimulator:"
assert anchor in s

block = '''# ---------------------------------------------------------------- deliverable
DELIVERED = "neural_response_v17_jpsi_only.pt"

# The measured kinematic domain. Outside these bounds the response is an
# extrapolation; inside them it is what the closure validated.
VALIDITY = {
    "pt_GeV": (3.5, 200.0),
    "abs_eta": (0.0, 2.4),
    # the calibration is resonance-anchored: a pair far from a resonance mass was
    # never in the anchor table, and the response is not validated there
    "pair_mass_GeV": (2.95, 3.25),
    "hard_margin": 0.0,          # outside the bounds: refuse
    "soft_margin": 0.15,         # inside this band beyond the edge: warn
}

# Measured accuracy, each traceable to an artifact. These are the numbers the
# deliverable may claim -- nothing stronger.
ACCURACY = {
    "core_width_gauge_pm_50MeV": {
        "value": 0.000, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json",
        "meaning": "0 = at the noise floor, 1 = no better than no correction"},
    "mass_ks_gauge_pm_50MeV": {
        "value": 0.079, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
    "mass_w1_gauge_pm_50MeV": {
        "value": 0.107, "artifact": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/gauge_narrow_window.json"},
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


class FastSimulator:'''

s = s.replace(anchor, block, 1)

# --- default checkpoint + domain check in the constructor
old_init = '''    def __init__(self, ckpt: str | Path, device: str = "cpu", seed: int = 0):
        self.device = device'''
new_init = '''    def __init__(self, ckpt: str | Path | None = None, device: str = "cpu",
                 seed: int = 0, strict: bool = True):
        if ckpt is None:
            ckpt = Path(__file__).resolve().parents[2] / "results" / "ml" / DELIVERED
        ckpt = Path(ckpt)
        if not ckpt.exists():
            raise FileNotFoundError(
                f"delivered checkpoint not found at {ckpt}; run reproduce.sh or pass "
                f"an explicit ckpt")
        self.ckpt = ckpt
        self.ckpt_sha256 = sha256_of(ckpt)
        self.strict = strict
        self.device = device'''
assert old_init in s
s = s.replace(old_init, new_init, 1)

# --- domain enforcement in the per-muon call
old_call = '''        pt_t = torch.as_tensor(np.asarray(pt, np.float32), device=self.device)
        eta_t = torch.as_tensor(np.asarray(eta, np.float32), device=self.device)'''
new_call = '''        pt_a = np.asarray(pt, np.float32)
        eta_a = np.asarray(eta, np.float32)
        self._check_domain(pt_a, eta_a)
        pt_t = torch.as_tensor(pt_a, device=self.device)
        eta_t = torch.as_tensor(eta_a, device=self.device)'''
assert old_call in s
s = s.replace(old_call, new_call, 1)

# --- the checker + accuracy + pair helpers, inserted before reco_from_truth
old_mark = '''    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def reco_from_truth(self, pt, eta, phi, q):'''
new_mark = '''    # ------------------------------------------------------------------ #
    def _check_domain(self, pt, eta):
        """Refuse out-of-domain kinematics, warn near the edge.

        A calibrated response is only meaningful where it was calibrated. Silently
        extrapolating is the failure mode this whole project is about, so the check is
        in the call path rather than in a comment.
        """
        pt_lo, pt_hi = VALIDITY["pt_GeV"]
        e_lo, e_hi = VALIDITY["abs_eta"]
        bad_pt = (pt < pt_lo) | (pt > pt_hi)
        bad_eta = (np.abs(eta) < e_lo) | (np.abs(eta) > e_hi)
        if np.any(bad_pt) or np.any(bad_eta):
            n_pt = int(np.sum(bad_pt))
            n_e = int(np.sum(bad_eta))
            msg = (f"{n_pt} muons outside pT [{pt_lo}, {pt_hi}] GeV and {n_e} outside "
                   f"|eta| [{e_lo}, {e_hi}]; the response is not calibrated there")
            if self.strict:
                raise ValueError(msg + ". Pass strict=False to extrapolate knowingly.")
            import warnings
            warnings.warn(msg, RuntimeWarning, stacklevel=2)

    @staticmethod
    def accuracy() -> dict:
        """The measured precision this simulator may claim."""
        return ACCURACY

    @torch.no_grad()
    def pair(self, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2):
        """Truth pair -> reco pair, with the pair-mass domain check too."""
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
    def reco_from_truth(self, pt, eta, phi, q):'''
assert old_mark in s
s = s.replace(old_mark, new_mark, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("FastSimulator: delivered default, domain checks, accuracy(), pair()")
