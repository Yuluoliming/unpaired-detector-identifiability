"""Move the calibration domain from the muon level to the pair level.

The bins are defined on the MEAN of the two muons' pT and |eta|, so a single muon may
exceed 200 GeV while its pair still sits inside a calibrated cell. Checking each muon
against [3.5, 200] therefore rejects legitimate events -- three in the J/psi window.

Correct design:
    per-muon  a loose sanity bound, so nonsense is caught but the calibration edge is
              not applied where it does not belong;
    pair      the actual domain: mean pT in [3.5, 200] GeV, mean |eta| < 2.4, and a
              reconstructed mass inside the resonance window.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/fastsim.py")
s = p.read_text(encoding="utf-8")

old_val = '''VALIDITY = {
    "pt_GeV": (3.5, 200.0),
    "abs_eta": (0.0, 2.4),
    # the calibration is resonance-anchored: a pair far from a resonance mass was
    # never in the anchor table, and the response is not validated there
    "pair_mass_GeV": (2.95, 3.25),
    "boundary_tolerance": 1e-6,  # the data is cut exactly at the edge
    "hard_margin": 0.0,          # outside the bounds: refuse
    "soft_margin": 0.15,         # inside this band beyond the edge: warn
}'''
new_val = '''VALIDITY = {
    # per-muon: a loose sanity bound only. The calibration is binned on the MEAN of
    # the two muons, so one muon may exceed 200 GeV while its pair is still in a
    # calibrated cell; applying the cell edge per muon rejects legitimate events.
    "muon_pt_GeV": (3.5, 500.0),
    "muon_abs_eta": (0.0, 2.4),
    # the actual domain, applied to the pair, because that is how the cells are defined
    "cell_mean_pt_GeV": (3.5, 200.0),
    "cell_mean_abs_eta": (0.0, 2.4),
    # the calibration is resonance-anchored: a pair far from a resonance mass was
    # never in the anchor table, and the response is not validated there
    "pair_mass_GeV": (2.95, 3.25),
    "boundary_tolerance": 1e-6,
}'''
assert old_val in s
s = s.replace(old_val, new_val, 1)

old_chk = '''        pt_lo, pt_hi = VALIDITY["pt_GeV"]
        e_lo, e_hi = VALIDITY["abs_eta"]'''
new_chk = '''        pt_lo, pt_hi = VALIDITY["muon_pt_GeV"]
        e_lo, e_hi = VALIDITY["muon_abs_eta"]'''
assert old_chk in s
s = s.replace(old_chk, new_chk, 1)

# the pair-level domain check replaces the mass-only warning
old_pair = '''    @torch.no_grad()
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
        return out'''
new_pair = '''    @torch.no_grad()
    def pair(self, pt1, eta1, phi1, q1, pt2, eta2, phi2, q2):
        """Truth pair -> reco pair, enforcing the actual calibration domain.

        The cell is defined by the MEAN of the two muons, so the check is too. Refusing
        here rather than per muon is what keeps legitimate high-pT muons from being
        rejected while their pair sits inside a calibrated cell.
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
        if np.any(bad):
            msg = (f"{int(np.sum(bad))} pairs fall outside the calibrated cell domain "
                   f"(mean pT [{lo}, {hi}] GeV, mean |eta| [{elo}, {ehi}])")
            if self.strict:
                raise ValueError(msg + ". Pass strict=False to extrapolate knowingly.")
            import warnings
            warnings.warn(msg, RuntimeWarning, stacklevel=2)
        out = self.dimuon(pt1, eta1, phi1, q1, pt2, eta2, phi2, q2)
        mlo, mhi = VALIDITY["pair_mass_GeV"]
        off = (out["m"] < mlo) | (out["m"] > mhi)
        if np.any(off):
            import warnings
            warnings.warn(
                f"{int(np.sum(off))} simulated pairs land outside the calibrated mass "
                f"window [{mlo}, {mhi}] GeV: this is the tail region, which the closure "
                f"did not validate", RuntimeWarning, stacklevel=2)
        return out'''
assert old_pair in s
s = s.replace(old_pair, new_pair, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("domain moved to the pair level; per-muon check is now a sanity bound")
