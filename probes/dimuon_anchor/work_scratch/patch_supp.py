import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/encoder.py")
s = p.read_text(encoding="utf-8")
s = s.replace("        self.prior_edges = np.linspace(pt_range[0], pt_range[1], n_prior_bins + 1)",
              "        self.pt_range = (float(pt_range[0]), float(pt_range[1]))\n"
              "        self.prior_edges = np.linspace(pt_range[0], pt_range[1], n_prior_bins + 1)")
s = s.replace(
'''        lp_at = self._lp[idx - 1] + frac * (self._lp[idx] - self._lp[idx - 1])''',
'''        lp_at = self._lp[idx - 1] + frac * (self._lp[idx] - self._lp[idx - 1])
        # The prior is only defined on self.pt_range. Outside it searchsorted
        # clamps to the edge and hands back an arbitrary density, which lets the
        # posterior wander to the grid boundary (a ~ +-0.5, a 50% correction).
        # That produced a heavy tail of huge Bayes shifts and made the closure
        # WORSE than doing nothing (rms 1.575% -> 3.000%). Outside the support the
        # prior must be zero, i.e. log = -inf.
        lo_pt, hi_pt = self.pt_range
        outside = (pt_true < lo_pt) | (pt_true > hi_pt)
        lp_at = torch.where(outside, torch.full_like(lp_at, -1e30), lp_at)''')
p.write_text(s, encoding="utf-8", newline="\n")
print("patched: prior support masking")
