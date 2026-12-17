# -*- coding: utf-8 -*-
"""Assemble answers.npz from part_Z.npz and part_J.npz (38 arrays, section 4)."""
from __future__ import annotations

import sys
import numpy as np

sys.stdout.reconfigure(encoding="utf-8")

OUT = r"C:\Users\AhrixMarin\Desktop\otus_program\studies\REV15"

SUFFIXES = [
    "os_hist", "ss_hist",
    "const_n_s", "const_k0", "const_chi2",
    "const_bkg_count", "const_bkg_mean", "const_bkg_variance",
    "linear_n_s", "linear_k0", "linear_k1", "linear_chi2",
    "linear_bkg_count", "linear_bkg_mean", "linear_bkg_variance",
    "low_k0", "low_k0_error", "high_k0", "high_k0_error",
]

answers = {}
for res, ncells in (("Z", 6), ("J", 8)):
    with np.load(OUT + "\\part_%s.npz" % res) as z:
        for suf in SUFFIXES:
            a = np.asarray(z[suf], dtype=np.float64)
            if suf in ("os_hist", "ss_hist"):
                assert a.shape == (ncells, z["os_hist"].shape[1]), (res, suf, a.shape)
            else:
                assert a.shape == (ncells,), (res, suf, a.shape)
            answers["%s_%s" % (res, suf)] = a

assert len(answers) == 38, len(answers)
np.savez(OUT + "\\answers.npz", **answers)

print("wrote answers.npz with %d arrays" % len(answers))
bad = []
for k in sorted(answers):
    a = answers[k]
    n_bad = int(np.count_nonzero(~np.isfinite(a)))
    print("  %-24s %-10s finite_ok=%s%s" % (k, str(a.shape), n_bad == 0,
                                            "" if n_bad == 0 else "  BAD=%d" % n_bad))
    if n_bad:
        bad.append((k, n_bad))
print("arrays with non-finite entries: %d" % len(bad))
