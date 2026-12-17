"""Add the binning-sensitivity result to the anchoring subsection.

The measured width is a cell average. Splitting every pT bin in two and re-fitting
the same events shows the coarse measurement equals the fine-bin mixture in almost
every cell, so the grid is not a systematic bias; where the two disagree, the fine
sub-bins are the unstable ones.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""The verifier reproduces 38 of 41 anchor
slices with a ratio of exactly 1.000, so the acceptance estimator is the same
functional that produced the calibration.""")

new = (r"""The verifier reproduces 38 of 41 anchor
slices with a ratio of exactly 1.000, so the acceptance estimator is the same
functional that produced the calibration.

The grid is coarse, and that is a choice worth testing rather than assuming. A cell
reports the resolution averaged over its kinematic extent, so a coarse cell mixes
more than a fine one. Splitting every $p_T$ bin at its geometric midpoint and
re-fitting the same events gives a coarse width that matches the fine-bin mixture
to a median of $0.00\%$, with a range of $-6.5\%$ to $+0.7\%$ over the fifteen cells
where both fits are sane (\texttt{binning\_sensitivity.json}). The one large
deviation sits in the lowest-$p_T$ barrel cell, where the trigger turn-on makes the
half-bins unstable, and one further cell was discarded because a sub-bin fit landed
at $1$~MeV, which a $20$--$60$~MeV resolution cannot produce. The granularity
therefore does not bias the measured resolution at the level that matters here, and
where it could, finer bins are the less reliable choice.""")

assert old in s, "anchoring paragraph not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("binning-sensitivity paragraph added to the anchoring subsection")
