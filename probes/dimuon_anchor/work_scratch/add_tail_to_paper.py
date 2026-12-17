"""Put the measured tail in the paper: 5.3% of pairs beyond +-150 MeV, worst +6 GeV.

This is the sharpest statement of what the closure cannot certify, and it belongs next to
the tail discussion rather than only in the deliverable's documentation.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

anchor = r"\subsection{Where resonance anchoring stops, and why}"
assert anchor in s, "anchor not found"

block = r"""\paragraph{What the closure cannot certify, measured directly.} Applying the response to
20{,}000 real $J/\psi$ pairs whose truth mass is fixed at $3.0969$~GeV gives a median
shift of $-5.5$~MeV and a $68\%$ band of $[-40,+34]$~MeV --- the core, reproduced. But
$5.3\%$ of the pairs land beyond $\pm150$~MeV and the worst lands $+6.0$~GeV away
(\texttt{mass\_preservation.json}). The fitted-width closure cannot see this by
construction: a Gaussian width is set by the $80\%$ in the core, and a $5\%$ tail at
hundreds of MeV barely moves it. The Wasserstein metric does see it, and an earlier
reading of this analysis dismissed exactly that signal as a background artefact --- the
dismissal was wrong.

So the honest description of the delivered simulator is: calibrated in the core to the
noise floor, and uncalibrated in the tails, where $5\%$ of pairs are displaced by
hundreds of MeV. An analysis keeping more than about $95\%$ of its mass window inherits
that population.

"""

s = s.replace(anchor, block + anchor, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("paper: measured tail added")
