"""Put the peak-shape limitation in the deliverable contract.

A user must know that the simulator's global mass peak is 28% wider (FWHM) than the
data's, even though the per-cell widths and the peak position are calibrated. The figure
that showed this was previously drawn with sideband-subtracted data, which made the
comparison look worse; the corrected figure keeps both distributions intact and shows the
residual honestly.
"""
import pathlib

p = pathlib.Path("FASTSIM.md")
s = p.read_text(encoding="utf-8")

anchor = "## Validity domain, enforced in code"
assert anchor in s, "anchor not found"

block = """## The global mass peak is broader than the data's

The per-cell widths and the peak position are calibrated; the *shape* of the global peak
is not. Inside $\\pm60$ MeV of the $J/\\psi$:

| | data | simulator |
| --- | --- | --- |
| peak position | $-3.0$ MeV from PDG | $-6.2$ MeV |
| FWHM | $72$ MeV | $92$ MeV ($+28\\%$) |
| peak height (relative) | $1.00$ | $0.87$ |

The cause is a training choice now identified: the model caps each component's angular
scale at $0.35$, three orders of magnitude above the measured resolution of $\\sim10^{-4}$,
so a small fraction of muons receive unphysical angular smearing. Those events are too few
to move a fitted width, but they broaden the distribution bin by bin.

A tight cap ($0.01$) reduces the FWHM offset from $+28\\%$ to $+11\\%$ and the peak-position
error from $3.2$ to $0.7$ MeV, but costs seven closure slices ($28/36 \\to 21/36$). The
delivered checkpoint is therefore the calibrated one, and this limitation is stated
rather than traded away silently.

For a mass-shape analysis, prefer the tight-cap checkpoint
(`results/ml/neural_response_v22_tight.pt`); for a calibration study, use the delivered
one.

"""
s = s.replace(anchor, block + anchor, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("FASTSIM.md: peak-shape limitation documented")
