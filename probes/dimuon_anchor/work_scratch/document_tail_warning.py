"""Put the catastrophic tail at the top of the deliverable, where it belongs.

Measured on 20,000 real pairs: median shift -5.5 MeV and a 68% band of [-40, +34] MeV,
but 5.3% land beyond +-150 MeV and the worst is +6.0 GeV. The closure missed it because
a fitted width is set by the core. An earlier reading of this analysis dismissed the
large Wasserstein gauge as a background artefact; that reading was wrong, and the narrow
window could not see the tail either because it excluded it by construction.

This is the first thing a user must read, so it goes above the accuracy table.
"""
import pathlib

p = pathlib.Path("FASTSIM.md")
s = p.read_text(encoding="utf-8")

anchor = "## Measured accuracy"
assert anchor in s, "anchor not found"

block = """## Read this first: the tail is not calibrated

Applying the response to real J/psi pairs whose truth mass is exactly 3.0969 GeV gives,
over 20,000 pairs:

| | value |
| --- | --- |
| median reco $-$ truth mass | $-5.5$ MeV |
| 68% band | $[-40,\\, +34]$ MeV |
| mean | $+33$ MeV |
| sd | $434$ MeV |
| within $\\pm50$ MeV | 80.5% |
| **beyond $\\pm150$ MeV** | **5.3%** |
| worst single pair | $+6.0$ GeV |

**The core is validated; the tail is not.** About one pair in nineteen lands more than
150 MeV from its true mass, and the worst lands six GeV away. The closure could not
detect this because it fits a Gaussian width per cell, and a width is set by the 80% in
the core; a 5% tail at hundreds of MeV does not move the fitted $\\sigma$.

If your analysis keeps more than ~95% of the mass window, you will inherit this
population. If you need a clean sample, cut on $|m - m_{\\rm PDG}| < 100$ MeV and discard
the rest --- the simulator is trustworthy inside that cut and not outside it.

"""
s = s.replace(anchor, block + anchor, 1)

# correct the accuracy table's framing now that the tail is stated
s = s.replace(
    "In the core all three gauges are below 0.07: about\n93% of the available headroom "
    "is closed.",
    "In the core all three gauges are below 0.07: about\n93% of the available headroom "
    "is closed. These numbers describe the core only; see the\ntail warning above, which "
    "is the more important statement for a user.")

# add the mass-preservation artifact to the accuracy table
s = s.replace(
    "| draw-to-draw width scatter | 0.07 MeV over 8 seeds | this file's measurements |",
    "| draw-to-draw width scatter | 0.07 MeV over 8 seeds | this file's measurements |\n"
    "| mass shift, median | -5.5 MeV | `mass_preservation.json` |\n"
    "| mass shift, beyond +-150 MeV | **5.3% of pairs** | `mass_preservation.json` |")

p.write_text(s, encoding="utf-8", newline="\n")
print("FASTSIM.md: tail warning added above the accuracy table")
