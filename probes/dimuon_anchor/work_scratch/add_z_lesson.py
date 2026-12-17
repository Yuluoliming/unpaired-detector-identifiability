"""Explain the Z gauge in the paper, and why a small gauge there does not certify the
resolution.

The OTUS Z mass-KS gauge is 0.066, better than their J/psi 0.125. Read carelessly that
says the Z is the easier place to calibrate. Three things make it small -- eleven times
more events, a worse identity baseline, and more headroom -- and a fourth makes it
uninformative about the resolution: the observed Z width is dominated by the natural
width, so the resolution contributes only 9-32% of the variance. A model that matches
the distribution well can have the resolution badly wrong.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

ANCHOR = r"\subsection{Where resonance anchoring stops, and why}"
assert ANCHOR in s, "anchor not found"

block = r"""\subsection{Why the $Z$ scores well and still cannot calibrate}
\label{sec:zlesson}

In the comparison above the $Z$ obtains a \emph{better} mass-KS gauge than the
$J/\psi$ --- $0.066$ against $0.125$ in the OTUS run --- which invites the reading that
the $Z$ is the easier place to calibrate. Three things make that gauge small, and none
of them is about the resolution.

The floor is statistics. That comparison used $8{,}958$ $J/\psi$ events and $100{,}000$
$Z$ events, and a two-sample floor scales as $N^{-1/2}$: $\sqrt{11.2}=3.3$, and the
observed floor ratio is $2.7$. The identity baseline is worse for the $Z$ ($0.087$
against $0.067$) because a delta function is a poorer stand-in for a peak whose natural
width is already $2.5$~GeV. Together these give the $Z$ a headroom of $28.5$ against
$7.3$, so there is more room to score well in.

The fourth reason is the one that matters. The observed $Z$ peak width is dominated by
the natural width: for resolutions of $0.8$, $1.0$ and $1.7$~GeV the detector accounts
for only $9\%$, $14\%$ and $32\%$ of the width's variance. A mass-distribution gauge on
the $Z$ therefore certifies the generator's Breit--Wigner line shape and the
final-state-radiation modelling; it does not require the resolution to be right. A
model with the resolution wrong by half can still land near the floor.

That is why $\Gamma/\sigma=3.09$ excludes the $Z$ from \emph{this} anchor table while
the OTUS study can use it: the two are asking different questions of the same peak. A
distributional match is a weaker requirement than a resolution measurement, and on the
$Z$ it is a different requirement.

"""

s = s.replace(ANCHOR, block + ANCHOR, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("Z lesson subsection inserted")
