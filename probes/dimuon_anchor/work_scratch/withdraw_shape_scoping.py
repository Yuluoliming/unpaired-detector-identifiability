"""Withdraw the shape-scoping paragraph: inside the fitted core the shape is Gaussian.

Two turns ago the paper gained a paragraph saying the line shape varies systematically
across cells (kurtosis -1.25 to +1.85, correlation -0.53 with |eta|) and that the
capacity comparison could therefore reverse on a richer observable. That diagnostic
used a raw-moment window, which is biased wide in the presence of background.

Redone on the anchor-fit window, the 13 J/psi cells have skew -0.076..+0.016 and
excess kurtosis -0.067..+0.011: the core is Gaussian to a few percent, so a width is
a near-sufficient summary of it. The scoping paragraph is replaced by the corrected
measurement, and the abstract sentence that repeated the old claim is corrected too.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # ---- abstract: replace the (wrong) "moments vary systematically" clause
    (r"""That statement is conditional on the width, and we say so: the line shape's
moments vary systematically across cells, so a richer per-cell observable would
carry information this comparison never sees.""",
     r"""That statement is made on the per-cell width, and we tested whether a richer
observable would change it: inside the fitted core the $J/\psi$ line shape is Gaussian
to $\lvert\mathrm{skew}\rvert<0.08$ and $\lvert\mathrm{excess\ kurtosis}\rvert<0.07$
across all 13 cells, so the width is a near-sufficient summary of the core and a
shape-sensitive loss has little left to fit there. What the width does discard is the
tail beyond $\pm3\sigma$, which this paper separately shows is not calibratable from a
line shape."""),

    # ---- introduction, contribution 2
    (r"""(\S\ref{sec:benchmark}) --- but only when the per-cell width is the observable.
Whether the ordering survives a full line-shape comparison is open, and
\S\ref{sec:benchmark} measures how much shape the width discards.""",
     r"""(\S\ref{sec:benchmark}). We checked whether that ordering is an artefact of
summarising each cell by its width, and for the $J/\psi$ anchors it is not: the core
line shape is Gaussian to a few percent, so the width loses almost nothing that a
shape-matching loss could recover."""),

    # ---- benchmark subsection: replace the paragraph with the corrected one
    (r"""\paragraph{What this comparison does not test.} Every row of the table is scored on
the per-cell core width, so the comparison sees one number per cell. The line shape
carries more than that, and the extra is not noise: across the anchor cells the
excess kurtosis ranges from $-1.25$ to $+1.85$ and correlates with $|\eta|$ at
$-0.53$ (\texttt{width\_information\_loss.json}). The width therefore discards shape
information that varies exactly where the response varies. The ordering above is a
statement about extracting the last bit from a low-dimensional summary; it does not
establish that a high-capacity model would lose on the full conditional line shape,
and the fair version of that comparison requires retraining both models on a
density-matching objective. We have not run it, and the claim is scoped accordingly.""",
     r"""\paragraph{What this comparison does not test.} Every row of the table is scored on
the per-cell core width, so the comparison sees one number per cell. Whether that
summary discards information a larger model could exploit was checked rather than
assumed. Inside the \emph{fitted} core window --- the one the anchor fits define,
which models the background explicitly --- the $J/\psi$ line shape is Gaussian: over
the 13 anchor cells the skewness runs from $-0.076$ to $+0.016$ and the excess
kurtosis from $-0.067$ to $+0.011$ (\texttt{line\_shape\_gaussianity.json}). A width
is therefore a near-sufficient summary of the core and a shape-matching objective has
almost nothing left to fit there. Two caveats bound this statement: the held-out
$\psi(2S)$ cells are less Gaussian (up to $\lvert\mathrm{kurt}\rvert=4$, at much lower
statistics), and everything beyond $\pm3\sigma$ is untouched by either model, which is
the tail the paper separately shows cannot be calibrated. An earlier version of this
analysis set the core window from raw moments and reported large cell-to-cell shape
variation; that window is biased wide whenever a background is present, and the
result did not survive the fitted window."""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} corrections")
