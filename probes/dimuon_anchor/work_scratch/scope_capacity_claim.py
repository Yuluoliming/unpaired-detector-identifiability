"""Scope the capacity claim to the observable it was measured on.

The benchmark compares a five-parameter family against a 20,559-parameter network on
the per-cell core width. A diagnostic now shows the line-shape moments vary
systematically across cells (excess kurtosis -1.25 to +1.85, correlation -0.53 with
|eta|), so the width is not a lossless summary. Saying "capacity is not the
constraint" without that qualifier over-generalises: with the full line shape as the
input the comparison could reverse.

This edits the abstract, the introduction and the benchmark subsection to say what
was measured and on what.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # ---- abstract: name the observable the claim is conditional on
    (r"""We then identify what actually limits such a calibration, and it is not model
capacity. Fitted on the same twelve $J/\psi$ anchors, a five-parameter
Rochester-form family passes $71\%$ of held-out slices while a $20{,}559$-parameter
conditional density network passes $45\%$.""",
     r"""We then identify what actually limits such a calibration. For the observable used
here --- the per-cell core width --- it is not model capacity: fitted on the same
twelve $J/\psi$ anchors, a five-parameter Rochester-form family passes $71\%$ of
held-out slices while a $20{,}559$-parameter conditional density network passes
$45\%$. That statement is conditional on the width, and we say so: the line shape's
moments vary systematically across cells, so a richer per-cell observable would
carry information this comparison never sees."""),

    # ---- introduction, contribution 2
    (r"""Consistent with this, a five-parameter analytic family
outperforms a $20{,}559$-parameter network given the same anchors
(\S\ref{sec:benchmark}).""",
     r"""Consistent with this, a five-parameter analytic family
outperforms a $20{,}559$-parameter network given the same anchors
(\S\ref{sec:benchmark}) --- but only when the per-cell width is the observable.
Whether the ordering survives a full line-shape comparison is open, and
\S\ref{sec:benchmark} measures how much shape the width discards."""),

    # ---- benchmark subsection: the diagnostic and what it implies
    (r"""Two baselines that would be natural here are absent, and the omission is stated""",
     r"""\paragraph{What this comparison does not test.} Every row of the table is scored on
the per-cell core width, so the comparison sees one number per cell. The line shape
carries more than that, and the extra is not noise: across the anchor cells the
excess kurtosis ranges from $-1.25$ to $+1.85$ and correlates with $|\eta|$ at
$-0.53$ (\texttt{width\_information\_loss.json}). The width therefore discards shape
information that varies exactly where the response varies. The ordering above is a
statement about extracting the last bit from a low-dimensional summary; it does not
establish that a high-capacity model would lose on the full conditional line shape,
and the fair version of that comparison requires retraining both models on a
density-matching objective. We have not run it, and the claim is scoped accordingly.

The one part of the argument that does not depend on the summary is the symmetry
behind the azimuthal direction: a common rotation of a back-to-back pair leaves the
\emph{entire} mass distribution unchanged, not just its width, so no mass-based
observable recovers it.

Two baselines that would be natural here are absent, and the omission is stated"""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} scoping edits")
