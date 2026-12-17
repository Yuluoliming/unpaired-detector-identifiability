import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")

# replace the hand-written tabular with the generated one
i = s.index(r"\begin{tabular}{p{0.40\textwidth}p{0.36\textwidth}p{0.14\textwidth}}")
j = s.index(r"\end{tabular}", i) + len(r"\end{tabular}")
s = s[:i] + "\\input{tables/budget}\n" + s[j:]

# caption: say where the table comes from
s = s.replace(r"""\caption{Systematic budget assembled from the stored artefacts. Entries marked
\emph{not measured} are excluded from every quoted result; they are listed here
rather than omitted.}""",
r"""\caption{Systematic budget, generated directly from
\texttt{results/systematics/budget.json} so that the table cannot drift from the
artifact. Entries marked \emph{not measured} are excluded from every quoted
result; they are listed rather than omitted.}""")

# the Z spectral-closure caveat (the weakness registered in AUDIT.md §3)
s = s.replace(r"""the Kolmogorov--Smirnov distance of the pair $p_T$ spectra is $0.032$ and of the
muon $p_T$ spectra $0.141$.""",
r"""the Kolmogorov--Smirnov distance of the pair $p_T$ spectra is $0.032$ and of the
muon $p_T$ spectra $0.141$. This agreement is weaker evidence than it appears:
the quadratic background absorbs $2.66\times10^{6}$ of the $3.02\times10^{6}$
events in the window, so the total shape is set by the Breit--Wigner times the
QED final-state radiation --- both supplied by the prior, not by the response.
It confirms the prior line shape, not the response model, which is the same
degeneracy that excludes the $Z$ from the anchor table.""")
p.write_text(s, encoding="utf-8", newline="\n")
print("paper: generated table + Z caveat")
