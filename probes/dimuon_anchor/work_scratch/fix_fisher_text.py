import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
# replace the Fisher paragraph (lines 558-561 1-indexed -> 557..560 0-indexed)
i0 = next(k for k,l in enumerate(lines) if l.startswith("weakest direction is determined"))
i1 = next(k for k,l in enumerate(lines) if k > i0 and l.rstrip().endswith("not an unidentifiable one"))
new = r"""weakest direction is determined to $\sigma\simeq2.0\times10^{-4}$. That direction
is $99.6\%$ $\sigma_\phi$: the conditional mass spectra constrain the momentum
terms and $\sigma_\eta$, and do not constrain the azimuthal smearing --- which is
what a back-to-back pair should do, since a common azimuthal rotation of the two
muons leaves the mass unchanged. The uncertainty along it is twice the value of
$\sigma_\phi$ itself ($1.0\times10^{-4}$), so the correct statement is a
\emph{poorly constrained parameter of known size}, not an unidentifiable one""".split("\n")
lines[i0:i1+1] = new
# replace the caption
j0 = next(k for k,l in enumerate(lines) if l.startswith(r"\caption{A single-inclusive-width comparison"))
j1 = next(k for k,l in enumerate(lines) if k > j0 and l.rstrip().endswith("rather than a null space.}"))
cap = r"""\caption{Information spectrum of the four-parameter response from the 20
conditional mass spectra. Left: the $1\sigma$ uncertainty along each independent
eigen-direction; the ratio of the weakest to the strongest is $96$, and there is
no null direction. Right: the composition of the best and weakest combinations.
The weakest is $99.6\%$ azimuthal smearing, which is the physically expected
result --- a common azimuthal rotation of a back-to-back pair does not change the
mass.}""".split("\n")
lines[j0:j1+1] = cap
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("fisher paragraph and caption replaced by line number")
