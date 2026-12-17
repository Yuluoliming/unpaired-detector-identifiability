import pathlib, json
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(o,n,t):
    global s
    if o not in s: log.append(("MISS",t)); return
    s = s.replace(o,n,1); log.append(("OK",t))

# sharpen the Fisher paragraph with the weakest-direction content
rep(r"""the weakest direction is determined to $\sigma\simeq2.0\times10^{-4}$, which is of the
same order as the angular smearing itself ($1.0\times10^{-4}$) and about half the
curvature term ($3.3\times10^{-4}$). The correct statement is therefore a
\emph{poorly constrained direction of known size}, not an unidentifiable one""",
r"""the weakest direction is determined to $\sigma\simeq2.0\times10^{-4}$. That
direction is $99.6\%$ $\sigma_\phi$: the conditional mass spectra constrain the
momentum terms and $\sigma_\eta$, and do not constrain the azimuthal smearing,
which is what a back-to-back pair should do --- a common azimuthal rotation of the
two muons leaves the mass unchanged. The same-direction uncertainty is twice the
value of $\sigma_\phi$ itself ($1.0\times10^{-4}$), so the correct statement is a
\emph{poorly constrained parameter of known size}, not an unidentifiable one""",
    "fisher sharper")

# swap the figure to the Fisher spectrum
rep(r"""\includegraphics[width=0.72\textwidth]{identifiability_boundary.png}""",
    r"""\includegraphics[width=0.92\textwidth]{fisher_information.png}""",
    "figure swap")
rep(r"""\caption{A single-inclusive-width comparison: mass core width against an azimuthal
smearing at a fixed per-muon $p_T$ error of $0.50\%$, with the dashed line a
response at a $1.00\%$ $p_T$ error and no angular error. The two agree to $0.87\%$ in this one
number. The multi-cell Fisher analysis in the text supersedes this: with all 20
conditional widths the four parameters are constrained, and the degeneracy
appears as a direction of large but finite uncertainty rather than a null space.}""",
r"""\caption{Information spectrum of the four-parameter response from the 20
conditional mass spectra. Left: the $1\sigma$ uncertainty along each independent
eigen-direction; the ratio of the weakest to the strongest is $96$, and there is
no null direction. Right: the composition of the best and weakest combinations.
The weakest is $99.6\%$ azimuthal smearing, which is the physically expected
result --- a common azimuthal rotation of a back-to-back pair does not change the
mass.}""",
    "caption swap")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,t in log: print(f"  {st:5s} {t}")
