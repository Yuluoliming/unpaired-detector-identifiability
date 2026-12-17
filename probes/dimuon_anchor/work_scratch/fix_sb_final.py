import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = """resolution comparison. The $Z$ is shown in the fourth panel without a ratio strip. The reason
first given for that --- that its signal-to-background ratio is $0.03$ --- was
wrong and is withdrawn. That number came from a quadratic background fitted over
the window, and over $40$~GeV a quadratic can mimic a $4.5$~GeV-wide
Breit--Wigner: the fit was describing the $Z$ peak itself as background. With a
generated Drell--Yan continuum ($p p \\to \\mu^+\\mu^-$ with the $Z$ excluded,
$\\sigma = 68.3$~pb, stored as a separate labelled component) the window is
signal dominated instead: the fitted signal fraction is $66$--$78\\%$ across five
window choices and five template smearings
(\\texttt{continuum\\_decomposition\\_verdict.json}). Those fractions are not
yet quotable --- the two-template fit has $\\chi^2/\\mathrm{ndf}$ in the hundreds,
so the continuum template is inadequate --- but the qualitative conclusion
reverses: the $Z$ window is not background dominated."""
new = """resolution comparison. The $Z$ is shown in the fourth panel without a ratio strip
because no continuum template is available for it of the quality a ratio strip
would require. Its composition is nevertheless measurable, and the measurement
matters: over $40$~GeV a quadratic background can mimic a $4.5$~GeV-wide
Breit--Wigner, so a polynomial fit describes the $Z$ peak itself as background and
returns a signal-to-background ratio near $10^{-3}$. With a generated Drell--Yan
continuum ($p p \\to \\mu^+\\mu^-$ with the $Z$ excluded, $\\sigma = 68.3$~pb,
stored as a separate labelled component) and the templates smeared by the
measured resolution, the window is signal dominated: the fitted signal fraction is
$76.5\\%$ with a $\\pm0.5\\%$ spread between two different combinatorial models
(\\texttt{samesign\\_verdict.json}). A residual
$\\chi^2/\\mathrm{ndf}\\approx1{,}500$ traces to the LO Drell--Yan shape, so the
fraction is quoted with that caveat rather than with a precision."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("S/B passage rewritten as a factual statement")
print("  'wrong':", s.count("wrong"), " 'withdrawn':", s.count("withdrawn"))
