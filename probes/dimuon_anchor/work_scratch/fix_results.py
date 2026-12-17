import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
old = """these limits: a prior-based deconvolution of the $Z$ line shape returns
$1343\\pm2$~MeV against an independently measured $807$~MeV."""
new = """these limits. A physics prior does help where the line shape is known: a
prior-based deconvolution of the $Z$ peak gives $1343\\pm2$~MeV with
$\\chi^2/\\mathrm{ndf}=2.97$, better than a Voigt with the Lorentzian width fixed
to the PDG value ($1477$~MeV, $\\chi^2/\\mathrm{ndf}=14.6$). What the prior does
\\emph{not} fix is the $Z$ anchor itself: fitting the Voigt with a free
Lorentzian width returns $\\sigma=807$~MeV with $\\gamma=1.998$~GeV, 20\\% below
the PDG width, i.e. a degenerate solution that must not be quoted as the
resolution."""
assert old in s, "results pattern not found"
s = s.replace(old, new)
s = s.replace("""these limits: a prior-based deconvolution of the $Z$ line shape returns""",
              """these limits: a prior-based deconvolution of the $Z$ line shape returns""")
p.write_text(s, encoding="utf-8", newline="\n")
print("results paragraph corrected")
