
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
reps=[]
reps.append(("""The headline count therefore carries
$\\pm8$ slices from reference fluctuations, $\\pm4$ from the tail budget, $\\pm2$ from the
truth route and $\\pm2$ from the seed --- a quadrature sum of $\\pm9$ out of $36$.""",
"""The headline count therefore moves by
eight slices under the reference fluctuation, seven under the tail budget, three from
the truth route and three from the seed --- an eleven-slice range out of $36$, so no
slice count is headlined."""))
reps.append(("""and yields a stable number: the response closes $93\\%$ of the available headroom on the
$J/\\psi$ core mass distribution, a gauge of $0.061$, against $0.125$ reported by an
independent implementation on the same quantity (\\S\\ref{sec:gauge}). What ships is a""",
"""and yields a stable number: in the pure-signal $\\pm50$~MeV window of the $J/\\psi$ mass
distribution the response closes $96\\%$ of the available headroom on the KS distance,
$94\\%$ on the Wasserstein distance and $98\\%$ on the core width (\\S\\ref{sec:gauge}).
What ships is a"""))
reps.append(("""measured limits stated rather than hidden: $5.3\\%$ of pairs land beyond $\\pm150$~MeV, and
the global peak is $28\\%$ wider in FWHM than the data's.""",
"""measured limits stated rather than hidden: $0.9\\%$ of pairs land beyond $\\pm150$~MeV, and
the global peak is $14\\%$ wider in FWHM than the data's."""))
reps.append(("""number. The resulting simulator closes 28 of 36 slices within $10\\%$ and 30 at
$2\\sigma$""",
"""number. The resulting simulator closes 21 of 36 slices within $10\\%$ and the same 21
at $2\\sigma$"""))
reps.append(("Gaussian scale mixture with $20{,}574$ parameters whose component scales are tied",
             "Gaussian scale mixture with $20{,}559$ parameters whose component scales are tied"))
reps.append(("""The result is quantitative. The unweighted Jacobian --- the map from the four
response parameters to the 20 conditional widths, before any anchor covariance is
applied --- has condition number $113$: the conditional spectra""",
"""The result is quantitative. The unweighted Jacobian --- the map from the four
response parameters to the 20 conditional widths, before any anchor covariance is
applied --- has a Jacobian condition number of $113$: the conditional spectra"""))
reps.append(("""weakest direction is determined to $\\sigma\\simeq2.0\\times10^{-4}$. That direction""",
"""weakest direction is determined to $\\sigma\\simeq2.0\\times10^{-4}$ if every cell is
assigned a flat $1\\%$ uncertainty; with the measured anchor errors the Fisher posterior
width of the same direction is $8.5\\times10^{-5}$ (\\S\\ref{sec:posterior}). That direction"""))
for old,new in reps:
    assert s.count(old)==1, ("COUNT", s.count(old), old[:70])
    s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("ok",len(reps))
