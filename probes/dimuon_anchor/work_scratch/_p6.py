
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
reps=[]
reps.append(("the delivered simulator's peak is $3.2$~MeV low and its FWHM is $28\\%$ wider",
             "the delivered simulator's peak is $3.8$~MeV low and its FWHM is $13.9\\%$ wider"))
reps.append(("loose angular cap ($\\texttt{sig\\_hi} = 0.35$) & $21/36$ & $+27.8\\%$ \\\\",
             "loose angular cap ($\\texttt{sig\\_hi} = 0.35$) & $28/36$ & $+27.8\\%$ \\\\"))
reps.append(("""The tight cap improves the global shape by seventeen percentage points and the peak
position by $2.6$~MeV, and costs seven closure slices. Neither metric arbitrates, which is
this paper's own thesis about the closure --- so the choice was made on a third: the
Wasserstein gauge, which removes the reference fluctuation. There the loose-cap model
scores $2.04$, meaning its mass distribution is twice as far from the data as applying no
correction at all, against $0.30$ for the tight cap
(\\texttt{checkpoint\\_gauge\\_compare.json}).""",
"""The tight cap improves the global shape by fourteen percentage points and costs seven
closure slices. Neither metric arbitrates, which is this paper's own thesis about the
closure --- so the choice was made on a third: the Wasserstein gauge, which removes the
reference fluctuation. In the $\\pm150$~MeV window the loose-cap model scores $2.04$,
meaning its mass distribution is twice as far from the data as applying no correction at
all, against $0.357$ for the tight cap without the mean bound and $0.295$ for the
delivered tight-plus-mean model (\\texttt{checkpoint\\_gauge\\_compare.json})."""))
reps.append(("""shift of $-5.5$~MeV and a $68\\%$ band of $[-40,+34]$~MeV --- the core, reproduced. But""",
"""shift of $-6.05$~MeV and a $68\\%$ band of $[-38.2,+26.8]$~MeV --- the core, reproduced. But"""))
reps.append(("""uncalibrated in the tails, where $5\\%$ of pairs are displaced by
hundreds of MeV.""",
"""uncalibrated in the tails, where $0.9\\%$ of pairs land beyond $\\pm150$~MeV and the
worst is displaced by $0.6$~GeV."""))
reps.append(("$\\sigma_{\\rm hi}=(0.06,0.6,0.6)$; correlations as $0.9\\tanh(\\cdot)$; the component",
             "$\\sigma_{\\rm hi}=(0.06,0.01,0.01)$; correlations as $0.9\\tanh(\\cdot)$; the component"))
reps.append(("""is measurable rather than mysterious: the inclusive Pythia prior has a median pair
$p_T$ of $1.4$~GeV against $25.6$~GeV in the data, a factor $18$.""",
"""is measurable rather than mysterious: the inclusive Pythia prior has a median pair
$p_T$ of $2.05$~GeV against $26.08$~GeV in the data, a factor $12.7$."""))
reps.append(("""this stream is much harder ($\\mathrm{median}\\ p_T=25.6$~GeV for the pair,
$S/B=3.8$) than the inclusive Pythia prior (2.1~GeV)""",
"""this stream is much harder ($\\mathrm{median}\\ p_T=26.08$~GeV for the pair,
$S/B=3.8$) than the inclusive Pythia prior (2.05~GeV)"""))
for old,new in reps:
    assert s.count(old)==1, ("COUNT", s.count(old), old[:70])
    s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("ok",len(reps))
