
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
reps=[]
reps.append(("""At $m=4$ --- exactly the number of parameters --- the
geometry of the chosen cells decides everything: the best 4-cell subset reaches
$3.1\\times10^{-4}$, within a factor $1.6$ of the 20-cell result, while the median
4-cell subset reaches $2.8\\times10^{-2}$ and the worst leaves a direction
essentially unconstrained.""",
"""At $m=4$ --- exactly the number of parameters --- the
geometry of the chosen cells decides everything: the best 4-cell subset reaches
$2.58\\times10^{-4}$, within a factor $1.23$ of the 20-cell result, while the median
4-cell subset reaches $1.29\\times10^{-2}$ and the worst leaves a direction
essentially unconstrained."""))
reps.append(("(\\texttt{band\\_stability.json}). The pass count carries an ambiguity of\n$\\pm8$ slices.",
             "(\\texttt{band\\_stability.json}). The pass count carries an ambiguity of\neight slices."))
reps.append(("""In the comparison above the $Z$ obtains a \\emph{better} mass-KS gauge than the
$J/\\psi$ --- $0.066$ against $0.125$ in the OTUS run --- which invites the reading that
the $Z$ is the easier place to calibrate.""",
"""In our re-implementation of the OTUS construction the $Z$ obtains a \\emph{better}
mass-KS gauge than the $J/\\psi$ --- $0.066$ against $0.125$ --- which invites the
reading that the $Z$ is the easier place to calibrate."""))
for old,new in reps:
    assert s.count(old)==1, ("COUNT", s.count(old), old[:60])
    s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("ok",len(reps))
