
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
reps=[]
reps.append(("""$2\\sigma$. By that criterion $30$ of the 36 slices are consistent with unity,
against $28$ inside the band.""",
"""$2\\sigma$. By that criterion $21$ of the 36 slices are consistent with unity --- the
same count as inside the band."""))
reps.append(("""about the delivered value moves the count from $13/36$ at $0.02$ through $27/36$ at
$0.04$ to $21/36$ at the delivered $0.06$ and $19/36$ at $0.08$
(\\texttt{tail\\_sweep.json}). A spread of seven slices exceeds every other
contribution combined.""",
"""about the delivered value moves the count from $20/36$ at $0.02$ through $26/36$ at
$0.04$ to $21/36$ at the delivered $0.06$ and $19/36$ at $0.08$
(\\texttt{tail\\_sweep.json}). A spread of seven slices is comparable to the
reference fluctuation's eight and larger than the truth route or the seed."""))
reps.append(("""$Z$, give $21$, $18$ and $21$ of 36 slices and a per-cell ratio scatter of $3.6\\%$ in
the median cell
(\\texttt{seed\\_scatter.json}). The seed is therefore worth $\\pm2$ slices:
comparable to the reference fluctuation's $\\pm8$ and larger than
the $5.5\\%$ tail systematic.""",
"""$Z$, give $21$, $18$ and $21$ of 36 slices, a spread of three
(\\texttt{seed\\_scatter.json}). The seed is therefore worth three slices:
comparable to the truth-route spread of three and smaller than the reference
fluctuation's eight."""))
reps.append(("""closure is stable at the percent level. The pass count moves by seventeen slices, the
mean ratio changes sign across legitimate choices, and the median ratio spans five
points.""",
"""closure is stable at the percent level. The pass count moves by seven slices across
the tail budget alone, the mean ratio changes sign across legitimate choices, and the
median ratio ranges from $0.859$ to $1.013$ across the arms."""))
reps.append(("""same reference-and-ensemble ambiguity already quantified --- the shift is eight and
four slices respectively, inside the $\\pm8$ band of \\S\\ref{sec:heldout} --- and the""",
"""same reference-and-ensemble ambiguity already quantified --- the shift is zero and two
slices respectively, small against the seven-slice tail spread of \\S\\ref{sec:heldout}
--- and the"""))
reps.append(("""And the cell count, already carrying $\\pm8$ slices from the reference
fluctuation and $\\pm6$ from the truth route, is not a measurement of model quality""",
"""And the cell count, already carrying seven slices from the tail budget and three from
the truth route, is not a measurement of model quality"""))
for old,new in reps:
    assert s.count(old)==1, ("COUNT", s.count(old), old[:70])
    s=s.replace(old,new)
open(p,"w",encoding="utf-8").write(s)
print("ok",len(reps))
