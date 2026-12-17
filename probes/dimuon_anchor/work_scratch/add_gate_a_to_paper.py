"""Add the gate-A failure to the paper and fix a duplicated number.

Gate A asked whether the simulator is systematically narrow, on the evidence that
every arm's median ratio is below 1. It is not: the per-arm MEAN deficit ranges from
-9.9% to +4.1%, a 14-point span, five times a single arm's standard error. The median
is below 1 only because the ratio distribution is left-skewed.

That makes the paper's thesis sharper rather than weaker: no summary statistic of the
closure is stable at the percent level, so the closure cannot state the simulator's
accuracy, and what remains is the identifiability analysis and the instrument's own
bias.

Also fixes line 883, which read "28 of the 36 slices are consistent with unity,
against 28 inside the band".
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    (r"""By that criterion $28$ of the 36 slices are consistent with unity,
against $28$ inside the band.""",
     r"""By that criterion $30$ of the 36 slices are consistent with unity,
against $28$ inside the band."""),

    (r"""What can be quoted with meaning is the per-slice ratio and its uncertainty. The""",
     r"""\paragraph{Not even the sign of the deficit is stable.} Every arm above has a
median ratio below unity, which suggests a systematically narrow simulator. Measuring
the per-arm \emph{mean} deviation instead of the median destroys that reading: the
means run from $-9.9\%$ to $+4.1\%$ across the eight arms --- the delivered model,
two seeds, both truth routes, both held-out arms and two tail budgets --- a span of
fourteen percentage points and five times a single arm's standard error
(\texttt{gate\_a\_verdict.json}). The medians sit below one because the ratio
distribution is left-skewed, not because the response is systematically low.

The consequence is stated rather than softened: \emph{no} summary statistic of this
closure is stable at the percent level. The pass count moves by seventeen slices, the
mean ratio changes sign across legitimate choices, and the median ratio spans five
points. The closure therefore cannot be used to state the simulator's accuracy. What
this work can state is what does not depend on the closure being precise: the
identifiability analysis of \S\ref{sec:boundary}, the instrument bias measured in
\S\ref{sec:instrument}, and the $Z$ ablation of \S\ref{sec:zablation}.

What can be quoted with meaning is the per-slice ratio and its uncertainty. The"""),
]

applied = 0
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        print("  MISS:", old.split("\n")[0][:70])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)} gate-A edits")
