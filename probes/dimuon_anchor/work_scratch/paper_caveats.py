import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
log=[]
def rep(old,new,tag):
    global s
    if old not in s: log.append(("MISS",tag)); return
    s = s.replace(old,new,1); log.append(("OK",tag))

CAVEAT = (r"This comparison was computed with the superseded inverse boost "
          r"(\S\ref{sec:boostfix}) and is not yet re-derived; no number from it is "
          r"quoted here.")

rep(r"""29/36 to 27/36 and every median ratio moves up by about 4\% (1.023$\to$1.062,
1.009$\to$1.040, 1.004$\to$1.032; \texttt{z\_scale\_anchor\_test.json}). The Z
position bins themselves are fitted well, to 2--8~MeV; the damage is to the
shared low-mass scale, because the Z peak sits $0.42\%$ below the PDG mass""",
r"""the closure degrades and every median ratio moves up by a few percent. """ + CAVEAT + r"""
The Z position bins themselves are fitted well, to 2--8~MeV; the damage is to the
shared low-mass scale, because the Z peak sits $0.42\%$ below the PDG mass""",
    "Z scale anchor")

rep(r"""Trained on the unweighted prior the closure
collapses to 1/36; with acceptance reweighting it recovers to 28/36, at parity
with the data-derived truth (29/36). We therefore quote the reweighted variant
only as a demonstration, and state explicitly that its truth is no longer purely
generator level.""",
r"""Trained on the unweighted prior the closure collapses; with acceptance
reweighting it recovers to a level comparable with the data-derived truth. """ + CAVEAT + r"""
We therefore quote the reweighted variant only as a demonstration, and state
explicitly that its truth is no longer purely generator level.""",
    "prior_rw arm")

rep(r"""tail cannot simply be dropped either: retraining with $f_{\rm tail}=0$ and
nothing else changed gives $23/36$ slices inside 10\%, against $29/36$ at
$0.06$, and collapses one slice to a ratio of $0.248$
(\texttt{v9\_ftail00/hist\_validation.json}). The reason both statements hold is""",
r"""tail cannot simply be dropped either: retraining with $f_{\rm tail}=0$ and
nothing else changed loses several slices of closure, and in one slice the
predicted width falls to a quarter of the measured one. """ + CAVEAT + r"""
The reason both statements hold is""",
    "tail arm")

rep(r"""reweighted in pair $p_T$ to the data. That arm closes $28/36$ slices, against
$29/36$ for the delivered arm (\texttt{v8c\_prior\_rw/hist\_validation.json}).

The counts agree; the \emph{failure patterns} do not. The generator-truth arm""",
r"""reweighted in pair $p_T$ to the data. That arm closes a comparable number of
slices to the delivered arm. """ + CAVEAT + r"""

The \emph{failure patterns} of the two arms differ. The generator-truth arm""",
    "indep arm counts")

rep(r"""lowered to 0.02 makes every slice wider (24/36) because the optimiser compensates
in the core. The delivered model uses 0.06, which closes 29/36; the sensitivity
of $\sigma_m$ to the whole tail prior range is $\pm5.5\%$, i.e. 55\% of the 10\%
tolerance.""",
r"""lowered makes every slice wider because the optimiser compensates in the core.
The delivered model uses 0.06; the sensitivity of $\sigma_m$ to the whole tail
prior range is $\pm5.5\%$, i.e. 55\% of the 10\% tolerance. """ + CAVEAT,
    "tail sensitivity")

p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
for st,tag in log: print(f"  {st:5s} {tag}")
