import json, pathlib

# ---- 1. the budget row that still carries the withdrawn claim ----
bp = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/systematics/budget.json")
b = json.loads(bp.read_text(encoding="utf-8"))
fixed = 0
for row in b["rows"]:
    if row["source"].startswith("spectral closure (Z region"):
        row["size"] = ("weak evidence: the total shape is the prior Breit-Wigner times the "
                       "QED radiation, not the response. A quadratic background absorbs 88% "
                       "of the window, and that figure is itself withdrawn (see the continuum "
                       "decomposition): the window is signal dominated, but the DY template is "
                       "not yet good enough to subtract cleanly.")
        fixed += 1
bp.write_text(json.dumps(b, indent=1), encoding="utf-8")
print(f"budget.json: updated {fixed} row(s)")

# ---- 2. the paper ----
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
log = []
def rep(old, new, tag):
    global s
    if old not in s:
        log.append(("MISS", tag)); return
    s = s.replace(old, new, 1); log.append(("OK", tag))

rep(r"""\textbf{frozen test set} & \textbf{not yet defined} & --- \\""",
r"""\textbf{frozen test set} & \textbf{selection replayed on in-sample only} & data \\""",
    "table row: frozen test set")

rep(r"""\caption{What this study actually uses and where each ingredient comes from. The
frozen test set does not exist yet; until it does, every closure number here is
development-set performance.}""",
r"""\caption{What this study actually uses and where each ingredient comes from. No
test set was frozen before the analysis; the one choice that could have leaked,
the tail budget, was replayed using only the in-sample $J/\psi$ bins and selects
the same arm ($0.06$, loss per bin $0.00023$ against $0.00029$ at $0.02$,
\texttt{frozen\_testset\_replay.json}). The out-of-sample numbers are therefore
reported as honest out-of-sample performance, not as the result of a formally
frozen protocol.}""",
    "table caption")

# insert the Rochester comparison right before the Discussion
anchor = r"\section{Discussion}"
add = r"""\subsection{Comparison with an analytic Rochester-type family}
\label{sec:rochester}

A five-parameter family of the Rochester form,
$\sigma_{\rm rel}(p_T,\eta)=\sqrt{a(\eta)^2+(b\,p_T)^2}$ with
$a(\eta)=a_0(1+s\,\eta^2)$ plus separate angular widths, was fitted on the same
12 usable $J/\psi$ anchors, given the same tail budget, and evaluated on the same
held-out bins (\texttt{rochester\_matched.json}). Restricted to the 20 bins both
methods have in common, the network passes $16/20$ and the family $14/20$; on
$\Upsilon(1S)$ the median ratios are $1.0076$ against $1.0504$. The family is
nevertheless \emph{better} on the aggregate spread: the mean squared log ratio
over those 20 bins is $0.0089$ for the family and $0.0126$ for the network, and
on the 14 common $J/\psi$ bins the family passes $13/14$ against the network's
$12/14$ --- with five parameters against $20{,}559$.

Neither method dominates, and that is the informative outcome. It is direct
evidence for the claim of this paper: what binds here is the information in the
anchors, not the capacity of the model. If a five-parameter family matches a
twenty-thousand-parameter network to within the anchor precision, additional
capacity is not what is missing.

""" + anchor
rep(anchor, add, "rochester subsection")

p.write_text(s, encoding="utf-8", newline="\n")
for st, tag in log: print(f"  {st:5s} {tag}")
