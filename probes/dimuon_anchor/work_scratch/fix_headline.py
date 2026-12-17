import pathlib, json
io = json.loads(pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/closure_in_out_of_sample.json").read_text(encoding="utf-8"))
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
log = []
def rep(old, new, tag):
    global s
    if old not in s: log.append(("MISS", tag)); return
    s = s.replace(old, new, 1); log.append(("OK", tag))

# closure table: add the honest split
rep(r"""\midrule
total & 36 & 29 & --- & \\
\bottomrule""",
r"""\midrule
\emph{in-sample} (12 fitted $J/\psi$ bins) & 12 & 11 & --- & 12 of 16 $J/\psi$ \\
\emph{out-of-sample} & 24 & 18 & --- & $\psi(2S)$ and $\Upsilon(1S)$ plus 4 $J/\psi$ \\
\midrule
total & 36 & 29 & --- & --- \\
\bottomrule""",
    "table split")

# caption: state the split is what matters
rep(r"\caption{Per-slice mass-resolution closure of the delivered simulator.}",
    r"""\caption{Per-slice mass-resolution closure. The headline $29/36$ mixes two
different things: 12 of the 16 $J/\psi$ slices are the ones the response was
\emph{fitted} on, so they cannot count as validation. Of the 24 genuinely
out-of-sample slices --- 4 unused $J/\psi$ cells, all of $\psi(2S)$ and all of
$\Upsilon(1S)$ --- 18 close within 10\%. That is the number this work should be
judged on.}""",
    "table caption")

# the four-goals block
rep(r"""$1.004$ (7/10 slices inside 10\%) and $\psi(2S)$ at $1.009$ (9/10). Peak positions
agree with the data to $0.0006$, $0.0018$ and $0.0075$ percentage points for
$J/\psi$, $\psi(2S)$ and the held-out $\Upsilon(1S)$.""",
r"""$1.004$ (7/10 slices inside 10\%) and $\psi(2S)$ at $1.009$ (9/10). Of the 24
\emph{out-of-sample} slices, 18 close within 10\%; the 12 in-sample $J/\psi$
slices are reported separately because they are fits, not validation. Peak
positions agree with the data to $0.0006$, $0.0018$ and $0.0075$ percentage
points for $J/\psi$, $\psi(2S)$ and the held-out $\Upsilon(1S)$. What this
establishes is an \emph{effective mass-direction} response: a binomial test on
two mass peaks cannot separate momentum resolution from angular resolution, and
the discriminating test that would is set out in the next stage.""",
    "goals block item 3")

p.write_text(s, encoding="utf-8", newline="\n")
for st, tag in log: print(f"  {st:5s} {tag}")
