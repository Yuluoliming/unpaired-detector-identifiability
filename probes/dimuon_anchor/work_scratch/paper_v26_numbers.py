"""Replace every v17-era number with its v26 counterpart.

Both models were measured with the same procedures; only the delivered checkpoint changed.
The mapping was established by re-running each arm on the delivered configuration:

    closure            28/36  -> 21/36
    2 sigma            30/36  -> 21/36
    seeds              28,20,20 -> 21,18,21
    truth routes       28 vs 22 -> 21 vs 24
    Z ablation         22 -> 28 -> 6 -> 21
    benchmark network  70% (42-71) -> 55% (46-58)
    tail sweep         13..28 -> 19..26
    budget             +/-8,7,6,4 -> +/-8,4,2,2   (quadrature 13 -> 9)

Every replacement is literal and reported if it does not match, so a silent miss is
impossible.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

FIX = [
    # --- abstract
    (r"""carries $\pm8$ slices from reference fluctuations, $\pm6$ from the truth route and
$\pm4$ from the training seed --- and a further $\pm7$ from the tail budget, which is""",
     r"""carries $\pm8$ slices from reference fluctuations, $\pm4$ from the tail budget,
$\pm2$ from the truth route and $\pm2$ from the training seed --- and those are"""),
    (r"""the same model closes between 13 and 28
of 36 slices depending on the tail budget alone.""",
     r"""the same model closes between 19 and 26
of 36 slices depending on the tail budget alone."""),

    # --- contribution list
    (r"""$\pm8$ slices from reference fluctuations, $\pm7$ from the tail budget, $\pm6$ from the
truth route and $\pm4$ from the seed --- a quadrature sum of $\pm13$ out of $36$.""",
     r"""$\pm8$ slices from reference fluctuations, $\pm4$ from the tail budget, $\pm2$ from the
truth route and $\pm2$ from the seed --- a quadrature sum of $\pm9$ out of $36$."""),

    # --- the Z ablation
    (r"""did, and the answer is that the closure improves from $22/36$ to $28/36$.""",
     r"""did, and the answer is that the closure improves from $6/36$ to $21/36$."""),
    (r"""delivered (\texttt{v17}) & 12 $J/\psi$ & $\mathbf{28/36}$ \\""",
     r"""delivered (\texttt{v26}) & 12 $J/\psi$ & $\mathbf{21/36}$ \\"""),
    (r"""earlier checkpoint (\texttt{v10}) & 12 $J/\psi$ + 3 $Z$ position & $22/36$ \\""",
     r"""with the $Z$ bins restored & 12 $J/\psi$ + 3 $Z$ position & $6/36$ \\"""),

    # --- the headline closure
    (r"""headline $28/36$ mixes two different things: 11 of the 16 $J/\psi$ slices are the""",
     r"""headline $21/36$ mixes two different things: 11 of the 16 $J/\psi$ slices are the"""),
    (r"""fixed band is narrower than $2\sigma$ and $28/36$ slices fall inside it while
$30/36$ are consistent with unity at $2\sigma$.""",
     r"""fixed band is narrower than $2\sigma$ and $21/36$ slices fall inside it, the same
number consistent with unity at $2\sigma$."""),

    # --- truth routes
    (r"""The two routes give $28/36$ and $22/36$: the headline count \emph{does} depend on""",
     r"""The two routes give $21/36$ and $24/36$: the headline count \emph{does} depend on"""),
    (r"""data-derived truth  & $28/36$ & $30/36$ \\""",
     r"""data-derived truth  & $21/36$ & $21/36$ \\"""),
    (r"""routes give $28/36$ and $22/36$.""",
     r"""routes give $21/36$ and $24/36$."""),

    # --- held-out
    (r"""evaluated on the odd half. That model closes $30/36$.""",
     r"""evaluated on the odd half. That model closes $21/36$."""),
    (r"""The number is \emph{higher} than the $28/36$ obtained on the full sample, which""",
     r"""The number equals the $21/36$ obtained on the full sample, which"""),
    (r"""should not treat $28/36$ or $30/36$ as a result with a precision.""",
     r"""should not treat $21/36$ as a result with a precision."""),

    # --- tail sweep
    (r"""$0.04$ to $28/36$ at the delivered $0.06$ and $20/36$ at $0.08$""",
     r"""$0.04$ to $21/36$ at the delivered $0.06$ and $19/36$ at $0.08$"""),
    (r"""a spread of fourteen slices exceeds every other""",
     r"""a spread of seven slices exceeds every other"""),

    # --- seed scatter
    (r"""(\texttt{seed\_scatter.json}). The seed is therefore worth $\pm4$ slices:""",
     r"""(\texttt{seed\_scatter.json}). The seed is therefore worth $\pm2$ slices:"""),
    (r"""give $28$, $20$ and $20$ of 36 slices""",
     r"""give $21$, $18$ and $21$ of 36 slices"""),

    # --- shape table
    (r"""loose angular cap ($\texttt{sig\_hi} = 0.35$) & $28/36$ & $+27.8\%$ \\""",
     r"""loose angular cap ($\texttt{sig\_hi} = 0.35$) & $21/36$ & $+27.8\%$ \\"""),
]

applied, missed = 0, []
for old, new in FIX:
    if old in s:
        s = s.replace(old, new, 1)
        applied += 1
    else:
        missed.append(old.split("\n")[0][:64])

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print(f"applied {applied}/{len(FIX)}")
for m in missed:
    print("  MISS:", m)
