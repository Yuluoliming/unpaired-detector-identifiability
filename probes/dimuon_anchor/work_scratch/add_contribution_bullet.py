"""Two additions to the contribution list.

1. The uncertainty sentence lists +/-8 (reference), +/-6 (truth route) and +/-4 (seed)
   but omits the +/-7 tail budget, which is the single largest term. An incomplete
   budget in the contribution list is the kind of omission a reviewer catches.

2. The paper now delivers something the earlier draft did not: a metric that survives
   the analysis choices (the floor/identity gauge), a comparison against an independent
   implementation, and a simulator with a stated domain, a selftest and measured limits.
   That belongs in the contribution list, not only in the abstract.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = r"""The headline count therefore carries
$\pm8$ slices from reference fluctuations, $\pm6$ from the truth route and $\pm4$
from the seed.
\end{enumerate}"""
new = r"""The headline count therefore carries
$\pm8$ slices from reference fluctuations, $\pm7$ from the tail budget, $\pm6$ from the
truth route and $\pm4$ from the seed --- a quadrature sum of $\pm13$ out of $36$.

\item \textbf{What survives as a measurement.} Scoring in units of a measured noise floor
and a measured identity baseline removes the reference fluctuation from the comparison
and yields a stable number: the response closes $93\%$ of the available headroom on the
$J/\psi$ core mass distribution, a gauge of $0.061$, against $0.125$ reported by an
independent implementation on the same quantity (\S\ref{sec:gauge}). What ships is a
$20{,}559$-parameter simulator with an enforced kinematic domain, a selftest, and two
measured limits stated rather than hidden: $5.3\%$ of pairs land beyond $\pm150$~MeV, and
the global peak is $28\%$ wider in FWHM than the data's.
\end{enumerate}"""
assert old in s, "contribution list ending not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("contribution list: tail term added, fourth bullet added")
