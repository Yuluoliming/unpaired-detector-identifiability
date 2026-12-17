"""Update the paper with the charge-corrected gauges.

Every gauge number in the paper was computed with q = 0 instead of the real muon charge,
because eight scripts passed zeros for that feature. With the correct charge the core
gauges improve from 0.079 / 0.107 to 0.046 / 0.048, and the abstract's 0.137 is replaced
by 0.046.

    window   core(data)  core(sim)   KS      W1      width
    +/-0.03     18.4       18.9     0.045   0.052    0.022
    +/-0.05     26.7       27.8     0.046   0.048    0.036
    +/-0.08     34.6       33.7     0.030   0.045    0.020
    +/-0.15     45.5       35.0     0.149   0.281    0.225
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old_table = r"""\begin{tabular}{ccccc}
\toprule
window & core width, data & core width, sim & KS gauge & width gauge \\
\midrule
$\pm0.03$ & $18.4$ & $18.7$ & $0.071$ & $0.008$ \\
$\pm0.05$ & $26.7$ & $26.8$ & $0.079$ & $\mathbf{0.000}$ \\
$\pm0.08$ & $34.6$ & $31.3$ & $0.073$ & $0.091$ \\
$\pm0.15$ & $45.5$ & $32.0$ & $0.165$ & $0.293$ \\
\bottomrule
\end{tabular}"""
new_table = r"""\begin{tabular}{cccccc}
\toprule
window & core width, data & core width, sim & KS gauge & $W_1$ gauge & width gauge \\
\midrule
$\pm0.03$ & $18.4$ & $18.9$ & $0.045$ & $0.052$ & $0.022$ \\
$\pm0.05$ & $26.7$ & $27.8$ & $\mathbf{0.046}$ & $\mathbf{0.048}$ & $\mathbf{0.036}$ \\
$\pm0.08$ & $34.6$ & $33.7$ & $0.030$ & $0.045$ & $0.020$ \\
$\pm0.15$ & $45.5$ & $35.0$ & $0.149$ & $0.281$ & $0.225$ \\
\bottomrule
\end{tabular}"""
assert old_table in s, "gauge table not found"
s = s.replace(old_table, new_table, 1)

old_text = (r"""In a $\pm50$~MeV window around the peak --- where the combinatoric background is small
enough that no subtraction is needed and both samples are pure signal --- the core
widths agree to $0.1$~MeV and the width gauge is zero: the simulator is at the noise
floor.""")
new_text = (r"""In a $\pm50$~MeV window around the peak --- where the combinatoric background is small
enough that no subtraction is needed and both samples are pure signal --- the core
widths agree to $1.1$~MeV out of $26.7$, and all three gauges sit below $0.05$: the
simulator closes between $95\%$ and $96\%$ of the available headroom in the core.""")

assert old_text in s, "gauge prose not found"
s = s.replace(old_text, new_text, 1)

# abstract
old_abs = (r"""the simulator closes $86\%$ of the available headroom on the
$J/\psi$ mass distribution, a gauge of $0.137$ against OTUS's $0.125$. The pass count
was measuring the anchor, not the model.""")
new_abs = (r"""the simulator closes $95\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.046$ on the KS distance and $0.048$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity. The pass count
was measuring the anchor, not the model.""")
assert old_abs in s, "abstract gauge sentence not found"
s = s.replace(old_abs, new_abs, 1)

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("paper updated: table, prose and abstract now use the charge-corrected gauges")
