"""Final gauge numbers after fixing both input-feature bugs.

    window   core(data)  core(sim)   KS      W1      width
    +/-0.03     18.4       18.9     0.050   0.060    0.020
    +/-0.05     26.7       27.6     0.061   0.067    0.031
    +/-0.08     34.6       33.5     0.050   0.080    0.028
    +/-0.15     45.5       34.7     0.140   0.294    0.234

Two bugs had corrupted every earlier gauge: q was passed as zero, and log(pt) was
divided by five before a model that divides by five internally. The simulator itself
(FastSimulator) was correct throughout; only the analysis scripts were wrong.
"""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old_table = r"""$\pm0.03$ & $18.4$ & $18.9$ & $0.045$ & $0.052$ & $0.022$ \\
$\pm0.05$ & $26.7$ & $27.8$ & $\mathbf{0.046}$ & $\mathbf{0.048}$ & $\mathbf{0.036}$ \\
$\pm0.08$ & $34.6$ & $33.7$ & $0.030$ & $0.045$ & $0.020$ \\
$\pm0.15$ & $45.5$ & $35.0$ & $0.149$ & $0.281$ & $0.225$ \\"""
new_table = r"""$\pm0.03$ & $18.4$ & $18.9$ & $0.050$ & $0.060$ & $0.020$ \\
$\pm0.05$ & $26.7$ & $27.6$ & $\mathbf{0.061}$ & $\mathbf{0.067}$ & $\mathbf{0.031}$ \\
$\pm0.08$ & $34.6$ & $33.5$ & $0.050$ & $0.080$ & $0.028$ \\
$\pm0.15$ & $45.5$ & $34.7$ & $0.140$ & $0.294$ & $0.234$ \\"""
assert old_table in s, "table rows not found"
s = s.replace(old_table, new_table, 1)

s = s.replace(
    r"""widths agree to $1.1$~MeV out of $26.7$, and all three gauges sit below $0.05$: the
simulator closes between $95\%$ and $96\%$ of the available headroom in the core.""",
    r"""widths agree to $0.9$~MeV out of $26.7$, and all three gauges sit below $0.07$: the
simulator closes between $93\%$ and $94\%$ of the available headroom in the core.""")

s = s.replace(
    r"""the simulator closes $95\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.046$ on the KS distance and $0.048$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity.""",
    r"""the simulator closes $93\%$ of the available headroom on the
$J/\psi$ core mass distribution --- gauges of $0.061$ on the KS distance and $0.067$ on
the Wasserstein distance --- against OTUS's $0.125$ on the same quantity.""")

p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("paper updated with the final gauges")
