"""Put the gauge in the abstract: the metric that survives the analysis choices."""
import pathlib

p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes()
bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")

old = (r"""Nor is any other summary of the
closure stable: the mean width deviation changes sign across legitimate analysis
choices, running from $-9.9\%$ to $+4.1\%$, so the closure cannot state the
simulator's accuracy in either direction. What is stable is the peak position, which
agrees with the data to $0.0006$--$0.0075$ percentage points and does not depend on the
tail model.""")

new = (r"""Nor is any other summary of the
closure stable: the mean width deviation changes sign across legitimate analysis
choices, running from $-9.9\%$ to $+4.1\%$, so the closure cannot state the
simulator's accuracy in either direction.

Scored instead in units of a measured noise floor and a measured identity baseline
--- the construction used by the OTUS study, where the reference fluctuation is common
to both and cancels --- the simulator closes $86\%$ of the available headroom on the
$J/\psi$ mass distribution, a gauge of $0.137$ against OTUS's $0.125$. The pass count
was measuring the anchor, not the model.""")

assert old in s, "abstract paragraph not found"
s = s.replace(old, new, 1)
p.write_bytes((("\ufeff" if bom else "") + s).encode("utf-8"))
print("abstract now reports the gauge")
