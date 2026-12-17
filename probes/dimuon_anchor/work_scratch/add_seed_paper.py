import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = r"""By that criterion $28$ of the 36 slices are consistent with unity,
against $22$ inside the band. The band is an acceptance criterion; the $2\sigma$
count is the measured statement. Neither is precise: the slices share the tail
systematic and so move together."""
new = r"""By that criterion $28$ of the 36 slices are consistent with unity,
against $22$ inside the band. The band is an acceptance criterion; the $2\sigma$
count is the measured statement. Neither is precise: the slices share the tail
systematic and so move together.

The training seed is the one contribution that was not propagated at first and now
is. Three seeds, identical in every other respect, give $22$, $19$ and $20$ of 36
slices and a per-cell ratio scatter of $3.0\%$ in the median cell, with one cell
moving by $74\%$ (\texttt{seed\_scatter.json}). The seed is therefore worth about
$\pm1.5$ slices: smaller than the reference fluctuation's $\pm8$ and smaller than
the $5.5\%$ tail systematic, but not zero, and it is now part of the budget rather
than an assumption."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("seed scatter added to the uncertainty paragraph")
