import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith("is. Three seeds, identical in every other respect"))
new = r"""is. Three seeds, identical in every other respect, give $22$, $20$ and $20$ of 36
slices and a per-cell ratio scatter of $4.1\%$ in the median cell
(\texttt{seed\_scatter.json}). The seed is therefore worth about $\pm1$ slice:
smaller than the reference fluctuation's $\pm8$ and smaller than
the $5.5\%$ tail systematic, but not zero, and it is now part of the budget rather
than an assumption.""".split("\n")
lines[i:i+6] = new
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("seed paragraph replaced")
