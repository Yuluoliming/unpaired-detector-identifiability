import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
lines = raw.decode("utf-8-sig").split("\n")
i = next(k for k,l in enumerate(lines) if l.startswith("direction, not its individual components."))
add = r"""The projection is cheap to obtain if the cells are chosen well: the best four
anchor cells already come within a factor $1.6$ of the twenty-cell answer, while
the median four are two orders worse, and the floor that remains is set by the
per-anchor precision rather than by the number of cells. Which cells are measured
matters more than how many. We quantify the""".split("\n")
lines[i:i+1] = add
p.write_text("\n".join(lines), encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract extended")
