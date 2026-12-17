import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = r"""What is identified is therefore a
projection of the response onto the mass direction, not its individual components."""
new = r"""What is identified is therefore a
projection of the response onto the mass direction, not its individual components.
The projection is cheap to obtain if the cells are chosen well: the best four
anchor cells already come within a factor $1.6$ of the twenty-cell answer, while
the median four are two orders worse, and the floor that remains is set by the
per-anchor precision rather than by the number of cells. Which cells are measured
matters more than how many."""
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
print("abstract extended with the scaling result")
