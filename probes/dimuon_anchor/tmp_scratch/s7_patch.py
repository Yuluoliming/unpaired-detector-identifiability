
from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
s=p.read_text(encoding='utf-8')
reps=[
("direction is azimuthal smearing and is determined about four hundred times\nworse than its best",
 "direction is azimuthal smearing and is determined about 2300 times\nworse than its best"),
("cells are measured, not by how many: the best four anchors reach within a factor\n$1.23$ of the twenty-cell answer while the median four are about sixty times\nworse, and the floor is the per-anchor precision.",
 "cells are measured, not by how many: the best four anchors reach within a factor\n$1.13$ of the 19-cell floor while the median four are about fifty times\nworse, and the floor is the per-anchor precision."),
("expensive if they are not: the best four anchor cells come within a factor 1.23\nof the twenty-cell answer, the median four are about sixty times worse, and the",
 "expensive if they are not: the best four anchor cells come within a factor\n1.13 of the 19-cell floor, the median four are about fifty times worse, and the"),
("with one direction about four\nhundred times less well determined than the best in units of the reference",
 "with one direction about 2300\ntimes less well determined than the best in units of the reference"),
]
for old,new in reps:
    assert s.count(old)==1, (old[:50], s.count(old))
    s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8',newline='\n')
print('ok')
