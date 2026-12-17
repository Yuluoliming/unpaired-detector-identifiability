
import pathlib
p=pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/work_scratch/insert_scaling.py")
s=p.read_text(encoding="utf-8")
reps=[
(r"$3.1\times10^{-4}$, within a factor $1.6$ of the 20-cell result",
 r"$2.58\times10^{-4}$, within a factor $1.23$ of the 20-cell result"),
(r"$2.8\times10^{-2}$", r"$1.29\times10^{-2}$"),
(r"there is a floor at $2.0\times10^{-4}$ set by the $1\%$ anchor",
 r"there is a floor at $2.1\times10^{-4}$ set by the measured anchor"),
(r"already within a factor $1.6$ of the twenty-cell result",
 r"already within a factor $1.23$ of the twenty-cell result"),
]
for a,b in reps:
    assert s.count(a)==1,(a,s.count(a))
    s=s.replace(a,b)
s="# historical one-shot insertion script; numbers kept in sync with paper/main.tex as of 2026-10-28\n"+s
p.write_text(s,encoding="utf-8")
print("ok")
