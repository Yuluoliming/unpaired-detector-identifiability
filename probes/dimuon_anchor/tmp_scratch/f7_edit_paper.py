from pathlib import Path
import shutil
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
shutil.copyfile(p, "C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_round4_f7")
reps = [
    (r"and a mean-$\log^2$ difference of $-0.00038$ with interval",
     r"and a mean-$\log^2$ difference of $-0.00057$ with interval"),
    (r"continuous loss favours the family by $+0.106$",
     r"continuous loss favours the family by $+0.1095$"),
]
for old, new in reps:
    assert s.count(old) == 1, (old, s.count(old))
    s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8")
print("bytes", len(s.encode("utf-8")))
print("section", s.count(r"\section{"), "end", s.count(r"\end{document}"),
      "figure", s.count(r"\begin{figure"), "table", s.count(r"\begin{table"),
      "equation", s.count(r"\begin{equation"))
