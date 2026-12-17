import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
if r"\label{sec:unident}" not in s:
    s = s.replace(r"\subsection{What is not identifiable}",
                  r"\subsection{What is not identifiable}" + "\n" + r"\label{sec:unident}", 1)
p.write_text(s, encoding="utf-8", newline="\n")
s2 = p.read_text(encoding="utf-8")
print("labels present:", [k for k in ("sec:anchoring", "sec:model", "sec:unident") if r"\label{"+k+"}" in s2])
