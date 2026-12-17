import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
if r"\subsection{Anchoring on measured resonance widths}" in s and "sec:anchoring" not in s.split("sec:anchoring")[0][-200:]:
    s = s.replace(r"\subsection{Anchoring on measured resonance widths}",
                  r"\subsection{Anchoring on measured resonance widths}" + "\n" + r"\label{sec:anchoring}", 1)
if r"\subsection{A neural conditional density for the response}" in s:
    s = s.replace(r"\subsection{A neural conditional density for the response}",
                  r"\subsection{A neural conditional density for the response}" + "\n" + r"\label{sec:model}", 1)
if r"\subsection{What is not identifiable}" in s and "sec:unident" not in s:
    s = s.replace(r"\subsection{What is not identifiable}",
                  r"\subsection{What is not identifiable}" + "\n" + r"\label{sec:unident}", 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("labels added")
