import hashlib,re
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex","C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf"]:
    b=open(p,"rb").read(); print(p, len(b), hashlib.sha256(b).hexdigest())
t=open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8").read()
for name,pat in [("section",r"\section{"),("figure",r"\begin{figure"),("table",r"\begin{table"),("equation",r"\begin{equation"),("bibitem",r"\bibitem"),("enddoc",r"\end{document}")]:
    print(name,t.count(pat))
