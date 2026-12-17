import pathlib, re, json
t=pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8")
c={ "section":len(re.findall(r"\\section\{",t)), "end_document":t.count(r"\end{document}"),
    "figure_prefix":len(re.findall(r"\\begin\{figure",t)), "table_prefix":len(re.findall(r"\\begin\{table",t)),
    "equation":t.count(r"\begin{equation}") }
log=pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.log").read_text(encoding="utf-8",errors="replace")
lines=log.splitlines()
print(json.dumps(c))
print("pages", [l for l in lines if "Output written" in l][-1:])
for pat in ["undefined","??"]:
    hits=[l for l in lines if pat.lower() in l.lower()]
    print(pat,len(hits)); print("\n".join(hits[:8]))
ov=[l for l in lines if "Overfull" in l]
print("overfull",len(ov))
for l in ov: print(l)
print("bad>10", sum(1 for l in ov if re.search(r"([1-9][0-9]+)\.?[0-9]*pt",l)))
