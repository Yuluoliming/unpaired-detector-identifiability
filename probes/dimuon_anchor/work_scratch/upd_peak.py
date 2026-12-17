import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
s = p.read_text(encoding="utf-8")
subs = [
 ("and its momentum scale to $0.005$\npercentage points.",
  "and its momentum scale to $0.008$\npercentage points in all three regions ($0.0006$, $0.0018$ and $0.0075$)."),
 ("J/\\psi 0.034 pp、ψ(2S) 0.031 pp", "J/\\psi 0.034 pp、ψ(2S) 0.031 pp"),
]
for old, new in subs:
    if old not in s:
        print("MISS:", old[:50].replace("\n"," "))
    s = s.replace(old, new)
# also update the Results sentence that quotes the scale
s = s.replace("and the momentum scale to $0.005$ percentage points. The relative resolution",
              "and the momentum scale to $0.008$ percentage points. The relative resolution")
p.write_text(s, encoding="utf-8", newline="\n")
print("peak-position numbers updated; remaining '0.005' count:", s.count("0.005"))
