
import io
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md"
lines=io.open(p,encoding="utf-8").read().split("\n")
marks={"> | benchmark, 2x2 estimators","> | pseudo-anchor width","> | Fisher labels","> | J/psi-Z matched pT","> | 40-seed closure","| Z position-only arm","| Fisher information","| full-chain injection","| high-pT width constraint"}
n=0
for i,l in enumerate(lines):
    for m in marks:
        if l.startswith(m) and "superseded 2026-11-04" not in l:
            lines[i]=l.rstrip()+" superseded 2026-11-04 (see the third-round table above). |"
            n+=1
            break
io.open(p,"w",encoding="utf-8",newline="\n").write("\n".join(lines))
print("marked",n)
