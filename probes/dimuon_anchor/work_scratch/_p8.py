
p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/tables/budget.tex"
s=open(p,encoding="utf-8").read()
old="mass independence of sigma\\_m/mu & 13\\% spread & measured \\\\"
new="mass independence of sigma\\_m/mu & \\textbf{withdrawn}: factor 1.82 across 3.1--91.2 GeV; per-$|\\eta|$ factor 2.03 (fixed-width) & \\textbf{not established} \\\\"
assert s.count(old)==1, s.count(old)
s=s.replace(old,new)
old2="\\multicolumn{3}{l}{8 of 11 entries measured.}"
new2="\\multicolumn{3}{l}{7 of 11 entries measured, 3 not established, 1 withdrawn.}"
assert s.count(old2)==1
s=s.replace(old2,new2)
open(p,"w",encoding="utf-8").write(s)

p="C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex"
s=open(p,encoding="utf-8").read()
old3="\\texttt{tail\\_sweep.json}"
print("citations:", s.count(old3))
s=s.replace(old3,"\\texttt{v26\\_meanlim/tail\\_sweep.json}")
open(p,"w",encoding="utf-8").write(s)
print("budget ok")
