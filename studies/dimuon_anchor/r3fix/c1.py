
import io
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md"
s=io.open(p,encoding="utf-8").read()
anchor="| 40-seed closure | seeds 100-139, same CFG, pass range 16-28/36, median 20, mean 20.475; earlier six-seed spread 18-24 is a different set | `results/ml/seed40_closure_summary.json` |\n"
add=io.open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix/c1_add.md",encoding="utf-8").read()
assert anchor in s
s=s.replace(anchor, anchor+add, 1)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("inserted", len(s))
