from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/CURRENT_VALUES.md')
s=p.read_text(encoding='utf-8')
old='paper/main.tex win. Every value cites the artifact that produces it.\n\nEvery number in paper/main.tex is mapped'
new='paper/main.tex win. Every value cites the artifact that produces it. Every number in paper/main.tex is mapped'
assert s.count(old)==1, s.count(old)
s=s.replace(old,new,1)
p.write_text(s,encoding='utf-8')
print(len(s))
