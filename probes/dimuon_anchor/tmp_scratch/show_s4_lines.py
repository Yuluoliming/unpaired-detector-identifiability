from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex')
lines=p.read_text(encoding='utf-8').splitlines()
for a,b in [(344,354),(359,368),(388,395)]:
    print('---',a,b)
    for i in range(a-1,b):
        print(i+1, repr(lines[i]))
