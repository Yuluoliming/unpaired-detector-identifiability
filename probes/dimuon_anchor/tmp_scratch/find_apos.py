from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/build_cell_sets.py')
t=p.read_text(encoding='utf-8')
for i,l in enumerate(t.splitlines(),1):
    if l.startswith("doc.append('") and (l.count("'")%2==1 or ("'s " in l) or ("'" in l[len("doc.append('"):-2])):
        print(i,l[:160])
