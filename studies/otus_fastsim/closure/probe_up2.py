import sys
sys.stdout.reconfigure(encoding='utf-8')
t=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md',encoding='utf-8').read()
lines=t.splitlines()
out=[]
for i,line in enumerate(lines):
    if 'I5' in line or '0.9817' in line or '粒子枪' in line:
        out.append(str(i)+': '+line)
open('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/up_i5.txt','w',encoding='utf-8').write('\n'.join(out))
print(len(lines), len(out))