import re
t=open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8").read().split("\n")
for i in range(883,931): print(i+1,t[i])
print("== theory")
th=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/theory/01_formulation.md",encoding="utf-8").read()
for m in re.finditer(r".{200}3e-10.{200}",th): print(m.group(0))
print("== progress audit 90.79")
pa=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/analysis/01_progress_audit.md",encoding="utf-8").read()
for m in re.finditer(r".{150}90\.79.{150}",pa): print(m.group(0))
