import difflib
a=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_followup',encoding='utf-8').read().splitlines()
b=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read().splitlines()
for line in difflib.unified_diff(a,b,lineterm='',n=0):
    if line.startswith(('+','-')) and not line.startswith(('+++','---')):
        print(line)
