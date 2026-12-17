import difflib, sys
old=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_r3fix',encoding='utf-8').read().split('\n\n')
new=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read().split('\n\n')
sm=difflib.SequenceMatcher(None,old,new,autojunk=False)
i=0
for tag,i1,i2,j1,j2 in sm.get_opcodes():
    if tag=='equal': continue
    i+=1
    print('### HUNK',i,tag,'old',i1,i2,'new',j1,j2)
    for k in range(i1,i2):
        s=' '.join(old[k].split())
        print('OLD>',s[:260])
    for k in range(j1,j2):
        s=' '.join(new[k].split())
        print('NEW>',s[:260])
