import difflib
old=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_r3fix',encoding='utf-8').read().split('\n\n')
new=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read().split('\n\n')
sm=difflib.SequenceMatcher(None,old,new,autojunk=False)
h=0
for tag,i1,i2,j1,j2 in sm.get_opcodes():
    if tag=='equal': continue
    h+=1
    print('### HUNK',h,tag)
    for k in range(max(i1,j1), max(i2,j2)):
        o=old[k] if k<i2 else ''
        n=new[k] if k<j2 else ''
        if o==n: continue
        cw=min(len(o),len(n))
        pre=0
        while pre<cw and o[pre]==n[pre]: pre+=1
        suf=0
        while suf<cw-pre and o[len(o)-1-suf]==n[len(n)-1-suf]: suf+=1
        print('CTX...',o[max(0,pre-80):pre].replace('\n',' '))
        print('OLD>>>',o[pre:len(o)-suf if suf else None].replace('\n',' ')[:700])
        print('NEW>>>',n[pre:len(n)-suf if suf else None].replace('\n',' ')[:700])
