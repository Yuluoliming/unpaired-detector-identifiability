import yaml,json,re,collections
d=yaml.safe_load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml',encoding='utf-8'))
pos=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json',encoding='utf-8'))
s=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
heads=[(m.start(),m.group(1)) for m in re.finditer(r'\\section\*?\{([^}]*)\}',s)]
def sec_at(p):
    t='(preamble)'
    for st,name in heads:
        if st<=p: t=name
        else: break
    return t
n=0; cnt=collections.Counter(); unm=0
for i,o in enumerate(d['occurrences'],1):
    if o.get('section') in ('round4 writing','round5 follow-up'):
        p=pos.get('occ_%04d'%i)
        if p is None: unm+=1; continue
        t=sec_at(p); o['section']=t; cnt[t]+=1; n+=1
print('updated',n,'unmapped',unm)
print(cnt)
