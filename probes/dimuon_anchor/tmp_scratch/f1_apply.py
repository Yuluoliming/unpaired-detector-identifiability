import yaml, json, re, collections
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml'
d=yaml.safe_load(open(p,encoding='utf-8'))
d['meta']={'paper':'C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex','note':'anchors are literal substrings after whitespace collapse; nth disambiguates repeated tokens inside an anchor'}
pos=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json',encoding='utf-8'))
s=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
heads=[(m.start(),m.group(1)) for m in re.finditer(r'\\section\*?\{([^}]*)\}',s)]
def sec_at(p):
    t='(preamble)'
    for st,name in heads:
        if st<=p: t=name
        else: break
    return t
n=0
for i,o in enumerate(d['occurrences'],1):
    if o.get('section') in ('round4 writing','round5 follow-up'):
        o['section']=sec_at(pos['occ_%04d'%i]); n+=1
r=0
for q in d['quantities'].values():
    if q.get('retired_reason'):
        q['retired_reason']='removed from the manuscript before submission'; r+=1
print('sections updated',n,'retired_reason',r)
with open(p,'w',encoding='utf-8',newline='\n') as f:
    yaml.safe_dump(d,f,sort_keys=False,allow_unicode=False,width=120)
print('wrote',p)
