import json
J=json.load(open(r'C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V1_k5_bootstrap.json',encoding='utf-8'))
def keyset(v):
    s=set()
    for e in J['variants'][v]['entries']:
        if e.get('status')=='measured' and abs(e['pull'])>=3:
            s.add((e['state'],e['side'],e['cell'],e['model'],e['quantity']))
    return s
o=keyset('original'); f=keyset('filter_only'); b=keyset('both')
print('original ge3',len(o),'filter',len(f),'both',len(b))
print('original&both',len(o&b));
for x in sorted(o&b): print('  survivor',x)
print('both new (not ge3 in original):',len(b-o))
for x in sorted(b-o): print('  new',x)
print('original ge3 that are unmeasured in both:')
em={}
for e in J['variants']['both']['entries']: em[(e['state'],e['side'],e['cell'],e['model'],e['quantity'])]=e
lost=[x for x in sorted(o) if em[x].get('status')!='measured']
for x in lost: print('  lost',x,'status',em[x].get('status'),'reason',em[x].get('reason'))
print('original ge3 measured in both but now |pull|<3:',len([x for x in (o&set(em)) if em[x].get('status')=='measured' and abs(em[x]['pull'])<3]))
print()
print('by state both:', {st: sum(1 for x in b if x[0]==st) for st in ('jpsi','psi2s','ups1s')})
print('by state original:', {st: sum(1 for x in o if x[0]==st) for st in ('jpsi','psi2s','ups1s')})
print('by state filter_only:', {st: sum(1 for x in f if x[0]==st) for st in ('jpsi','psi2s','ups1s')})