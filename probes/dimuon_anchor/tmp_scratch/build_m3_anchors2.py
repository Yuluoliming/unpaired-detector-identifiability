import csv, json, re

def collapse(s): return re.sub(r"\s+", " ", s).strip()
paper = collapse(open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex', encoding='utf-8').read())
rows = list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv', encoding='utf-8')))
byid = {r['occ_id']: r for r in rows}
mapping = json.load(open('tmp/m3_mapping.json',encoding='utf-8')) if False else None
# reuse mapping literal from previous script by importing its dict text
import ast
src = open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/build_m3_anchors.py',encoding='utf-8').read()
mapping = ast.literal_eval(src.split('mapping = ',1)[1].split('\n}\n',1)[0] + '\n}')
# drop the two duplicate cases, fill manually
mapping.pop('occ_0163',None); mapping.pop('occ_0969',None)
manual = {
 'occ_0163': ('roundtrip_bound','1.1\\times10^{-13}', r'This preserves the pair $(p_T,y,\phi)$ and the decay angles, and is the exact inverse of the forward construction: it satisfies a round trip to $1.1\times10^{-13}$'),
 'occ_0969': ('roundtrip_bound','1.1\\times10^{-13}', r'The map is the exact inverse of the forward construction: it satisfies a round trip to $1.1\times10^{-13}$'),
}
out=[]
for oid,qid in mapping.items():
    r=byid[oid]; text=r['text']; ctx=r['context']
    core=ctx[3:] if ctx.startswith('...') else ctx
    core=core[:-3] if core.endswith('...') else core
    if paper.count(core)!=1:
        print('CTX_NOT_UNIQUE',oid,paper.count(core)); continue
    base=paper.find(core)
    pat=re.compile(r'(?<![0-9.])'+re.escape(text)+r'(?![0-9])')
    poss=[base+m.start() for m in pat.finditer(core)]
    if not poss:
        print('NO_TOKEN',oid,text,repr(core[:80])); continue
    pos=min(poss,key=lambda x:abs(x-(base+len(core)/2)))
    if paper[pos:pos+len(text)]!=text: print('BAD',oid); continue
    anchor=None
    for n in (80,120,160,220,300,400,550,700):
        e=pos+n
        while e<len(paper) and paper[e]!=' ': e+=1
        cand=paper[pos:e].strip()
        if len(cand.split())>=6 and paper.count(cand)==1 and cand.find(text)==0:
            anchor=cand; break
    if anchor is None:
        head=paper[:pos].rstrip(); te=pos+120
        while te<len(paper) and paper[te]!=' ': te+=1
        tail=paper[pos:te].strip()
        for k in range(1,80):
            cand=' '.join(head.split(' ')[-k:])+' '+tail
            if paper.count(cand)==1 and cand.find(text)==0:
                anchor=cand; break
    if anchor is None: print('NO_ANCHOR',oid,text); continue
    out.append({'occ_id':oid,'quantity':qid,'text':text,'anchor':anchor,'section':r['section'],'round':'auto'})
for oid,(qid,text,anchor) in manual.items():
    print('MANUAL_COUNT',oid,paper.count(anchor),anchor.find(text))
    out.append({'occ_id':oid,'quantity':qid,'text':text,'anchor':anchor,'section':byid[oid]['section'],'round':'auto'})
json.dump(out,open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/m3_anchors.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('TOTAL',len(out))
for e in out:
    if e['occ_id'] in ('occ_0925','occ_0926','occ_0929','occ_0930','occ_0931','occ_0932','occ_0833','occ_0304'):
        print(e['occ_id'],e['quantity'],repr(e['text']),'->',repr(e['anchor'][:90]),'first',e['anchor'].find(e['text']))
