import csv, json, re, ast
def collapse(s): return re.sub(r"\s+"," ",s).strip()
raw=open('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex',encoding='utf-8').read()
paper=collapse(raw)
rows=list(csv.DictReader(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences.csv',encoding='utf-8')))
byid={r['occ_id']:r for r in rows}
posmap=json.load(open('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/occurrences_pos.json',encoding='utf-8'))
src=open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/build_m3_anchors.py',encoding='utf-8').read()
mapping=ast.literal_eval(src.split('mapping = ',1)[1].split('\n}\n',1)[0]+'\n}')
out=[]
for oid,qid in mapping.items():
    r=byid[oid]; text=r['text']; pos=posmap[oid]
    if raw[pos:pos+len(text)]!=text:
        print('POS_BAD',oid,repr(raw[pos:pos+len(text)]),repr(text)); continue
    anchor=None
    for n in (80,120,160,220,300,400,550,700,1000):
        e=pos+n
        while e<len(raw) and not raw[e].isspace(): e+=1
        cand=collapse(raw[pos:e])
        if len(cand.split())>=6 and paper.count(cand)==1 and cand.find(text)==0:
            anchor=cand; break
    if anchor is None:
        head=raw[:pos].rstrip(); te=pos+150
        while te<len(raw) and not raw[te].isspace(): te+=1
        tail=collapse(raw[pos:te])
        for k in range(1,100):
            cand=collapse(' '.join(head.split()[-k:])+' '+tail)
            if paper.count(cand)==1 and cand.find(text)==0:
                anchor=cand; break
    if anchor is None:
        print('NO_ANCHOR',oid,text); continue
    line=raw.count('\n',0,pos)+1
    if str(line)!=r['line']:
        print('LINE_DIFF',oid,line,r['line'])
    out.append({'occ_id':oid,'quantity':qid,'text':text,'anchor':anchor,'section':r['section'],'round':'auto'})
json.dump(out,open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/m3_anchors.json','w',encoding='utf-8'),ensure_ascii=False,indent=1)
print('TOTAL',len(out),'of',len(mapping))
bad=[e for e in out if paper.count(e['anchor'])!=1 or e['anchor'].find(e['text'])!=0]
print('BAD',len(bad))
for e in out:
    if e['occ_id'] in ('occ_0163','occ_0399','occ_0833','occ_0925','occ_0926','occ_0929','occ_0930','occ_0931','occ_0932'):
        print(e['occ_id'],e['quantity'],repr(e['text']),'->',repr(e['anchor'][:100]),'first',e['anchor'].find(e['text']))
