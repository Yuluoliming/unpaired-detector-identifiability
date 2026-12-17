
import zstandard, io, os, json
f=os.path.expanduser('~/.dsh/sessions/--C-Users-AhrixMarin-Desktop-otus_rebirth--/session-c125ccd0-18fb-40d8-9353-cd93d3c583d1/session.v4.jsonl.zstd')
raw=open(f,'rb').read()
txt=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode('utf8','replace')
lines=[l for l in txt.split('\n') if l.strip()]
out=[]
for l in lines:
    try: o=json.loads(l)
    except: continue
    t=o.get('type','')
    d=o.get('data',{}) or {}
    if t.startswith('tool') or 'tool' in t:
        nm = d.get('name') or (d.get('call') or {}).get('name') if isinstance(d,dict) else ''
        out.append(f'{o.get("seq")} {t} {nm} {str(d)[:180]}')
out.append('TOTAL LINES %d'%len(lines))
open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/sess_events.txt','w',encoding='utf8').write('\n'.join(out))
print(len(out))
