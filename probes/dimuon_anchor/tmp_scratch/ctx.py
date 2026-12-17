
import zstandard, io, os
f=os.path.expanduser('~/.dsh/sessions/--C-Users-AhrixMarin-Desktop-otus_rebirth--/session-c125ccd0-18fb-40d8-9353-cd93d3c583d1/session.v4.jsonl.zstd')
raw=open(f,'rb').read()
txt=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode('utf8','replace')
out=[]
i=-1
for cnt in range(4):
    i=txt.find('75.4', i+1)
    if i<0: break
    out.append(f'---- ctx {cnt} ----')
    out.append(txt[max(0,i-900):i+500])
open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/ctx_out.txt','w',encoding='utf8').write('\n'.join(out))
print('written', len('\n'.join(out)))
