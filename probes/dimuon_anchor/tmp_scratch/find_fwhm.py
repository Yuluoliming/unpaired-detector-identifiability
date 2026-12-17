
import zstandard, io, os, json, re
f=os.path.expanduser('~/.dsh/sessions/--C-Users-AhrixMarin-Desktop-otus_rebirth--/session-b2328c8f-e805-4669-a0ed-0781e62f4094/session.v4.jsonl.zstd')
raw=open(f,'rb').read()
txt=zstandard.ZstdDecompressor().stream_reader(io.BytesIO(raw)).read().decode('utf8','replace')
print('chars',len(txt))
idxs=[m.start() for m in re.finditer('75\\.4', txt)]
print('hits',len(idxs))
keep=[]
for i in idxs:
    ctx=txt[max(0,i-1500):i+600]
    if ('anchor' in ctx.lower()) or ('FWHM' in ctx) or ('产额' in ctx) or ('等权' in ctx):
        keep.append(ctx)
print('kept',len(keep))
open('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/fwhm_ctx.txt','w',encoding='utf8').write('\n\n========\n\n'.join(keep[:6]))
