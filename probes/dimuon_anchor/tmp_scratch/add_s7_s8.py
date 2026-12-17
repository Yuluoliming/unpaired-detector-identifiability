from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md')
s=p.read_text(encoding='utf-8')
for k in ['S7','S8']:
    old=f'| {k} | TODO |'
    assert s.count(old)==1, (k,s.count(old))
    s=s.replace(old,f'| {k} | DONE |',1)
block=Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s7_s8_blocks.md').read_text(encoding='utf-8')
if not s.endswith('\n'): s+='\n'
s+='\n'+block
p.write_text(s,encoding='utf-8',newline='\n')
print('ok',len(s))
