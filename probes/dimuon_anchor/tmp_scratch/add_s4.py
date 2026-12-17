from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND3_FIX_STATUS_2026-11-04.md')
s=p.read_text(encoding='utf-8')
old='| S4 | TODO |'
assert s.count(old)==1, s.count(old)
s=s.replace(old,'| S4 | DONE |',1)
block=Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/s4_block.md').read_text(encoding='utf-8')
assert block.startswith('### S4 DONE')
if not s.endswith('\n'): s+='\n'
s+='\n'+block
p.write_text(s,encoding='utf-8',newline='\n')
print('ok',len(s))
