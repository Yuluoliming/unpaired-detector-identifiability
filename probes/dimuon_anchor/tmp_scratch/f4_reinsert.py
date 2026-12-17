from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'); s=p.read_text(encoding='utf-8')
enc=Path('C:/Users/AhrixMarin/Desktop/otus_program/probes/dimuon_anchor/tmp_scratch/f4_encoder.txt').read_text(encoding='utf-8').rstrip('\n')
bs=chr(92)
idx=s.index('begin{figure*}[t]')
assert s[idx-1]==bs
assert 'A per-event encoder' not in s
s=s[:idx-1]+enc+'\n\n'+s[idx-1:]
p.write_text(s,encoding='utf-8')
print('reinserted',len(enc))
