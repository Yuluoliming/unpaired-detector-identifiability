from pathlib import Path
cur=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_text(encoding='utf-8')
bak=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_round4').read_text(encoding='utf-8')
print(len(cur),len(bak))
print('encoder occurrences',cur.count('encoder'),bak.count('encoder'))
for key in ['per-event encoder','parameter of known size','calibration-level posterior','posterior']:
 print(key,cur.count(key),bak.count(key))
# print segment around encoder
i=cur.find('per-event encoder')
print(repr(cur[i-300:i+900]))
