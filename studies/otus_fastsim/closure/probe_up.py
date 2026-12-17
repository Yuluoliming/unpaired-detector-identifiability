import re
raw=open('C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/UPSTREAM_dimuon_anchor_round8_2026-11-07.md','rb').read()
for enc in ('utf-8','gb18030','utf-16'):
    try:
        t=raw.decode(enc); print('ENC',enc,'LEN',len(t)); break
    except Exception as e: print(enc,'fail',e)
for line in t.splitlines():
    if 'I5' in line or '0.9817' in line or '粒子枪' in line:
        print('---'); print(line[:900])