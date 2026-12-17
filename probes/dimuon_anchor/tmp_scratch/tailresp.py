from pathlib import Path
L=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/RESPONSE_NOTES_ROUND3_2026-11-04.md').read_text(encoding='utf-8').splitlines()
print('TOTAL',len(L))
for i in range(max(0,len(L)-30),len(L)):
    print(f'{i+1}:{L[i]}')
