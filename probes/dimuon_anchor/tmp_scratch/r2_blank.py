from pathlib import Path
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/qa_peaks.py')
t=p.read_text(encoding='utf-8')
t=t.replace('from otus_core.paths import NANOAOD\nM_MU', 'from otus_core.paths import NANOAOD\n\nM_MU')
p.write_text(t,encoding='utf-8')
print('ok')
