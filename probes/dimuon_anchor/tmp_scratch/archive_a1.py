from pathlib import Path
import shutil
p=Path('C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.json')
if p.exists():
 shutil.move(str(p),'C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/fisher_common_mode.v1.json')
 print('archived', p.stat().st_size)
