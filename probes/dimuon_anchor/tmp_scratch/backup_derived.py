import shutil, hashlib, json
from pathlib import Path
for name in ['checkpoint_arch_v26.json','closure_split_v26.json']:
    p=Path('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers')/name
    b=p.with_suffix('.v1.json')
    if not b.exists(): shutil.copyfile(p,b)
    print('backup',b,b.stat().st_size)
