from pathlib import Path
import hashlib, shutil
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml']:
 p=Path(f); print(f,p.exists(),p.stat().st_size,hashlib.sha256(p.read_bytes()).hexdigest()[:16])
for f in ['C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_round5','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml.bak_round5','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ROUND5_FIX_STATUS_2026-11-05.md']:
 print(f,Path(f).exists())
