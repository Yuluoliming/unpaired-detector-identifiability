from pathlib import Path
import shutil, hashlib
for src,dst in [('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex','C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_round5'),('C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml','C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml.bak_round5')]:
 if not Path(dst).exists():
  shutil.copy2(src,dst)
 print(dst,Path(dst).stat().st_size,hashlib.sha256(Path(dst).read_bytes()).hexdigest()[:16])
