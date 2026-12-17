
from pathlib import Path
import hashlib
for fn in ['C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/seed40_covariance_19cell.py','C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed40_covariance_19cell.json']:
    b=Path(fn).read_bytes()
    print(fn,len(b),hashlib.sha256(b).hexdigest())
