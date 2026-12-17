import hashlib
from pathlib import Path
b=Path('C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex').read_bytes()
print('bytes',len(b),'CRLF',b.count(b'\r\n'),'LF',b.count(b'\n'))
lf=b.replace(b'\r\n',b'\n')
print('lf bytes',len(lf),'lf sha',hashlib.sha256(lf).hexdigest())
print('current sha',hashlib.sha256(b).hexdigest())
