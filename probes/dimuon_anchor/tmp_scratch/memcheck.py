import yaml, hashlib, json
from pathlib import Path
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/paper_numbers/number_map.yaml")
b=p.read_bytes()
d=yaml.safe_load(b.decode("utf-8"))
q=d.get("quantities",{})
o=d.get("occurrences",[])
ret=sum(1 for v in q.values() if isinstance(v,dict) and v.get("retired"))
print("map bytes",len(b),"sha",hashlib.sha256(b).hexdigest())
print("quantities",len(q),"retired",ret,"occurrences",len(o))
print("top keys",list(d.keys()))
try:
 import fitz
 doc=fitz.open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf")
 print("pdf pages",doc.page_count,"bytes",Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.pdf").stat().st_size)
except Exception as e:
 print("pdf err",e)
print("paper bytes",Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").stat().st_size)
