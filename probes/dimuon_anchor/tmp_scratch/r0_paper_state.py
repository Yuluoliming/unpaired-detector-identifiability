from pathlib import Path
import hashlib,re
p=Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex")
b=p.read_bytes()
t=b.decode("utf-8")
print("bytes",len(b),"crlf",b.count(b"\r\n"),"lf",b.count(b"\n"))
print("lf_normalized_bytes",len(t.replace("\r\n","\n").encode("utf-8")))
print("lf_sha",hashlib.sha256(t.replace("\r\n","\n").encode()).hexdigest())
print("lines",len(t.splitlines()))
for pat in [r"\\section\{",r"\\begin\{table",r"\\begin\{figure",r"\\begin\{equation",r"\\appendix",r"\\bibitem",r"\\end\{document\}"]:
    print(pat,len(re.findall(pat,t)))
print("tail:")
print("\n".join(t.splitlines()[-20:]))
