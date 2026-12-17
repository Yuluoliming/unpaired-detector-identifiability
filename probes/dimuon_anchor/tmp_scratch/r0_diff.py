from difflib import unified_diff
from pathlib import Path
for name in ["C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_claude_r5","C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_claude_appendix"]:
    a=Path(name).read_text(encoding="utf-8").replace("\r\n","\n").splitlines()
    b=Path("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex").read_text(encoding="utf-8").replace("\r\n","\n").splitlines()
    d=list(unified_diff(a,b,fromfile=name,tofile="current",n=3))
    print("=====",name,"diff lines",len(d))
    print("\n".join(d[:220]))
