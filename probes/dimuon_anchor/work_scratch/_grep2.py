
import re
lines=open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8").read().split("\n")
pats=["113","0.061","0.129","0.295","87\\%","93\\%","2.04","2.05","188","7.3","3.6\\%","seventeen","pm8","pm9","28\\%","5.4\\%","5.3\\%","20{,}574","1.4","25.6","1.005","5.5","0.9~MeV","3.1\\times10^{-4}","2.8\\times10^{-2}","0.35","0.6,0.6","five points","2.6~MeV","30 of the 36","28 inside","13/36","27/36","13 and 27","-40","quadrature"]
for i,l in enumerate(lines,1):
    hits=[p for p in pats if p in l]
    if hits: print(i, hits, l.strip()[:190])
