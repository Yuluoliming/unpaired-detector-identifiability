
import re,json,glob
lines=open("C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8-sig").read().split("\n")
pats=["113","96 times","0.061","0.129","0.295","93\\%","87\\%","28\\%","27.8","20{,}574","1.4~GeV","25.6","3.6\\%","1.005","7\\times10^{-5}","30 of the 36","28 inside","13 and 27","13/36","27/36","0.238","2.05","2.04","0.30","seventeen","3.2~MeV","5\\% of pairs","pm8","pm9","0.35","0.6,0.6","1.4","25.6","fourteen","five points","seven slices"]
for i,l in enumerate(lines,1):
    for p in pats:
        if p in l:
            print(i, l.strip()[:220]); break
