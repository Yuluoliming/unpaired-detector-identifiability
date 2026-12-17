import re
for f in ["C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_unanswerable.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_QUESTIONS_replies_and_new.md","C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/deliverables/00_SECOND_ROUND_COMPLIANCE_2026-11-03.md"]:
    t=open(f,encoding="utf-8").read(); print("=====",f,len(t))
    for pat in ["3\\times10^{-10}","3e-10","0.009","55","1.6\\times10^{-4}","5.5","6.5\\times10^{-6}","0.16","0.9"]:
        for m in re.finditer(pat,t):
            print(pat,"|",t[max(0,m.start()-160):m.start()+200].replace("\n"," ").encode("unicode_escape").decode()[:520]); break
