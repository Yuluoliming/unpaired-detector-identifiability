t=open("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/AUDIT_THIRD_ROUND_2026-11-04.md",encoding="utf-8").read()
i=t.find("1.9")
print("i",i)
print(t[i-200:i+300].encode("unicode_escape").decode())
