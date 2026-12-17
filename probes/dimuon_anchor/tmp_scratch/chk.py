import re
s=open("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/tools/check_paper_numbers.py",encoding="utf-8").read()
i=s.find("def _eval")
print(s[i:i+1200] if i>=0 else "no _eval")
for m in re.finditer(r"def evaluate|eval\(",s): print("LINE",s[:m.start()].count("\n")+1,s[m.start():m.start()+80].replace("\n"," "))
