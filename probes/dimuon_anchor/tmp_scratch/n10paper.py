open(r"C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8").read()
lines=open(r"C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex",encoding="utf-8").read().split("\n")
for i in range(755,840):
    print(i+1,lines[i])
