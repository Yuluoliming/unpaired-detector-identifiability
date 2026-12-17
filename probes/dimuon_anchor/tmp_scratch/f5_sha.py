import hashlib,os
p='C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex'
b=open(p,'rb').read()
print(len(b),hashlib.sha256(b).hexdigest(),os.path.getmtime(p))
