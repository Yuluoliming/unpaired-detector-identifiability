import os,hashlib,time
for p in ['C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex','C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_round4','C:/Users/AhrixMarin/Desktop/otus_program/paper/dimuon_anchor/paper/main.tex.bak_followup']:
 if os.path.exists(p):
  b=open(p,'rb').read(); print(p,len(b),hashlib.sha256(b).hexdigest(),time.strftime('%Y-%m-%d %H:%M:%S',time.localtime(os.path.getmtime(p))))
