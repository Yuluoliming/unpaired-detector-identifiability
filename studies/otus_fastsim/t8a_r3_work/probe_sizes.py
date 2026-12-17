
import os,sys,json
sys.stdout.reconfigure(encoding='utf-8')
def scan(d):
    tot=0; n=0; items=[]
    for base,dirs,files in os.walk(d):
        for f in files:
            p=os.path.join(base,f); s=os.path.getsize(p); tot+=s; n+=1
    return n,tot
for d in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_y6y7','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8','D:/otus_program_data/otus_fastsim/anchors']:
    pass
for d in ['C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_y6y7','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8','D:/otus_program_data/otus_fastsim/anchors','D:/otus_program_data/otus_fastsim/priors/fsr_v2','D:/otus_program_data/otus_fastsim/truth/embed_v1','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_z_ladder']:
    if os.path.isdir(d):
        n,tot=scan(d); print('%-28s n=%-5d %.1f MiB'%(d,n,tot/1048576))
    else:
        print(d,'MISSING')
print('--- verify/T8a-r3 files')
for f in sorted(os.listdir(os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify",'T8a-r3'))):
    p=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify",'T8a-r3',f)
    print('  %-46s %10d'%(f,os.path.getsize(p)))