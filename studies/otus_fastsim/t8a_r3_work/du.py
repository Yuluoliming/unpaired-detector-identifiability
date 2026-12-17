import os,sys,subprocess,json
sys.stdout.reconfigure(encoding='utf-8')
def dirsize(p):
    tot=0;n=0
    for r,d,fs in os.walk(p):
        for f in fs:
            try:
                tot+=os.path.getsize(os.path.join(r,f)); n+=1
            except OSError: pass
    return tot,n
for p in ('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_work','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure','D:/otus_program_data/otus_fastsim/truth','D:/otus_program_data/otus_fastsim/priors/fsr_v2','D:/otus_program_data/otus_fastsim/anchors','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r3','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_y6y7','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r3_l7l8'):
    if os.path.isdir(p):
        b,n=dirsize(p); print("%-26s %8.2f GB  %5d files"%(p,b/2**30,n))
