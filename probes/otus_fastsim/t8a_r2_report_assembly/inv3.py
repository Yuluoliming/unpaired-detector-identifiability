import os,sys
sys.stdout.reconfigure(encoding='utf-8')
def tot(p):
    n=0;s=0
    for root,dirs,files in os.walk(p):
        for f in files:
            fp=os.path.join(root,f)
            try: s+=os.path.getsize(fp); n+=1
            except OSError: pass
    return n,s
for sub in ('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2','C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t8a_r2_report_assembly','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist','D:/otus_program_data/otus_fastsim/truth/embed_v1','D:/otus_program_data/otus_fastsim/anchors','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure','D:/otus_program_data/otus_fastsim/priors/fsr_v2'):
    n,s=tot(os.path.normpath(sub))
    print(sub, n,'files', round(s/1e6,2),'MB')
print()
for sub in ('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure','D:/otus_program_data/otus_fastsim/truth/embed_v1'):
    p=os.path.normpath(sub)
    print('== top-level of', sub)
    for e in sorted(os.listdir(p)):
        fp=os.path.join(p,e)
        if os.path.isdir(fp): print('  DIR',e, round(tot(fp)[1]/1e6,1),'MB')