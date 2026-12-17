import glob,os,sys,time
sys.stdout.reconfigure(encoding='utf-8')
pat=os.path.join(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure",'*')
fs=[]
for p in glob.glob(pat):
    m=os.path.getmtime(p)
    if m>time.mktime(time.strptime('2026-11-07 22:10:00','%Y-%m-%d %H:%M:%S')):
        fs.append((m,p))
fs.sort()
tot=0
for m,p in fs:
    s=os.path.getsize(p) if os.path.isfile(p) else 0
    if os.path.isdir(p):
        s=sum(os.path.getsize(os.path.join(p,f)) for f in os.listdir(p) if os.path.isfile(os.path.join(p,f)))
    tot+=s
    print(time.strftime('%H:%M',time.localtime(m)), os.path.basename(p), round(s/1e6,1),'MB')
print('W5-new closure total MB', round(tot/1e6,1))
# whole-dir totals
for sub in ('C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r2','C:/Users/AhrixMarin/Desktop/otus_program/probes/otus_fastsim/t8a_r2_report_assembly','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r2_w3_hist','C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t8a_r_v8_hist','D:/otus_program_data/otus_fastsim/truth/embed_v1','D:/otus_program_data/otus_fastsim/anchors'):
    p=sub.replace('/',os.sep)
    if not os.path.isdir(p): continue
    n=0; s=0
    for f in os.listdir(p):
        fp=os.path.join(p,f)
        if os.path.isfile(fp): n+=1; s+=os.path.getsize(fp)
    print(sub, n,'files', round(s/1e6,2),'MB')