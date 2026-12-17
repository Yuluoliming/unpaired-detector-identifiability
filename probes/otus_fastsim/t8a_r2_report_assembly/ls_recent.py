import glob,os,sys,time
sys.stdout.reconfigure(encoding='utf-8')
now=time.time()
fs=[]
for p in glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\*"):
    m=os.path.getmtime(p)
    if now-m < 5400: fs.append((m,os.path.basename(p),os.path.getsize(p)))
fs.sort()
for m,n,s in fs[-25:]:
    print(time.strftime('%H:%M:%S',time.localtime(m)), n, round(s/1e6,1),'MB')
print('--- W5 json? ---')
for p in glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\*"): print(os.path.basename(p), os.path.getsize(p))