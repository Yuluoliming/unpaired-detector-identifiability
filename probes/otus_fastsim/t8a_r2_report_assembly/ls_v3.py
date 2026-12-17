import glob,os,sys
sys.stdout.reconfigure(encoding='utf-8')
for p in sorted(glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\*.json")):
    print(os.path.basename(p), os.path.getsize(p))
print('--- closure new ---')
import time
now=time.time()
for p in sorted(glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\closure\*.npz")):
    if now-os.path.getmtime(p) < 3600: print(os.path.basename(p), round(os.path.getsize(p)/1e6,1),'MB')