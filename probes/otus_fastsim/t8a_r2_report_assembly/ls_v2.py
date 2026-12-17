import json,glob,os,sys
sys.stdout.reconfigure(encoding='utf-8')
for p in sorted(glob.glob(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a-r2\*.json')):
    print(os.path.basename(p), os.path.getsize(p))
print('--- W5 files ---')
for p in sorted(glob.glob(r'D:\otus_program_data\otus_fastsim\priors\fsr_v2\*qedoff*')):
    print(os.path.basename(p), os.path.getsize(p))