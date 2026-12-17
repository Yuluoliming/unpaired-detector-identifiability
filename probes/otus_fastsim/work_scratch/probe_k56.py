
import os, glob, json, time
for d in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c", "C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/t4c_k56"]:
    print("==", d)
    if not os.path.isdir(d): 
        print(" missing"); continue
    for f in sorted(os.listdir(d)):
        p = os.path.join(d,f)
        print("  ", f, os.path.getsize(p) if os.path.isfile(p) else "<dir>", time.strftime("%H:%M:%SZ", time.gmtime(os.path.getmtime(p))))
