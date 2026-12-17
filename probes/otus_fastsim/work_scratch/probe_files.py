
import os, glob, hashlib, json
base = r"D:/otus_program_data/otus_fastsim/priors/biased_v1"
for f in sorted(os.listdir(base)):
    p = os.path.join(base, f)
    if os.path.isfile(p):
        print(f, os.path.getsize(p))
print("--- npz/meta")
for f in sorted(glob.glob(base+"/*.npz")) + sorted(glob.glob(base+"/*manifest.json")) + sorted(glob.glob(base+"/*batches.json")):
    print(os.path.basename(f), os.path.getsize(f))
print("--- verify")
for f in sorted(os.listdir("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c")):
    print(f, os.path.getsize(os.path.join("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T4c", f)))
