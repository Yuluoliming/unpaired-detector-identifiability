import json, os, glob, sys
sys.stdout.reconfigure(encoding="utf-8")
os.chdir(r"C:\Users\AhrixMarin\Desktop\otus_program")
def show(p, n=2500):
    print("="*25, p)
    try:
        s = open(p, encoding="utf-8").read()
        print(s[:n])
    except Exception as e:
        print("ERR", repr(e))
show(r"C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_e_jpsi_v7_nominal_nominal.json", 3500)
print("glob:", glob.glob(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a*\U6_e_*.json"))
