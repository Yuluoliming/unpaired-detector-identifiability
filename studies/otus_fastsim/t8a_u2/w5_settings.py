
import os, hashlib, numpy as np
p = r"D:\otus_program_data\otus_fastsim\priors\fsr_v2\settings\z_mumu.txt"
print(open(p, encoding="utf-8").read())
print("sha256", hashlib.sha256(open(p,"rb").read()).hexdigest())
