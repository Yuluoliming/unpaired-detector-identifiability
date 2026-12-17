
import json, numpy as np
u3 = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json", encoding="utf-8"))
print("U3 top keys:", list(u3.keys()))
z = u3["z"]
print("z keys:", list(z.keys()))
def walk(d, prefix=""):
    if isinstance(d, dict):
        for k,v in d.items():
            walk(v, prefix + "/" + str(k))
    elif isinstance(d, list):
        print(prefix, "list len", len(d))
    else:
        s = str(d)
        print(prefix, "=", s[:120])
walk(z, "z")
