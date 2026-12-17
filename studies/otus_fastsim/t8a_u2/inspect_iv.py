
import json
d = json.load(open(r"C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U3_kernel.json", encoding="utf-8"))
iv = d["resonances"]["jpsi"]["iv_decision"]
print(json.dumps(iv, ensure_ascii=False, indent=1)[:3000])
