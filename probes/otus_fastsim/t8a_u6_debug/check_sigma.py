import importlib.util, sys, json
sys.path.insert(0, r'C:\Users\AhrixMarin\Desktop\otus_program\src')
spec = importlib.util.spec_from_file_location('e', r'C:\Users\AhrixMarin\Desktop\otus_program\scripts\otus_fastsim\code\t8a_u6_e.py')
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
t = m.sigma_table(r'C:\Users\AhrixMarin\Desktop\otus_program\studies\otus_fastsim\verify\T8a\U4_anchor_fits.json', 'z')
print(len(t))
print({str(k): round(float(v),4) for k,v in sorted(t.items(), key=lambda kv: str(kv[0]))})
