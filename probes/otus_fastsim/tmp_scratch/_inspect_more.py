import json, numpy as np
d = json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a-r/V5_cz_diagnosis.json", encoding="utf-8"))
print("V5 keys:", list(d.keys()))
for k in d:
    v = d[k]
    print("--", k, type(v).__name__, (list(v.keys())[:15] if isinstance(v, dict) else (len(v) if hasattr(v,'__len__') else v)))
print(json.dumps(d, ensure_ascii=False)[:1200])
print()
for f in ["D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_fsr_v2.npz", "D:/otus_program_data/otus_fastsim/priors/fsr_v2/z_qedoff_5k.npz",
          "D:/otus_program_data/dimuon_anchor/zpriors/dimuon_zprior.npz"]:
    print("==", f)
    try:
        z = np.load(f, allow_pickle=True)
        for k in z.files[:20]:
            print("   ", k, z[k].shape, z[k].dtype)
    except Exception as e:
        print("   ERR", e)
