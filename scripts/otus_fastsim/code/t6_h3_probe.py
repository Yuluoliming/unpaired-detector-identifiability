import json, numpy as np, pathlib
root = pathlib.Path(r"D:\otus_program_data\otus_fastsim\datasets\sim12353_muons_v1")
with np.load(root/"part-0000.npz", allow_pickle=False) as z:
    print("keys:", list(z.keys()))
    for k in z.keys():
        a = z[k]
        print(k, a.dtype, a.shape, a[:4])
man = json.loads((root/"manifest.json").read_text(encoding="utf-8"))
print("\nmanifest keys:", list(man.keys()))
print(json.dumps(man, indent=1, ensure_ascii=False)[:3000])
