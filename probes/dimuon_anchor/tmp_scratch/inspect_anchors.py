import pandas as pd, json, os
p = r"C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/release_src/data/anchors_jpsi_v1.csv"
df = pd.read_csv(p)
print("columns", list(df.columns))
print(df.head(6).to_string())
print("shape", df.shape)
print("unique ieta/ipt", sorted(df.get("ieta", df.iloc[:,0]).unique())[:10])
# find cell 0,2
for cols in [("ieta","ipt"),]:
    if all(c in df.columns for c in cols):
        print(df[(df.ieta==0)&(df.ipt==2)].to_string())
print("=== meta.json ===")
d = json.load(open(r"D:/otus_program_data/dimuon_anchor/release_artifacts/models/meta.json"))
print("keys", list(d.keys()))
for k,v in d.items():
    s=json.dumps(v)
    print("--",k, ":", s[:500])
