import json,glob,os
def show(p, keys=None):
    try:
        d=json.load(open(p))
    except Exception as e:
        print(p,"ERR",e); return
    print("==",p)
    if isinstance(d,dict):
        print(json.dumps(d)[:1500])
    else:
        print(json.dumps(d)[:900])
for p in ["C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/otus_comparison.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/core_shape_compare.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/seed_scatter.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/peak_positions.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/tail_sweep.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/band_stability.json","results/anchors/anchor_scaling.json","C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/baseline_benchmark.json"]:
    if os.path.exists(p): show(p)
print("--- candidate files ---")
for p in glob.glob("results/**/*.json",recursive=True):
    n=os.path.basename(p).lower()
    if any(k in n for k in ["seed","peak","position","scatter"]): print(p)
