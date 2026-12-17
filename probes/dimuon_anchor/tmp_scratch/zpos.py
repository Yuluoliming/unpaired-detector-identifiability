import glob,json
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*position*.json")+glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*z*arm*.json")+glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*zpos*.json")+glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*z_position*.json"):
    print(f)
print("--- grep position")
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*.json"):
    try:t=open(f,encoding="utf-8",errors="ignore").read()
    except:continue
    if "position_only" in t or "position-only" in t or "position_bins" in t:
        print(f)
