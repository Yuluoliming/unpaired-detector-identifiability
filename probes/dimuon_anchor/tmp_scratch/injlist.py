import glob,json
for f in glob.glob("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/*inject*.json"):
    d=json.load(open(f,encoding="utf-8")); print("==",f,list(d.keys())[:20])
    print(json.dumps(d,ensure_ascii=False)[:900])
