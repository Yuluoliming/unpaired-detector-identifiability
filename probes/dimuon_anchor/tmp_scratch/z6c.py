import glob,json
for f in glob.glob("results/**/hist_validation*.json",recursive=True):
    try:d=json.load(open(f,encoding="utf-8"))
    except:continue
    o=d.get("overall_primary",{})
    if isinstance(o,dict) and o.get("n_pass") in (6,29,30,35):
        print(f,o)
