import glob,json,os
for f in glob.glob('results/**/*.json',recursive=True):
    try:
        d=json.load(open(f,encoding='utf-8'))
    except Exception:
        continue
    s=json.dumps(d)
    if 'gauge' in s.lower() and any(k in s for k in ['0.96','0.94','0.98']):
        print(os.path.basename(f), [k for k in ['0.96','0.94','0.98'] if k in s])
