import glob,json,os
for f in glob.glob('results/**/*.json',recursive=True):
    try: s=open(f,encoding='utf-8',errors='ignore').read()
    except Exception: continue
    if ('0.027' in s or '0.0270' in s or '0.0269' in s) and ('0.64' in s or '0.638' in s):
        print(os.path.basename(f))
