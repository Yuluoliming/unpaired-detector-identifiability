import glob,os,json
for p in glob.glob('results/**/*.json',recursive=True):
    try: txt=open(p,encoding='utf-8').read()
    except: continue
    low=txt.lower()
    if 'skew' in low or 'kurt' in low:
        print(p, os.path.getsize(p))
