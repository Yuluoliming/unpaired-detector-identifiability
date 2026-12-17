import glob,os,json
for p in glob.glob('results/**/*.json',recursive=True):
 try: t=open(p,encoding='utf-8').read()
 except: continue
 if 'gate' in t.lower() and 'soft' in t.lower() and ('0.6' in t or '29' in t):
  print(p,os.path.getsize(p))
