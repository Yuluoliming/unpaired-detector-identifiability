import glob,os
for p in glob.glob('results/**/*.json',recursive=True)+glob.glob('results/**/*.npz',recursive=True):
    n=os.path.basename(p).lower()
    if 'bench' in n or 'baseline' in n or 'lookup' in n: print(p, os.path.getsize(p))
