import glob,os
for p in glob.glob('code/**/*.py',recursive=True)+glob.glob('scripts/**/*.py',recursive=True):
    t=open(p,encoding='utf-8',errors='ignore').read()
    if 'baseline_benchmark' in t or ('in_sample' in t and 'lookup' in t): print(p)
