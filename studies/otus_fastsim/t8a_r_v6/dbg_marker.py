import sys
sys.stdout.reconfigure(encoding='utf-8')
p='C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T4_P0_REPORT.md'
lines=open(p,encoding='utf-8').read().splitlines()
for i,l in enumerate(lines):
    if ('Z [' in l) or ('\u6a21\u62df' in l and 'Z' in l):
        print(i+1, repr(l[:80]))
