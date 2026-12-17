import io,sys,re
sys.stdout.reconfigure(encoding='utf-8')
D='C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/'
def rd(n): return io.open(D+n,encoding='utf-8').read()
zero=rd('rs_0.md')
a=rd('rs_a.md')
a=a[a.index('## 1 V0'):]
i2=a.index('## 2 V1'); i3=a.index('## 3 V2')
a1=a[:i2]; a34=a[i3:]
two=rd('rs_2.md')
b=rd('rs_b.md'); d=rd('rs_d.md'); e=rd('rs_e.md'); c=rd('rs_c.md'); f=rd('rs_f.md')
parts=[zero.rstrip(),a1.rstrip(),two.rstrip(),a34.rstrip(),b.rstrip(),d.rstrip(),e.rstrip(),c.rstrip(),f.rstrip()]
out='\n\n'.join(parts)+'\n'
io.open('C:/Users/AhrixMarin/Desktop/otus_program/docs/otus_fastsim/docs/T8a-r_REPORT.md','w',encoding='utf-8').write(out)
print(len(out))
for m in re.finditer(r'^## .*$',out,re.M): print(m.group(0))