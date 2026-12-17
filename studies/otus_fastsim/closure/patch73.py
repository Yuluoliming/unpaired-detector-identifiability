import io
p="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec73.md"
s=io.open(p,encoding="utf-8").read()
old="聚合 rel_μ=−0.0139%、rel_σ=+1.0596%"
new=("聚合 rel_μ=−0.0139%（bootstrap 30 次：均值 −0.0145%、68% 区间 −0.0187…−0.0111%）、"
     "rel_σ=+1.0596%（bootstrap 30 次：均值 +1.66%、68% 区间 +1.18…+2.03%；点值与 bootstrap 均值的 0.6 个百分点偏移见 7.5）")
assert s.count(old)==1, s.count(old)
s=s.replace(old,new)
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("patched", len(s))
