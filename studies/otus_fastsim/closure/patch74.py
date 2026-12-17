import io,sys,json
sys.stdout.reconfigure(encoding="utf-8")
p="C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/closure/sec74.md"
s=io.open(p,encoding="utf-8").read()
old="100 份时宽度为 +1.65%（比名义高 2.46 个百分点）。"
assert s.count(old)==1
new=("100 份时宽度为 +1.65%（比名义高 2.46 个百分点）；100 份的 30 次 bootstrap 给出峰位均值 −0.0188±0.0034%（68% 区间 −0.0231…−0.0165%）、"
     "宽度均值 +2.51±1.01%（+1.56…+3.60%），与各自点值相差 0.4 与 0.9 个百分点（同一现象在 E-bkg 的 0.6 个百分点偏移中也出现，见 7.3），说明宽度的点估计在重采样下不稳定。")
s=s.replace(old,new)
io.open(p,"w",encoding="utf-8",newline=chr(10)).write(s)
print("ok",len(s))
print(sorted(json.load(open("C:/Users/AhrixMarin/Desktop/otus_program/studies/otus_fastsim/verify/T8a/U6_closure_ups1s_aggnosboot.json",encoding="utf-8")).keys()))
