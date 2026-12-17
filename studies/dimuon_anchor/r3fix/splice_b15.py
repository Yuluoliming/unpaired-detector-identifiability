
import io
p="C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/r3_2_seed40_cov_2026-11-04.md"
s=io.open(p,encoding="utf-8").read()
a=s.index("## 5. Fisher")
b=s.index("## 6. ")
new=io.open("C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/r3fix/new5.md",encoding="utf-8").read()
s=s[:a]+new+s[b:]
s=s.rstrip("\n")+"\n\n- 2026-11-04 17:05 B15：§5 改用解析 J（results/ml/seed40_covariance.json:fisher_analytic）为主、npz J 降为对照；表与四点评注按 A1 重写，撤回“1.05 同量级”与“σ_φ 只差 1.5 倍”。\n"
io.open(p,"w",encoding="utf-8",newline="\n").write(s)
print("ok", len(s))
