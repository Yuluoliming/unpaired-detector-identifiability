from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/otus/docs/known_k_information_2026-10-17.md")
t = p.read_text(encoding="utf-8")
old_cn = "当前的四类诊断\n（边际 W1/KS、pair-pT KS/C2ST、robust width、encoder 指标）中有三类被证明看不到真实的响应误差。"
new_cn = "当前的四类诊断 family（边际 W1/KS、pair-pT KS/C2ST、robust width、encoder 指标）\n每一类都被测出至少一个物理上有意义的盲区（§5），其中唯一能在无配对 CMS 数据上用的边际 family 对事件对应是精确盲的。"
assert old_cn in t
t = t.replace(old_cn, new_cn)
old_en = "and three of the four\ndiagnostic families in use cannot see real response errors"
new_en = "and each of the four diagnostic\nfamilies in use is blind to at least one physically meaningful response error (§5), the marginal\nfamily (the only one usable on unpaired CMS data) being exactly blind to event correspondence"
assert old_en in t
t = t.replace(old_en, new_en)
p.write_text(t, encoding="utf-8")
print("diagnostic claim refined")
