import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/docs/dimuon_anchor/docs/ml/04_encoder_decoder_design.md")
s = p.read_text(encoding="utf-8")
old = "28/36 闭合，Υ 外推 0.0054 pp"
new = "29/36 闭合，Υ 外推 0.0075 pp"
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("fixed 04_encoder_decoder_design.md:12")
