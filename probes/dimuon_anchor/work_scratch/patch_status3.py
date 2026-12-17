import pathlib, re
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/simulate.py")
s = p.read_text(encoding="utf-8")
start = s.index("\n\ndef _pass_rate_text()")
end = s.index("\ndef main(", start)
helper = s[start:end]
s = s[:start] + s[end:]
# insert immediately before the dict that uses it
anchor = "VALIDATION_SUMMARY = {"
assert anchor in s
s = s.replace(anchor, helper.strip("\n") + "\n\n\n" + anchor, 1)
p.write_text(s, encoding="utf-8", newline="\n")
print("helper moved before the dict")
