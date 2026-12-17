import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")
s = s.replace("sc['z']['pt_pair_z']['ks']", "sc['z']['pt_pair']['ks']")
p.write_text(s, encoding="utf-8", newline="\n")
print("consumer fixed")
