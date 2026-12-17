import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            "size": (f"KS(pair pT) = {sc['jpsi']['pt_pair']['ks']:.2f}: the acceptance "
                     f"drives it; efficiency " + _eff_text(eff)),''',
'''            "size": (f"KS(pair pT) = {sc['jpsi']['pt_pair']['ks']:.2f}: the trigger "
                     f"acceptance drives it; no usable efficiency model yet"),''')
p.write_text(s, encoding="utf-8", newline="\n")
print("quarkonia row no longer cites the invalid efficiency")
