import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''"size": ("best residual reduction: "
                     + min((f"{v['region']} {v['ratio']:.2f}" for v in kf.values()),
                           default="n/a")),''',
'''"size": ("best residual reduction: " + (
                (lambda b: f"{b['region']} {b['ratio']:.2f}")(
                    min(kf.values(), key=lambda v: v["ratio"]))
                if kf else "n/a")),''')
p.write_text(s, encoding="utf-8", newline="\n")
print("min-by-string -> min-by-ratio")
