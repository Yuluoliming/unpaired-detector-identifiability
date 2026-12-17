import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/closure_with_statistics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('    OUT.write_text(json.dumps(rep, indent=1), encoding="utf-8")',
              '    OUT.write_text(json.dumps(rep, indent=1, default=lambda o: o.item()\n'
              '                               if hasattr(o, "item") else str(o)),\n'
              '                   encoding="utf-8")')
s = s.replace('"n_bins": n, "pass_fixed": nf,', '"n_bins": int(n), "pass_fixed": int(nf),')
s = s.replace('"pass_2sigma": ns,', '"pass_2sigma": int(ns),')
p.write_text(s, encoding="utf-8", newline="\n")
print("serialisation fixed")
