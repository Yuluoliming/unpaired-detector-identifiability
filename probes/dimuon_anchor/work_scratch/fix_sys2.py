import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")
old = '''            "size": "limited by the efficiency-model precision (KS 0.13-0.34), "
                    "no longer by a missing model",'''
new = '''            "size": "KS 0.85-0.99 on pT: the acceptance drives it, and the "
                    "efficiency is measured to KS 0.17-0.36 on y and |eta|",'''
if old in s:
    s = s.replace(old, new)
    s = s.replace('''            "kind": "not measured / blocked",
            "evidence": "-",''', '''            "kind": "measured (effect size known; closure fails)",
            "evidence": "C:/Users/AhrixMarin/Desktop/otus_program/studies/dimuon_anchor/results/ml/spectra_closure.json, results/ml/efficiency.json",''')
    p.write_text(s, encoding="utf-8", newline="\n")
    print("quarkonia row -> measured")
else:
    print("anchor not found; showing the row instead")
    i = s.index("spectral closure (quarkonia)")
    print(s[i-300:i+300])
