import pathlib
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/systematics.py")
s = p.read_text(encoding="utf-8")
s = s.replace('''            "size": _eff_text(eff),''',
'''            "size": "NOT usable: only 5 / 17 / 185 prior events survive the "
                    "reweighting, so the KS on the survivors is meaningless; the "
                    "ratio also mixes the generator spectrum with the trigger",''')
s = s.replace('''            "kind": "measured (validated on y and |eta|)",''',
              '''            "kind": "not measured / statistics-limited",''')
if '"kind": "not measured / statistics-limited"' not in s:
    # the kind string may be spelled differently; find the efficiency row and patch it
    import re
    s = re.sub(r'("source": "trigger efficiency[^\n]*\n(?:[^\n]*\n){0,4}?\s*)"kind": "[^"]*"',
               r'\1"kind": "not measured / statistics-limited"', s, count=1)
p.write_text(s, encoding="utf-8", newline="\n")
print("systematics patched")
