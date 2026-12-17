import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/observable_gain.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
old = '''            out[(ie, ip)] = {f"{t}pt": f(k1 if t == "t" else k2)["pt"],
                             f"{t}eta": f(k1 if t == "t" else k2)["eta"],
                             f"{t}phi": f(k1 if t == "t" else k2)["phi"]}'''
new = '''            entry = {}
            for tag, kk in (("t", k1), ("u", k2)):
                entry[f"{tag}pt"] = f(kk)["pt"]
                entry[f"{tag}eta"] = f(kk)["eta"]
                entry[f"{tag}phi"] = f(kk)["phi"]
            out[(ie, ip)] = entry'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("scope bug fixed")
