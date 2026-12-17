import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/make_benchmark_table.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
s = s.replace(r'r"method & params & out-of-sample pass & median $\sigma_{\rm sim}/\sigma_{\rm data}$"',
              r'r"method & params & out-of-sample pass & median $|\log|$"')
old = '''        if k == d["best"]:
            cells = [c if c.startswith("\\\\textbf") else f"\\\\textbf{{{c}}}" for c in cells]'''
new = '''        if k == d["best"]:
            bold = []
            for c in cells:
                if c.startswith("\\\\textbf"):
                    bold.append(c)
                elif c.startswith("$") and c.endswith("$"):
                    bold.append("$\\\\mathbf{" + c[1:-1] + "}$")
                else:
                    bold.append(f"\\\\textbf{{{c}}}")
            cells = bold'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("generator fixed")
