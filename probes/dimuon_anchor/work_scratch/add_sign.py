import pathlib
p = pathlib.Path("code/make_pairs.py")
s = p.read_text(encoding="utf-8")
# 1. add the --sign flag
s = s.replace('    ap.add_argument("--out", default="work/datasets/dimuon_pairs_v1")',
              '    ap.add_argument("--out", default="work/datasets/dimuon_pairs_v1")\n'
              '    ap.add_argument("--sign", choices=("os", "ss"), default="os",\n'
              '                    help="os = opposite sign (the physics pairs); ss = same sign, "\n'
              '                         "which is the data-driven handle on the combinatorial background")')
# 2. make the charge cut depend on the flag
s = s.replace('    os_mask = q[a] * q[b] < 0\n    a, b = a[os_mask], b[os_mask]',
              '    prod = q[a] * q[b]\n'
              '    sign_mask = (prod < 0) if args.sign == "os" else (prod > 0)\n'
              '    a, b = a[sign_mask], b[sign_mask]')
# 3. record the sign in the metadata
s = s.replace('        "opposite_sign": True,', '        "opposite_sign": args.sign == "os",\n        "sign_selection": args.sign,')
p.write_text(s, encoding="utf-8", newline="\n")
import ast
ast.parse(s)
print("make_pairs.py: --sign os|ss added, syntax OK")
for i,l in enumerate(s.splitlines(),1):
    if "args.sign" in l or "sign_selection" in l: print(f"  {i}: {l.strip()}")
