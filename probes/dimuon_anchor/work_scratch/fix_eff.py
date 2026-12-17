import pathlib
p = pathlib.Path("code/systematics.py")
s = p.read_text(encoding="utf-8")
# hoist the artifact load to the top of main()
anchor = '    hv = load("results/ml/hist_validation.json")'
assert anchor in s
s = s.replace(anchor,
              '    hv = load("results/ml/hist_validation.json")\n'
              '    eff = load("results/ml/efficiency.json")   # hoisted: needed by two rows', 1)
# drop the later redundant assignment
s = s.replace('    eff = load("results/ml/efficiency.json")\n    if eff:',
              '    if eff:')
p.write_text(s, encoding="utf-8", newline="\n")
print("eff hoisted")
