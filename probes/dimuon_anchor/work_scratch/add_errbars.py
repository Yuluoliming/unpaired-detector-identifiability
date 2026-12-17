import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_extrapolation.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
# load the per-bin uncertainties
s = s.replace('HIST = ROOT / "results" / "ml" / "v10_fixedboost" / "hist_validation.json"',
              'HIST = ROOT / "results" / "ml" / "v10_fixedboost" / "hist_validation.json"\n'
              'UNC = ROOT / "results" / "ml" / "closure_uncertainties.json"')
s = s.replace('    d = json.loads(HIST.read_text(encoding="utf-8"))',
              '    d = json.loads(HIST.read_text(encoding="utf-8"))\n'
              '    u = json.loads(UNC.read_text(encoding="utf-8"))\n'
              '    err = {(x["region"], x["ieta"], x["ipt"]): x["total"]\n'
              '           for x in u["rows"]}')
old = '''        xs = x + np.arange(ratios.size)
        ax.plot(xs, ratios, "o", ms=6.0, color=col, zorder=3, label=lab)'''
new = '''        xs = x + np.arange(ratios.size)
        es = np.array([err.get((reg, r["ieta"], r["ipt"]), np.nan) for r in rows])
        ax.errorbar(xs, ratios, yerr=es, fmt="o", ms=6.0, color=col, zorder=3,
                    elinewidth=0.9, capsize=0, label=lab)'''
assert old in s
s = s.replace(old, new, 1)
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("error bars wired into fig_extrapolation")
