import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/plots/fig_fisher.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
s = s.replace('D = ROOT / "results" / "ml" / "fisher_rank_verdict.json"',
              'D = ROOT / "results" / "ml" / "fisher_rank_verdict.json"\n'
              'RAW = ROOT / "results" / "ml" / "fisher_rank.json"')
s = s.replace('    d = json.loads(D.read_text(encoding="utf-8"))\n'
              '    ev = np.array(d["eigenvalues"])',
              '    d = json.loads(D.read_text(encoding="utf-8"))\n'
              '    raw = json.loads(RAW.read_text(encoding="utf-8"))\n'
              '    ev = np.array(d["eigenvalues"])')
s = s.replace('    names = d["parameters"]', '    names = raw["parameters"]')
s = s.replace("d['n_cells']", "raw['n_cells']")
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("keys fixed")
