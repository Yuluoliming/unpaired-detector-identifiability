import pathlib, ast
p = pathlib.Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/dimuon_anchor/code/ml/baseline_benchmark.py")
raw = p.read_bytes(); bom = raw.startswith(b"\xef\xbb\xbf")
s = raw.decode("utf-8-sig")
# 1. drop the duplicated nrows block
dup = '''    nrows = {}
    for reg, blk in neu["regions"].items():
        nrows[reg] = [(k, r["sigma_sim_MeV"], r["sigma_data_MeV"], 0.0)
                      for k in [0] for r in blk["rows"]]
    # rebuild with keys
'''
assert dup in s
s = s.replace(dup, "", 1)
# 2. identity must not produce log(0): use a 1 keV floor
s = s.replace('            rows[reg] = [(k, 0.0, sm, mu) for k, (sm, mu) in bins[reg].items()\n'
              '                         if k in tb[reg]]',
              '            # a 1 keV floor: the true value is zero, so |log ratio| is enormous\n'
              '            # but finite. This row exists to show the scale, not to compete.\n'
              '            rows[reg] = [(k, 1e-3, sm, mu) for k, (sm, mu) in bins[reg].items()\n'
              '                         if k in tb[reg]]')
p.write_text(s, encoding="utf-8-sig" if bom else "utf-8", newline="\n")
ast.parse(s)
print("cleaned: duplicate removed, identity floored at 1 keV")
