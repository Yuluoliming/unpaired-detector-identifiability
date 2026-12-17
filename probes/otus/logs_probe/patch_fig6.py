from pathlib import Path
p = Path("C:/Users/AhrixMarin/Desktop/otus_program/scripts/otus/scripts_bench/make_report_figures.py")
t = p.read_text(encoding="utf-8")
old = """    values = [r[1] for r in rows]
    colours = ["#c44e52" if (v < 0.9 or v > 1.1) else "#4c72b0" for v in values]"""
new = """    values = [r[1] for r in rows]
    colours = []
    for _label, value, low, high in rows:
        inside = (low is not None and high is not None and low >= 0.9 and high <= 1.1)
        if low is None or high is None:
            inside = 0.9 <= value <= 1.1
        colours.append("#4c72b0" if inside else "#c44e52")"""
assert old in t
t = t.replace(old, new)
p.write_text(t, encoding="utf-8")
print("fig6 colour rule patched")
